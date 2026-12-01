"""
mi_io: build HDF5 activation datasets for mechanistic-interpretability (MI) work from the trained time series
transformer classifiers of this project:

    vanilla   Vanilla Transformer (pre-LN, [CLS] readout)                  code: vtsc/
    gtn       Gated Transformer Network (step-wise + channel-wise tower)   code: gtn_custom (module/, dataset_process/)
    tst-sup   TST supervised (a2 final run)                                code: tst-custom-code (models/, datasets/, utils/)
    tst-ft    TST pretrained + fine-tuned (b3 final run)                   same code

on UCI HAR, ECG5000 and PEMS-SF. One self-contained file per model x dataset: {model}_{dataset}.h5

FordA (1.1): supported by the loaders, the checks and the hooks, but no activation file is written for it. The SAE
notebooks capture its activations on the fly (relu_sae/online_acts.py uses Capture up to pass_a, then hooks one block).

What is captured: the FINAL OUTPUT of three encoder blocks (start = block 1, middle = block (L+1)//2 (lower middle),
end = block L) for every train and test sample, in file order (train first). For a 1-layer model the start is the
input of block 1 (projection + positional encoding, forward pre-hook) and there is no middle.

    vanilla  encoder.layers[i].hook_resid_post   residual stream after block i (before the final LayerNorm), [CLS] = 0
    gtn      encoder_list_1[i] / encoder_list_2[i]  output[0] of the Encoder (after its 2nd LayerNorm), 2 towers
    tst      transformer_encoder.layers[i]       output after the 2nd BatchNorm, seq-first -> permuted to [N, T, d]

Checks (the file is written as .partial and renamed only if all pass):
    1  logits with hooks == logits without hooks
    2  the model is the trained one: predictions match the predictions saved during training
    3a the stored readout weights rebuild the logits from the fp32 end activations   3b same from the stored fp16
    4  fp16 cast is finite and in range                                               5  model input == formula(x_raw)
    6  counts / shapes / class map / MI split

Compatible with Python >= 3.8 and the three codebases as they ran on Kaggle. Import only ONE model family per Python
process (the codebases use clashing top-level package names: utils, datasets, models).
"""

import contextlib
import datetime
import glob
import hashlib
import importlib
import json
import os
import pickle
import shutil
import sys
import tempfile
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

__version__ = '1.1'   # 1.1: FordA added (additive; UCIHAR / ECG5000 / PEMS-SF unchanged)

MODELS = ('vanilla', 'gtn', 'tst-sup', 'tst-ft')
DATASETS = ('UCIHAR', 'ECG5000', 'PEMS-SF', 'FordA')

UCIHAR_SIGNALS = ['body_acc_x', 'body_acc_y', 'body_acc_z', 'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
                  'total_acc_x', 'total_acc_y', 'total_acc_z']

# Facts of the real data, verified by Check 6 (pass expected=None for synthetic tests).
# ECG5000 mi_counts: raw label -> (MI-train, MI-test) sample counts of the MI split rule (see make_mi_split).
EXPECTED = {
    'UCIHAR': dict(n_train=7352, n_test=2947, T=128, C=9, K=6),
    'ECG5000': dict(n_train=500, n_test=4500, T=140, C=1, K=5,
                    mi_counts={1: (1605, 1314), 2: (972, 795), 3: (53, 43), 4: (106, 88), 5: (13, 11)},
                    mi_totals=(2749, 2251)),
    'PEMS-SF': dict(n_train=267, n_test=173, T=144, C=963, K=7),
    'FordA': dict(n_train=3601, n_test=1320, T=500, C=1, K=2),
}
DATA_MARKERS = {'UCIHAR': os.path.join('train', 'Inertial Signals', 'body_acc_x_train.txt'),
                'ECG5000': 'ECG5000_TRAIN.ts', 'PEMS-SF': 'PEMS-SF_TRAIN.ts', 'FordA': 'FordA_TRAIN.ts'}
CODE_MARKERS = {'vanilla': ['vtsc/model.py', 'vtsc/engine.py', 'vtsc/data.py'],
                'gtn': ['module/transformer.py', 'module/encoder.py', 'dataset_process/common.py'],
                'tst': ['models/ts_transformer.py', 'datasets/data.py', 'utils/experiment.py']}
GTN_LOADERS = {'UCIHAR': 'UCIHAR', 'ECG5000': 'ECG5000', 'PEMS-SF': 'PEMSSF', 'FordA': 'FordA'}
CONFLICTING_PACKAGES = ('vtsc', 'module', 'dataset_process', 'models', 'datasets', 'utils')

NEAR_TIE = 1e-3          # Check 2: a prediction may differ from the saved one only if its top-2 logit gap is below this
CHUNK_BYTES = 4 * 2 ** 20  # target HDF5 chunk size of the activation arrays
FP16_MAX = 65504.0

MI_SPLIT_RULE = {
    'ECG5000': ('MI-train = all TRAIN samples + the smaller half (floor(n/2)) of the TEST samples of each raw label; '
                'MI-test = the rest of TEST. numpy.random.default_rng(seed) created once; raw labels visited in '
                'numeric order; per label: TEST indices in file order -> rng.permutation -> first floor(n/2) to '
                'MI-train.'),
    'default': 'mi_split == split (MI-train = model TRAIN, MI-test = model TEST)',
}


class CheckFailed(RuntimeError):
    """A verification check failed: no dataset file is written."""


def family(model):
    if model not in MODELS:
        raise ValueError('model must be one of {}, got {!r}'.format(MODELS, model))
    return 'tst' if model.startswith('tst') else model


def log(*args):
    print(*args, flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# locating inputs
# ----------------------------------------------------------------------------------------------------------------------
def _glob(root, rel):
    rel = os.path.join(*rel.split('/'))
    hits = glob.glob(os.path.join(glob.escape(root), '**', rel), recursive=True)
    hits = [os.path.normpath(h) for h in hits if '__MACOSX' not in h and '.ipynb_checkpoints' not in h]
    return sorted(set(hits), key=lambda h: (h.count(os.sep), h))


def _strip(path, rel):
    """The folder that contains `rel` (path = folder/rel)."""
    p = os.path.normpath(path)
    for _ in range(len(os.path.normpath(os.path.join(*rel.split('/'))).split(os.sep))):
        p = os.path.dirname(p)
    return p


def locate_data(dataset, input_root, data_dir=None):
    """Folder with the dataset files: UCI HAR -> the folder that contains train/ and test/; .ts -> folder of the files.
    The `tst-datasets` input is preferred when several copies exist."""
    if data_dir:
        return data_dir
    hits = _glob(input_root, DATA_MARKERS[dataset].replace(os.sep, '/'))
    if not hits:
        raise FileNotFoundError("'{}' not found under {}: attach the tst-datasets input".format(
            DATA_MARKERS[dataset], input_root))
    hits.sort(key=lambda h: ('tst-datasets' not in h, h.count(os.sep), h))
    return _strip(hits[0], DATA_MARKERS[dataset].replace(os.sep, '/'))


def locate_code(model, input_root, near=None, code_dir=None):
    """Folder that contains the model's code packages (all marker files present). Copies under `near` are preferred."""
    if code_dir:
        return code_dir
    markers = CODE_MARKERS[family(model)]
    roots = []
    for h in _glob(input_root, markers[0]):
        root = _strip(h, markers[0])
        if all(os.path.isfile(os.path.join(root, *m.split('/'))) for m in markers):
            roots.append(root)
    if not roots:
        raise FileNotFoundError('code for {} not found under {} (needs {})'.format(model, input_root, markers))
    roots.sort(key=lambda r: (near is None or not os.path.normpath(r).startswith(os.path.normpath(near)),
                              r.count(os.sep), r))
    return roots[0]


def _read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def locate_run(model, dataset, run, input_root):
    """Paths of the trained run (checkpoint, saved predictions, configs). `run` is the RUN dict of the notebook."""
    fam = family(model)
    if fam == 'vanilla':
        rel = '{}/{}/seed_{}/checkpoints/{}.pt'.format(run['run_name'], run['variant'], run['seed'], run['checkpoint'])
        hits = _glob(input_root, rel)
        if not hits:
            raise FileNotFoundError("'{}' not found under {}".format(rel, input_root))
        ckpt = hits[0]
        run_dir = os.path.dirname(os.path.dirname(ckpt))
        paths = dict(checkpoint=ckpt, run_dir=run_dir,
                     predictions=os.path.join(run_dir, 'reports', '{}_test_predictions.csv'.format(run['checkpoint'])),
                     run_root=_strip(ckpt, rel) + os.sep + run['run_name'])
    elif fam == 'gtn':
        cands = []
        for h in _glob(input_root, 'best_train_loss_model.pt'):
            d = os.path.dirname(h)
            need = [os.path.join(d, f) for f in ('best_model.pt', 'metrics.json', 'test_predictions.csv')]
            if all(os.path.isfile(p) for p in need) and _read_json(need[1]).get('dataset') == dataset:
                cands.append(d)
        if not cands:
            raise FileNotFoundError('no GTN run of {} under {} (needs best_train_loss_model.pt, best_model.pt, '
                                    'metrics.json with dataset={!r}, test_predictions.csv)'.format(
                                        dataset, input_root, dataset))
        if len(cands) > 1:
            log('several GTN runs of {} found, using the first: {}'.format(dataset, cands))
        d = cands[0]
        paths = dict(checkpoint=os.path.join(d, 'best_train_loss_model.pt'),
                     check_checkpoint=os.path.join(d, 'best_model.pt'),
                     predictions=os.path.join(d, 'test_predictions.csv'),
                     metrics=os.path.join(d, 'metrics.json'), run_dir=d)
    else:
        stage = 'supervised/a2_full_train' if model == 'tst-sup' else 'pretrained/b3_finetune_full_train'
        rel = '{}/{}/checkpoints/model_last.pth'.format(stage, run['tag'])
        cands = []
        for h in _glob(input_root, rel):
            d = os.path.dirname(os.path.dirname(h))
            cfg_path = os.path.join(d, 'configuration.json')
            if os.path.isfile(cfg_path) and str(_read_json(cfg_path).get('experiment_name', '')).startswith(
                    dataset + '_'):
                cands.append(d)
        if not cands:
            raise FileNotFoundError("'{}' of {} not found under {}".format(rel, dataset, input_root))
        if len(cands) > 1:
            log('several {} runs found, using the first: {}'.format(model, cands))
        d = cands[0]
        paths = dict(checkpoint=os.path.join(d, 'checkpoints', 'model_last.pth'), run_dir=d,
                     config=os.path.join(d, 'configuration.json'),
                     normalization=os.path.join(d, 'normalization.pickle'),
                     predictions=os.path.join(d, 'predictions_test_last.csv'),
                     results=os.path.join(d, 'results.json'))
    missing = [k for k, p in paths.items() if k not in ('run_dir', 'run_root') and not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError('missing files of the {} run: {}'.format(model, {k: paths[k] for k in missing}))
    return paths


RUN_FILE = {'vanilla': lambda run: '{}.pt'.format(run['checkpoint']), 'gtn': lambda run: 'best_train_loss_model.pt',
            'tst': lambda run: 'model_last.pth'}


def extract_zipped_runs(model, run, search_root, dest=None, levels=2):
    """Runs uploaded as .zip that Kaggle did not unpack (e.g. a zip inside the upload, or a notebook output zip):
    extracts every .zip under `search_root` that contains the run's checkpoint file into `dest` (a temporary folder,
    not the notebook output), repeating for zips found inside the extracted files (`levels` deep).
    Returns `dest`, or None if no such zip exists."""
    target = RUN_FILE[family(model)](run)
    dest = dest or os.path.join(tempfile.gettempdir(), 'mi_capture_runs')
    found, roots = False, [search_root]
    for _ in range(levels):
        next_roots = []
        for root in roots:
            for z in _glob(root, '*.zip'):
                try:
                    with zipfile.ZipFile(z) as zf:
                        names = [n.replace('\\', '/') for n in zf.namelist()]
                        inner_zip = any(n.endswith('.zip') for n in names)
                        if not (any(n == target or n.endswith('/' + target) for n in names) or inner_zip):
                            continue
                        out = os.path.join(dest, os.path.splitext(os.path.basename(z))[0])
                        if not os.path.isdir(out):
                            log('  extracting {} -> {}'.format(z, out))
                            zf.extractall(out)
                        found = found or any(n == target or n.endswith('/' + target) for n in names)
                        if inner_zip:
                            next_roots.append(out)
                except zipfile.BadZipFile:
                    log('  skipping unreadable zip', z)
        roots = next_roots
        if not roots:
            break
    already = os.path.isdir(dest) and bool(_glob(dest, target))    # extracted earlier in this session
    return dest if (found or already) else None


def use_code(code_dir):
    """Put one codebase first on sys.path and forget any previously imported clashing packages."""
    for name in list(sys.modules):
        if name.split('.')[0] in CONFLICTING_PACKAGES:
            del sys.modules[name]
    while code_dir in sys.path:
        sys.path.remove(code_dir)
    sys.path.insert(0, code_dir)
    sys.dont_write_bytecode = True  # /kaggle/input is read-only
    importlib.invalidate_caches()


def sha256_file(path, block=2 ** 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ----------------------------------------------------------------------------------------------------------------------
# shared raw reader (identical in every notebook -> x_raw / label_raw are byte-identical across the 4 files)
# ----------------------------------------------------------------------------------------------------------------------
def _parse_value(token):
    token = token.strip()
    if token in ('?', '', 'NaN', 'nan'):
        return np.nan
    return float(token)


def read_ts(path):
    """Minimal .ts reader. Returns (list of (T_i, C) float32 arrays, list of label strings)."""
    series, labels, in_data = [], [], False
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            if not in_data:
                if line.lower().startswith('@data'):
                    in_data = True
                elif line.lower().startswith('@timestamps') and line.lower().split()[-1] == 'true':
                    raise NotImplementedError('time-stamped .ts files are not supported: {}'.format(path))
                continue
            parts = line.split(':')
            labels.append(parts[-1].strip())
            dims = [np.array([_parse_value(v) for v in d.split(',')], dtype=np.float32) for d in parts[:-1]]
            if len({len(d) for d in dims}) != 1:
                raise ValueError('{}: channels of one sample have different lengths'.format(path))
            series.append(np.stack(dims, axis=1))
    if not series:
        raise ValueError('{}: no data after @data'.format(path))
    return series, labels


def read_raw(dataset, data_dir):
    """x_raw [N, T, C] float32, label_raw [N] int64 (label value in the source file), split [N] uint8 (0 train, 1 test),
    sample_id [N] int64 (index within its TRAIN/TEST file), subject_id [N] (UCI HAR only), channel_names."""
    xs, labs, splits, ids, subjects = [], [], [], [], []
    for code, split in ((0, 'train'), (1, 'test')):
        if dataset == 'UCIHAR':
            sig_dir = os.path.join(data_dir, split, 'Inertial Signals')
            x = np.stack([np.loadtxt(os.path.join(sig_dir, '{}_{}.txt'.format(s, split)), dtype=np.float32)
                          for s in UCIHAR_SIGNALS], axis=-1)                                    # (N, 128, 9)
            lab = np.loadtxt(os.path.join(data_dir, split, 'y_{}.txt'.format(split)), dtype=np.int64).reshape(-1)
            subj = np.loadtxt(os.path.join(data_dir, split, 'subject_{}.txt'.format(split)),
                              dtype=np.int64).reshape(-1)
            if not len(x) == len(lab) == len(subj):
                raise ValueError('UCI HAR {}: {} windows, {} labels, {} subjects'.format(split, len(x), len(lab),
                                                                                        len(subj)))
            subjects.append(subj)
        else:
            series, labels = read_ts(os.path.join(data_dir, '{}_{}.ts'.format(dataset, split.upper())))
            if len({s.shape for s in series}) != 1:
                raise ValueError('{} {}: samples have different shapes'.format(dataset, split))
            x = np.stack(series)
            lab = np.array([int(round(float(l))) for l in labels], dtype=np.int64)
        xs.append(x)
        labs.append(lab)
        splits.append(np.full(len(x), code, np.uint8))
        ids.append(np.arange(len(x), dtype=np.int64))
    x_raw = np.ascontiguousarray(np.concatenate(xs).astype(np.float32))
    n_nan = int(np.isnan(x_raw).sum())
    if n_nan:
        raise CheckFailed('{} NaN values in x_raw of {}: the models handle missing values differently; this capture '
                          'assumes none (all three datasets have none)'.format(n_nan, dataset))
    C = x_raw.shape[2]
    channel_names = (UCIHAR_SIGNALS if dataset == 'UCIHAR' else ['ecg'] if dataset == 'ECG5000' and C == 1
                     else ['engine_noise'] if dataset == 'FordA' and C == 1
                     else ['sensor_{}'.format(i + 1) for i in range(C)])
    return dict(x_raw=x_raw, label_raw=np.concatenate(labs), split=np.concatenate(splits),
                sample_id=np.concatenate(ids), subject_id=np.concatenate(subjects) if subjects else None,
                channel_names=list(channel_names), n_train=len(xs[0]), n_test=len(xs[1]))


# ----------------------------------------------------------------------------------------------------------------------
# labels and MI split
# ----------------------------------------------------------------------------------------------------------------------
def build_class_to_raw(y_true, label_raw, K):
    """class index of this model -> raw label, derived from the samples. Fails if a class holds several raw labels
    (= sample order differs between the model's loader and the shared reader), if a class has no samples, or if two
    classes share a raw label."""
    y_true, label_raw = np.asarray(y_true), np.asarray(label_raw)
    if len(y_true) != len(label_raw):
        raise CheckFailed('y_true has {} samples, label_raw {}'.format(len(y_true), len(label_raw)))
    mapping = []
    for k in range(K):
        vals = np.unique(label_raw[y_true == k])
        if len(vals) != 1:
            raise CheckFailed('class index {} has raw labels {} (expected exactly one): the model loader and the shared '
                              'reader disagree on the sample order or the labels'.format(k, vals.tolist()))
        mapping.append(int(vals[0]))
    if len(set(mapping)) != K:
        raise CheckFailed('two class indices map to the same raw label: {}'.format(mapping))
    if not np.array_equal(np.asarray(mapping)[y_true], label_raw):
        raise CheckFailed('class_to_raw[y_true] != label_raw')
    return mapping


def make_mi_split(dataset, label_raw, split, seed=0):
    """0 = MI-train, 1 = MI-test. ECG5000: TRAIN + the smaller half of each TEST raw label (see MI_SPLIT_RULE);
    other datasets: identical to the model split."""
    split = np.asarray(split).astype(np.uint8)
    if dataset != 'ECG5000':
        return split.copy()
    label_raw = np.asarray(label_raw)
    mi = np.ones(len(split), np.uint8)
    mi[split == 0] = 0
    rng = np.random.default_rng(seed)
    for lab in sorted(np.unique(label_raw[split == 1]).tolist()):
        idx = np.flatnonzero((split == 1) & (label_raw == lab))
        perm = rng.permutation(idx)
        mi[perm[: len(idx) // 2]] = 0
    return mi


def mi_counts(label_raw, mi_split):
    return {int(l): (int(((label_raw == l) & (mi_split == 0)).sum()), int(((label_raw == l) & (mi_split == 1)).sum()))
            for l in sorted(np.unique(label_raw).tolist())}


# ----------------------------------------------------------------------------------------------------------------------
# models
# ----------------------------------------------------------------------------------------------------------------------
def count_parameters(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def load_model(model, paths, device, which='main'):
    """Builds the model from its checkpoint, loads the weights, eval mode, float32.
    which='check' (GTN only): best_model.pt, used for Check 2a. Returns (net, info)."""
    fam = family(model)
    path = paths['check_checkpoint'] if which == 'check' else paths['checkpoint']
    if fam == 'vanilla':
        from vtsc.engine import load_checkpoint
        from vtsc.model import VanillaTransformerClassifier, prepare_for_analysis
        net, ckpt = load_checkpoint(path, VanillaTransformerClassifier, device)
        prepare_for_analysis(net)                      # eval, float32, explicit attention
        cfg = ckpt['model_config']
        if cfg['pooling'] != 'cls' or not cfg['norm_first']:
            raise CheckFailed('expected the mi variant ([CLS] readout, pre-LN), got {}'.format(cfg))
        info = dict(ckpt=ckpt, config=cfg, epoch=ckpt['epoch'], n_layers=len(net.encoder.layers),
                    batch_size=int(ckpt.get('train_config', {}).get('eval_batch_size', 256)))
    elif fam == 'gtn':
        from module.transformer import Transformer
        try:
            ckpt = torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            ckpt = torch.load(path, map_location=device)
        cfg, meta = ckpt['config'], ckpt['meta']
        for k in ('EMBED_TANH', 'TOWER_FC', 'CHANNEL_MASK'):
            if cfg.get(k, False):
                raise CheckFailed('GTN option {}=True is not supported by this capture (readout formula)'.format(k))
        net = Transformer(d_model=cfg['d_model'], d_input=meta['d_input'], d_channel=meta['d_channel'],
                          d_output=meta['d_output'], d_hidden=cfg['d_hidden'], q=cfg['q'], v=cfg['v'], h=cfg['h'],
                          N=cfg['N'], dropout=cfg['dropout'], pe=cfg['pe'], mask=cfg['mask'], device=device,
                          embed_tanh=False, tower_fc=False, channel_mask=False).to(device)
        net.load_state_dict(ckpt['model_state'])
        net.eval().float()
        info = dict(ckpt=ckpt, config=cfg, meta=meta, epoch=ckpt['epoch'], n_layers=len(net.encoder_list_1),
                    batch_size=int(cfg.get('EVAL_BATCH_SIZE') or 2 * cfg['BATCH_SIZE']))
    else:
        import pandas as pd
        from models.ts_transformer import model_factory
        from utils import utils as tst_utils
        cfg = _read_json(paths['config'])
        if cfg.get('task') != 'classification' or not cfg.get('exact_arch', False):
            raise CheckFailed('expected a classification run with exact_arch=True, got task={} exact_arch={}'.format(
                cfg.get('task'), cfg.get('exact_arch')))
        ckpt = tst_utils.torch_load(path)
        state = ckpt['state_dict']
        d_model = state['project_inp.weight'].shape[0]
        feat_dim = state['project_inp.weight'].shape[1]
        n_classes = state['output_layer.weight'].shape[0]
        max_len = state['output_layer.weight'].shape[1] // d_model

        class _Shape(object):                          # model_factory only reads these attributes
            feature_df = pd.DataFrame(np.zeros((1, feat_dim)))
            class_names = list(range(n_classes))
            max_seq_len = max_len

        cfg_build = dict(cfg, max_seq_len=cfg.get('max_seq_len') or max_len)
        net = model_factory(cfg_build, _Shape).to(device)
        net.load_state_dict(state)
        net.eval().float()
        info = dict(config=cfg, epoch=ckpt.get('epoch'), n_layers=len(net.transformer_encoder.layers),
                    batch_size=int(cfg.get('batch_size_used') or cfg['batch_size']), max_len=net.max_len)
    info['parameters'] = count_parameters(net)
    info['checkpoint'] = path
    return net, info


def model_input(model, dataset, data_dir, paths, info):
    """The model's input built by the model's OWN data pipeline, in file order (train then test).
    Returns dict(x [N, T, C] float32, aux [N] lengths (vanilla) | [N, T] padding mask (tst) | None, y_true [N],
    class_names, norm=dict(mean, std, formula) | None, n_train)."""
    fam = family(model)
    if fam == 'vanilla':
        from vtsc.data import load_dataset, pad_series, Standardizer
        kind = 'ucihar' if dataset == 'UCIHAR' else 'ts'
        files = {} if kind == 'ucihar' else dict(train_file='{}_TRAIN.ts'.format(dataset),
                                                 test_file='{}_TEST.ts'.format(dataset))
        ds = load_dataset(kind, data_dir, **files)
        ckpt = info['ckpt']
        max_len = int(ckpt['max_len'])
        x_tr, l_tr = pad_series(ds['train_series'], max_len)
        x_te, l_te = pad_series(ds['test_series'], max_len)
        norm = Standardizer.from_checkpoint(ckpt)
        x = np.concatenate([norm.transform(x_tr, l_tr), norm.transform(x_te, l_te)])
        names = [str(c) for c in ds['class_names']]
        if names != [str(c) for c in ckpt['class_names']]:
            raise CheckFailed('class names of the data {} != checkpoint {}'.format(names, ckpt['class_names']))
        return dict(x=x, aux=np.concatenate([l_tr, l_te]), y_true=np.concatenate([ds['y_train'], ds['y_test']]),
                    class_names=names, n_train=len(ds['y_train']),
                    norm=dict(mean=np.asarray(norm.mean, np.float32), std=np.asarray(norm.std, np.float32),
                              formula='(x - mean) / std, numpy float32 (Standardizer of vtsc; std < 1e-8 was set to 1 '
                                      'when fitted)'))
    if fam == 'gtn':
        cfg, meta = info['config'], info['meta']
        if cfg['NORMALIZE'] or cfg['VAL_FRACTION']:
            raise CheckFailed('expected the GTN repo protocol (NORMALIZE=False, VAL_FRACTION=0), got {} / {}'.format(
                cfg['NORMALIZE'], cfg['VAL_FRACTION']))
        loader = importlib.import_module('dataset_process.dataset_process_' + GTN_LOADERS[dataset])
        data = loader.load_dataset(data_dir, normalize=cfg['NORMALIZE'], val_fraction=cfg['VAL_FRACTION'],
                                   seed=cfg['SEED'])
        m = data['meta']
        for k in ('d_input', 'd_channel', 'd_output'):
            if m[k] != meta[k]:
                raise CheckFailed('GTN data {}={} but checkpoint {}'.format(k, m[k], meta[k]))
        if list(m['class_names']) != list(meta['class_names']):
            raise CheckFailed('class names of the data {} != checkpoint {}'.format(m['class_names'],
                                                                                  meta['class_names']))
        x = np.concatenate([data['train'].x.numpy(), data['test'].x.numpy()]).astype(np.float32)
        return dict(x=x, aux=None, y_true=np.concatenate([data['train'].y.numpy(), data['test'].y.numpy()]),
                    class_names=[str(c) for c in m['class_names']], n_train=len(data['train']), norm=None)
    # TST
    import pandas as pd
    from utils import experiment as ex
    from datasets.data import Normalizer
    from datasets.dataset import ClassiregressionDataset, collate_superv
    cfg = dict(info['config'], data_dir=data_dir)
    train_data, test_data = ex.load_data(cfg)
    with open(paths['normalization'], 'rb') as f:
        normalizer = Normalizer(**pickle.load(f))
    if normalizer.norm_type != 'standardization' or normalizer.mean is None:
        raise CheckFailed('expected fitted standardization, got {}'.format(normalizer.norm_type))
    xs, ms, ys = [], [], []
    for d in (train_data, test_data):
        ids = np.asarray(d.all_IDs)
        if not np.array_equal(ids, np.arange(len(ids))):
            raise CheckFailed('TST sample IDs are not 0..n-1 in file order')
        ex.normalize_in_place(d, ids, normalizer)
        ds = ClassiregressionDataset(d, ids)
        X, y, pm, IDs = collate_superv([ds[i] for i in range(len(ds))], max_len=info['max_len'])
        if list(IDs) != ids.tolist():
            raise CheckFailed('TST collate changed the sample order')
        xs.append(X.numpy())
        ms.append(pm.numpy())
        ys.append(y.numpy().reshape(-1))
    names = [str(c) for c in train_data.class_names]
    saved_cols = [c[len('prob_'):] for c in pd.read_csv(paths['predictions'], nrows=1).columns if c.startswith('prob_')]
    if saved_cols != names:
        raise CheckFailed('class names of the data {} != saved predictions {}'.format(names, saved_cols))
    cols = list(train_data.feature_df.columns)
    return dict(x=np.concatenate(xs).astype(np.float32), aux=np.concatenate(ms).astype(bool),
                y_true=np.concatenate(ys).astype(np.int64), class_names=names, n_train=len(ys[0]),
                norm=dict(mean=np.asarray(normalizer.mean.loc[cols], np.float64),
                          std=np.asarray(normalizer.std.loc[cols], np.float64),
                          formula='(x - mean) / (std + eps), float64, eps = numpy.finfo(float).eps (TST Normalizer)'))


def recompute_input(model, x_raw, norm):
    """Check 5: the model input from x_raw and the stored normalization."""
    fam = family(model)
    if fam == 'gtn':
        return np.nan_to_num(x_raw)
    if fam == 'vanilla':
        return ((x_raw - norm['mean']) / norm['std']).astype(np.float32)
    return ((x_raw.astype(np.float64) - norm['mean']) / (norm['std'] + np.finfo(float).eps)).astype(np.float32)


def forward(model, net, xb, auxb):
    """Returns (logits, gate or None)."""
    fam = family(model)
    if fam == 'vanilla':
        return net(xb, auxb), None
    if fam == 'gtn':
        out = net(xb, 'test')                          # 'test': causal mask off, as in GTN's evaluation
        return out[0], out[6]
    return net(xb, auxb), None


# ----------------------------------------------------------------------------------------------------------------------
# hooks
# ----------------------------------------------------------------------------------------------------------------------
def _tower_specs(layers, names, prefix, pre_name):
    L = len(layers)
    if L == 1:
        return [dict(key=prefix + 'start', module=layers[0], kind='pre', layer_index=-1, block_number=0,
                     position='start', hook_name=pre_name),
                dict(key=prefix + 'end', module=layers[0], kind='out', layer_index=0, block_number=1,
                     position='end', hook_name=names[0])]
    idx = [('start', 0), ('middle', (L - 1) // 2), ('end', L - 1)]
    seen, specs = set(), []
    for pos, i in idx:
        if i in seen:
            continue
        seen.add(i)
        specs.append(dict(key=prefix + pos, module=layers[i], kind='out', layer_index=i, block_number=i + 1,
                          position=pos, hook_name=names[i]))
    return specs


def hook_specs(model, net):
    """Where to read the three block outputs. GTN keys are 'step/<pos>' and 'channel/<pos>'."""
    fam = family(model)
    if fam == 'vanilla':
        layers = [l.hook_resid_post for l in net.encoder.layers]
        return _tower_specs(layers, ['encoder.layers.{}.hook_resid_post'.format(i) for i in range(len(layers))], '',
                            None)
    if fam == 'gtn':
        s1 = _tower_specs(list(net.encoder_list_1), ['encoder_list_1.{}'.format(i) for i in range(len(net.encoder_list_1))],
                          'step/', None)
        s2 = _tower_specs(list(net.encoder_list_2), ['encoder_list_2.{}'.format(i) for i in range(len(net.encoder_list_2))],
                          'channel/', None)
        if len(s1) == 2 or len(s2) == 2:
            raise CheckFailed('1-layer GTN towers are not supported')
        return s1 + s2
    layers = list(net.transformer_encoder.layers)
    return _tower_specs(layers, ['transformer_encoder.layers.{}'.format(i) for i in range(len(layers))], '',
                        'transformer_encoder.layers.0 (forward pre-hook: input of block 1 = input projection + '
                        'learnable positional encoding)')


def _out_to_ntd(fam, out):
    if fam == 'vanilla':
        return out
    if fam == 'gtn':
        return out[0]                                  # Encoder returns (x, score)
    return out.permute(1, 0, 2)                        # TST encoder is seq-first [T, N, d]


@contextlib.contextmanager
def capture(model, specs, store):
    """Registers read-only hooks that put each hook's [N, T, d] tensor into store[key]; always removes them."""
    fam = family(model)
    handles = []
    try:
        for s in specs:
            if s['kind'] == 'pre':
                handles.append(s['module'].register_forward_pre_hook(
                    lambda m, args, k=s['key']: store.__setitem__(k, args[0].permute(1, 0, 2))))
            else:
                handles.append(s['module'].register_forward_hook(
                    lambda m, i, o, k=s['key']: store.__setitem__(k, _out_to_ntd(fam, o))))
        yield store
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def replace_hook(model, module, fn, pre=False):
    """Replace a block output (or, pre=True, a block input) by fn(activation [N, T, d]) and hand it back to the model
    in the layer's own format: vanilla tensor, GTN tuple (x, score), TST seq-first [T, N, d]. For patching, steering,
    SAE splice-in. Usage: with replace_hook('gtn', net.encoder_list_1[7], f): logits = forward(...)[0]"""
    fam = family(model)
    if pre:
        if fam != 'tst':
            raise ValueError('pre-hooks are only used for TST')

        def hook(m, args):
            return (fn(args[0].permute(1, 0, 2)).permute(1, 0, 2),) + tuple(args[1:])
        h = module.register_forward_pre_hook(hook)
    else:
        def hook(m, i, o):
            if fam == 'vanilla':
                return fn(o)
            if fam == 'gtn':
                return (fn(o[0]), o[1])
            return fn(o.permute(1, 0, 2)).permute(1, 0, 2)
        h = module.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


# ----------------------------------------------------------------------------------------------------------------------
# readout: end activations -> logits
# ----------------------------------------------------------------------------------------------------------------------
READOUT_FORMULA = {
    'vanilla': 'logits = W @ LayerNorm(acts/end[:, 0]; ln_final_weight, ln_final_bias, eps) + b   ([CLS] = position 0)',
    'gtn': ('e1 = acts/step/end.reshape(N, T*d) (time-major); e2 = acts/channel/end.reshape(N, C*d) (channel-major); '
            'g = softmax(gate_W @ [e1, e2] + gate_b); logits = out_W @ [g[:, 0:1] * e1, g[:, 1:2] * e2] + out_b'),
    'tst': 'logits = W @ acts/end.reshape(N, T*d) + b   (flatten time-major; exact_arch: no final activation)',
}
ATTRIBUTION_NOTE = {
    'vanilla': 'linear in acts/end only with the LayerNorm scale held fixed',
    'gtn': 'linear in the activations only with the gate g held fixed (use /outputs/gate)',
    'tst': 'exactly linear in acts/end',
}


def readout_params(model, net):
    fam = family(model)
    if fam == 'vanilla':
        ln = net.encoder.ln_final
        return dict(ln_final_weight=ln.weight, ln_final_bias=ln.bias, W=net.classifier.weight,
                    b=net.classifier.bias), dict(eps=float(ln.eps))
    if fam == 'gtn':
        return dict(gate_W=net.gate.weight, gate_b=net.gate.bias, out_W=net.output_linear.weight,
                    out_b=net.output_linear.bias), {}
    return dict(W=net.output_layer.weight, b=net.output_layer.bias), {}


def readout_logits(model, P, attrs, end, end_channel=None, gate=None):
    """Logits from the end activations (torch, [N, T_tok, d]). GTN: end = step tower, end_channel = channel tower;
    pass `gate` to hold the gate fixed. Returns (logits, gate or None)."""
    fam = family(model)
    if fam == 'vanilla':
        z = F.layer_norm(end[:, 0], (end.shape[-1],), P['ln_final_weight'], P['ln_final_bias'], attrs['eps'])
        return F.linear(z, P['W'], P['b']), None
    if fam == 'gtn':
        e1, e2 = end.reshape(end.shape[0], -1), end_channel.reshape(end_channel.shape[0], -1)
        if gate is None:
            gate = F.softmax(F.linear(torch.cat([e1, e2], dim=-1), P['gate_W'], P['gate_b']), dim=-1)
        enc = torch.cat([e1 * gate[:, 0:1], e2 * gate[:, 1:2]], dim=-1)
        return F.linear(enc, P['out_W'], P['out_b']), gate
    return F.linear(end.reshape(end.shape[0], -1), P['W'], P['b']), None


# ----------------------------------------------------------------------------------------------------------------------
# HDF5 writer
# ----------------------------------------------------------------------------------------------------------------------
class _ActWriter(object):
    """Buffered writer of [N, T_tok, d] float16 arrays into chunked HDF5 datasets."""

    def __init__(self, h5):
        self.h5, self.buf, self.pos, self.flush_rows = h5, {}, {}, {}

    def add(self, name, arr, n_total, attrs):
        if name not in self.h5:
            _, t, d = arr.shape
            rows = int(min(max(CHUNK_BYTES // (t * d * 2), 1), 256, n_total))
            ds = self.h5.create_dataset(name, shape=(n_total, t, d), dtype='float16', chunks=(rows, t, d))
            for k, v in attrs.items():
                ds.attrs[k] = v
            self.buf[name], self.pos[name], self.flush_rows[name] = [], 0, rows * 4
        self.buf[name].append(arr)
        if sum(len(a) for a in self.buf[name]) >= self.flush_rows[name]:
            self.flush(name)

    def flush(self, name=None):
        for n in ([name] if name else list(self.buf)):
            if self.buf[n]:
                a = np.concatenate(self.buf[n])
                self.h5[n][self.pos[n]: self.pos[n] + len(a)] = a
                self.pos[n] += len(a)
                self.buf[n] = []


def _str_attr(values):
    import h5py
    return np.array([str(v) for v in values], dtype=h5py.string_dtype())


def _json(obj):
    return json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))


# ----------------------------------------------------------------------------------------------------------------------
# the capture
# ----------------------------------------------------------------------------------------------------------------------
class Capture(object):
    """One model x dataset. Call: locate(), load_model(), load_data(), pass_a(), pass_b(), finish(), summary()."""

    def __init__(self, model, dataset, run, input_root='/kaggle/input', output_dir='/kaggle/working',
                 data_dir=None, run_root=None, code_dir=None, expected='auto', expected_layers=None,
                 expected_params=None, batch_size=None, device=None, mi_split_seed=0, file_name=None):
        family(model)
        if dataset not in DATASETS:
            raise ValueError('dataset must be one of {}'.format(DATASETS))
        self.model, self.dataset, self.run = model, dataset, dict(run)
        self.fam = family(model)
        self.input_root, self.output_dir = input_root, output_dir
        self.data_dir, self.run_root, self.code_dir = data_dir, run_root, code_dir
        self.expected = EXPECTED[dataset] if expected == 'auto' else expected
        self.expected_layers, self.expected_params = expected_layers, expected_params
        self.batch_size_override, self.mi_split_seed = batch_size, mi_split_seed
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.name = file_name or '{}_{}'.format(model, dataset)
        self.path = os.path.join(output_dir, self.name + '.h5')
        self.partial = self.path + '.partial'
        self.checks, self.t0 = {}, time.time()
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    # -- helpers ---------------------------------------------------------------------------------------------------
    def _check(self, name, passed, **details):
        self.checks[name] = dict(passed=bool(passed), **details)
        log('  [{}] {}  {}'.format('PASS' if passed else 'FAIL', name,
                                   ', '.join('{}={}'.format(k, v) for k, v in details.items())))
        if not passed:
            self._abort('check {} failed: {}'.format(name, details))

    def _abort(self, msg):
        if os.path.exists(self.partial):
            try:
                if getattr(self, 'h5', None) is not None:
                    self.h5.close()
            except Exception:
                pass
            os.remove(self.partial)
            log('  removed', self.partial)
        raise CheckFailed(msg)

    def _batches(self, n, bs):
        for s in range(0, n, bs):
            yield s, min(s + bs, n)

    def _tensor_batch(self, s, e):
        xb = torch.from_numpy(self.inp['x'][s:e]).to(self.device)
        aux = self.inp['aux']
        if aux is None:
            return xb, None
        return xb, torch.from_numpy(aux[s:e]).to(self.device)

    # -- steps -----------------------------------------------------------------------------------------------------
    def locate(self):
        log('== locate inputs')
        self.data_dir = locate_data(self.dataset, self.input_root, self.data_dir)
        search = self.run_root or self.input_root
        extracted = None
        try:
            self.paths = locate_run(self.model, self.dataset, self.run, search)
        except FileNotFoundError as err:
            log('  run not found as plain files ({}); looking inside .zip files'.format(str(err)[:120]))
            extracted = extract_zipped_runs(self.model, self.run, search)
            if extracted is None:
                raise
            self.paths = locate_run(self.model, self.dataset, self.run, extracted)
        near = self.paths.get('run_root') or self.paths['run_dir']
        roots = ([extracted] if extracted else []) + [self.input_root]   # e.g. vtsc/ inside the Vanilla zip first
        for i, root in enumerate(roots):
            try:
                self.code_dir = locate_code(self.model, root, near=near, code_dir=self.code_dir)
                break
            except FileNotFoundError:
                if i == len(roots) - 1:
                    raise
        if extracted:
            self.paths['extracted_from_zip'] = extracted
        for k, v in [('data', self.data_dir), ('code', self.code_dir)] + sorted(self.paths.items()):
            log('  {:<17} {}'.format(k, v))
        use_code(self.code_dir)
        return self

    def load_model(self):
        log('== load model')
        self.net, self.info = load_model(self.model, self.paths, self.device)
        self.batch_size = int(self.batch_size_override or self.info['batch_size'])
        self.specs = hook_specs(self.model, self.net)
        layers = {s['key']: s['layer_index'] for s in self.specs}
        log('  epoch {} | {:,} parameters | {} layers{} | batch size {} | device {}'.format(
            self.info['epoch'], self.info['parameters'], self.info['n_layers'],
            ' per tower' if self.fam == 'gtn' else '', self.batch_size, self.device))
        log('  hooks: ' + ', '.join('{} <- {}{}'.format(s['key'], s['hook_name'], ' (pre)' if s['kind'] == 'pre' else '')
                                    for s in self.specs))
        if self.expected_layers is not None and layers != self.expected_layers:
            raise CheckFailed('hook layers {} != expected {}'.format(layers, self.expected_layers))
        if self.expected_params is not None and self.info['parameters'] != self.expected_params:
            raise CheckFailed('{:,} parameters != expected {:,}'.format(self.info['parameters'], self.expected_params))
        self.ckpt_sha = sha256_file(self.paths['checkpoint'])
        return self

    def load_data(self):
        log('== load data')
        t = time.time()
        self.raw = read_raw(self.dataset, self.data_dir)
        log('  shared reader: x_raw {} | train {} / test {} | {:.1f} s'.format(
            self.raw['x_raw'].shape, self.raw['n_train'], self.raw['n_test'], time.time() - t))
        t = time.time()
        self.inp = model_input(self.model, self.dataset, self.data_dir, self.paths, self.info)
        log('  model pipeline: input {} | {:.1f} s'.format(self.inp['x'].shape, time.time() - t))
        raw, inp = self.raw, self.inp
        N, T, C = raw['x_raw'].shape
        K = len(inp['class_names'])
        # Check 5: model input == formula(x_raw, norm)
        rec = recompute_input(self.model, raw['x_raw'], inp['norm'])
        diff = float(np.abs(rec - inp['x']).max()) if rec.shape == inp['x'].shape else float('inf')
        self._check('5_input_formula', diff < 1e-5, max_abs_diff=diff)
        # Check 6: counts, shapes, labels, MI split
        problems = []
        if inp['x'].shape != (N, T, C):
            problems.append('model input {} != x_raw {}'.format(inp['x'].shape, (N, T, C)))
        if inp['n_train'] != raw['n_train']:
            problems.append('n_train {} != {}'.format(inp['n_train'], raw['n_train']))
        if self.fam == 'vanilla' and not (inp['aux'] == T).all():
            problems.append('Vanilla lengths are not all T (padding)')
        if self.fam == 'tst' and not inp['aux'].all():
            problems.append('TST padding mask is not all True')
        if self.expected:
            e = self.expected
            for k, v in (('n_train', raw['n_train']), ('n_test', raw['n_test']), ('T', T), ('C', C), ('K', K)):
                if e[k] != v:
                    problems.append('{}={} expected {}'.format(k, v, e[k]))
        if problems:
            self._check('6_counts_labels_split', False, problems=problems)
        self.class_to_raw = build_class_to_raw(inp['y_true'], raw['label_raw'], K)
        self.mi_split = make_mi_split(self.dataset, raw['label_raw'], raw['split'], self.mi_split_seed)
        self.mi_counts = mi_counts(raw['label_raw'], self.mi_split)
        if self.dataset == 'ECG5000':
            ok = True
            for l, counts in self.mi_counts.items():      # rule: all TRAIN + floor(n_test / 2) of each label
                n_tr = int(((raw['label_raw'] == l) & (raw['split'] == 0)).sum())
                n_te = int(((raw['label_raw'] == l) & (raw['split'] == 1)).sum())
                ok = ok and counts == (n_tr + n_te // 2, n_te - n_te // 2)
            if self.expected:
                ok = ok and self.mi_counts == self.expected['mi_counts'] and (
                    int((self.mi_split == 0).sum()), int((self.mi_split == 1).sum())) == self.expected['mi_totals']
        else:
            ok = np.array_equal(self.mi_split, raw['split'])
        self._check('6_counts_labels_split', ok, N=N, T=T, C=C, K=K, class_to_raw=self.class_to_raw,
                    mi_train=int((self.mi_split == 0).sum()), mi_test=int((self.mi_split == 1).sum()))
        log('  classes: ' + ', '.join('{}={} (raw {})'.format(i, n, r) for i, (n, r) in
                                      enumerate(zip(inp['class_names'], self.class_to_raw))))
        log('  MI split per raw label (MI-train, MI-test): {}'.format(self.mi_counts))
        return self

    @torch.no_grad()
    def _predict(self, net, idx_from=0):
        N = len(self.inp['x'])
        logits, gates = [], []
        for s, e in self._batches(N - idx_from, self.batch_size):
            xb, ab = self._tensor_batch(idx_from + s, idx_from + e)
            lo, g = forward(self.model, net, xb, ab)
            logits.append(lo.float().cpu())
            if g is not None:
                gates.append(g.float().cpu())
        return torch.cat(logits).numpy(), (torch.cat(gates).numpy() if gates else None)

    def _compare_saved(self, logits_test, saved, tag):
        """Per-sample comparison with saved predictions; returns details dict and pass flag."""
        import pandas as pd  # noqa: F401
        y_test = self.inp['y_true'][self.raw['split'] == 1]
        if len(saved) != len(y_test):
            return dict(problem='{} saved predictions, {} test samples'.format(len(saved), len(y_test))), False
        if not np.array_equal(saved['true'].to_numpy(), y_test):
            return dict(problem='saved true labels differ from y_true: sample order or labels differ'), False
        pred = logits_test.argmax(1)
        top2 = np.sort(logits_test, axis=1)[:, -2:]
        margin = top2[:, 1] - top2[:, 0]
        mism = pred != saved['pred'].to_numpy()
        unexplained = mism & (margin >= NEAR_TIE)
        near = np.flatnonzero(mism & (margin < NEAR_TIE))
        det = dict(mismatches=int(mism.sum()), near_ties=int(len(near)), unexplained=int(unexplained.sum()),
                   recomputed_acc=round(100 * float((pred == y_test).mean()), 4),
                   saved_acc=round(100 * float((saved['pred'].to_numpy() == y_test).mean()), 4))
        self.near_tie_samples = [int(i) for i in np.flatnonzero(self.raw['split'] == 1)[near]]
        return det, unexplained.sum() == 0

    def pass_a(self):
        """Pass A (no hooks): logits of all samples, then Check 2 against the predictions saved during training."""
        import pandas as pd
        log('== pass A (no hooks): {} samples'.format(len(self.inp['x'])))
        t = time.time()
        self.logits, self.gate = self._predict(self.net)
        self.y_pred = self.logits.argmax(1).astype(np.int64)
        test = self.raw['split'] == 1
        y_test = self.inp['y_true'][test]
        log('  {:.1f} s | train acc {:.2f}% | test acc {:.2f}%'.format(
            time.time() - t, 100 * (self.y_pred[~test] == self.inp['y_true'][~test]).mean(),
            100 * (self.y_pred[test] == y_test).mean()))
        self.near_tie_samples = []
        if self.fam == 'vanilla':
            saved = pd.read_csv(self.paths['predictions'])
            det, ok = self._compare_saved(self.logits[test], saved, 'main')
            self.reported_acc = det.get('saved_acc')
            self._check('2_trained_model', ok, **det)
        elif self.fam == 'tst':
            saved = pd.read_csv(self.paths['predictions']).sort_values('ID').reset_index(drop=True)
            if not np.array_equal(saved['ID'].to_numpy(), np.arange(len(saved))):
                self._check('2_trained_model', False, problem='saved IDs are not 0..n_test-1')
            det, ok = self._compare_saved(self.logits[test], saved, 'main')
            z = self.logits[test] - self.logits[test].max(1, keepdims=True)
            probs = np.exp(z) / np.exp(z).sum(1, keepdims=True)
            saved_probs = saved[['prob_' + n for n in self.inp['class_names']]].to_numpy()
            det['max_prob_diff'] = float(np.abs(probs - saved_probs).max())
            res = _read_json(self.paths['results'])
            self.reported_acc = round(100 * float(res['test_final_epoch']['accuracy']), 4)
            det['results_json_acc'] = self.reported_acc
            ok = ok and det['max_prob_diff'] < 1e-4 and (
                abs(det['recomputed_acc'] - self.reported_acc) < 1e-6 or det['near_ties'] > 0)
            self._check('2_trained_model', ok, **det)
        else:
            from sklearn.metrics import f1_score
            saved = pd.read_csv(self.paths['predictions'])
            net_b, info_b = load_model(self.model, self.paths, self.device, which='check')
            lb, _ = self._predict(net_b, idx_from=self.raw['n_train'])
            del net_b
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            det_a, ok_a = self._compare_saved(lb, saved, 'best_model')
            ties_a = list(self.near_tie_samples)
            self._check('2a_order_and_preprocessing (best_model.pt vs test_predictions.csv)', ok_a, **det_a)
            m = _read_json(self.paths['metrics'])
            pred = self.y_pred[test]
            acc = round(100 * float((pred == y_test).mean()), 4)
            f1 = round(100 * float(f1_score(y_test, pred, average='macro', zero_division=0)), 4)
            top2 = np.sort(self.logits[test], axis=1)[:, -2:]
            n_near = int((top2[:, 1] - top2[:, 0] < NEAR_TIE).sum())
            self.reported_acc = m['test_accuracy_best_train_loss_model']
            exact = acc == round(m['test_accuracy_best_train_loss_model'], 4) and \
                f1 == round(m['test_macro_f1_best_train_loss_model'], 4)
            explained = abs(acc - self.reported_acc) <= 100.0 * n_near / len(y_test) + 1e-9
            self.near_tie_samples = ties_a
            self._check('2b_trained_model (best_train_loss_model.pt vs metrics.json)', exact or (n_near > 0 and explained),
                        recomputed_acc=acc, metrics_acc=m['test_accuracy_best_train_loss_model'], recomputed_f1=f1,
                        metrics_f1=m['test_macro_f1_best_train_loss_model'], near_ties=n_near,
                        exact=bool(exact))
        return self

    def pass_b(self):
        """Pass B (hooks): activations of all samples written to the .partial HDF5 file; Checks 1, 3a, 4 on the fly."""
        import h5py
        N = len(self.inp['x'])
        log('== pass B (hooks): {} samples -> {}'.format(N, self.partial))
        os.makedirs(self.output_dir, exist_ok=True)
        if os.path.exists(self.partial):
            os.remove(self.partial)
        self.h5 = h5py.File(self.partial, 'w')
        self._write_data()
        writer = _ActWriter(self.h5)
        P, P_attrs = readout_params(self.model, self.net)
        stats = {s['key']: dict(maxabs=0.0, finite=True, se=0.0, ss=0.0) for s in self.specs}
        d1 = d3 = 0.0
        scale = max(1.0, float(np.abs(self.logits).max()))
        T, C = self.raw['x_raw'].shape[1:]
        t = time.time()
        store = {}
        with torch.no_grad(), capture(self.model, self.specs, store):
            for s, e in self._batches(N, self.batch_size):
                store.clear()
                xb, ab = self._tensor_batch(s, e)
                lo, g = forward(self.model, self.net, xb, ab)
                d1 = max(d1, float((lo.float().cpu() - torch.from_numpy(self.logits[s:e])).abs().max()))
                for spec in self.specs:
                    a = store[spec['key']].float()
                    tok = (T + 1 if self.fam == 'vanilla' else C if spec['key'].startswith('channel/') else T)
                    if a.shape[0] != e - s or a.shape[1] != tok:
                        self._abort('hook {} gave shape {}, expected [{}, {}, d]'.format(
                            spec['key'], tuple(a.shape), e - s, tok))
                    st = stats[spec['key']]
                    st['finite'] = st['finite'] and bool(torch.isfinite(a).all())
                    st['maxabs'] = max(st['maxabs'], float(a.abs().max()))
                    a16 = a.half()
                    st['se'] += float(((a16.float() - a) ** 2).sum())
                    st['ss'] += float((a ** 2).sum())
                    writer.add('acts/' + spec['key'], a16.cpu().numpy(), N,
                               dict(hook_name=spec['hook_name'], layer_index=spec['layer_index'],
                                    block_number=spec['block_number'], position=spec['position'],
                                    hook_kind='forward_pre_hook' if spec['kind'] == 'pre' else 'forward_hook'))
                if self.fam == 'gtn':
                    r, _ = readout_logits(self.model, P, P_attrs, store['step/end'].float(), store['channel/end'].float())
                else:
                    r, _ = readout_logits(self.model, P, P_attrs, store['end'].float())
                d3 = max(d3, float((r.float() - lo.float()).abs().max()))
        writer.flush()
        log('  {:.1f} s'.format(time.time() - t))
        self.fp16_stats = {k: dict(max_abs=round(v['maxabs'], 4), finite=v['finite'],
                                   rel_err=float(np.sqrt(v['se'] / max(v['ss'], 1e-30)))) for k, v in stats.items()}
        self._check('1_hooks_do_not_change_logits', d1 <= 1e-6, max_abs_diff=d1,
                    note='exact' if d1 == 0 else 'GPU non-determinism below 1e-6')
        self._check('3a_readout_fp32', d3 <= 1e-4 * scale, max_abs_diff=d3, tolerance=1e-4 * scale)
        self._check('4_fp16_cast', all(v['finite'] and v['maxabs'] < FP16_MAX for v in stats.values()),
                    **{k: 'max|x|={max_abs} rel_err={rel_err:.2e}'.format(**v) for k, v in self.fp16_stats.items()})
        return self

    def _write_data(self):
        raw, inp, h = self.raw, self.inp, self.h5
        g = h.create_group('data')
        g.create_dataset('x_raw', data=raw['x_raw'])
        g.create_dataset('label_raw', data=raw['label_raw'].astype(np.int64))
        g.create_dataset('y_true', data=inp['y_true'].astype(np.int64))
        g.create_dataset('split', data=raw['split'].astype(np.uint8))
        g.create_dataset('mi_split', data=self.mi_split.astype(np.uint8))
        g.create_dataset('sample_id', data=raw['sample_id'].astype(np.int64))
        if raw['subject_id'] is not None:
            g.create_dataset('subject_id', data=raw['subject_id'].astype(np.int64))
        g['y_true'].attrs['class_names'] = _str_attr(inp['class_names'])
        g['y_true'].attrs['class_to_raw'] = np.asarray(self.class_to_raw, np.int64)
        g['split'].attrs['meaning'] = "the model's own split: 0 = TRAIN, 1 = TEST"
        g['mi_split'].attrs['meaning'] = '0 = MI-train, 1 = MI-test'
        g['mi_split'].attrs['rule'] = MI_SPLIT_RULE.get(self.dataset, MI_SPLIT_RULE['default'])
        g['sample_id'].attrs['meaning'] = 'index of the sample within its original TRAIN or TEST file'
        if inp['norm'] is not None:
            n = h.create_group('norm')
            n.create_dataset('mean', data=inp['norm']['mean'])
            n.create_dataset('std', data=inp['norm']['std'])
            n.attrs['formula'] = inp['norm']['formula']

    @torch.no_grad()
    def finish(self):
        """Check 3b on the stored fp16 data, readout weights, outputs, attributes, rename .partial -> .h5."""
        log('== finish')
        h = self.h5
        o = h.create_group('outputs')
        o.create_dataset('logits', data=self.logits.astype(np.float32))
        o.create_dataset('y_pred', data=self.y_pred.astype(np.int64))
        if self.gate is not None:
            o.create_dataset('gate', data=self.gate.astype(np.float32))
            o['gate'].attrs['meaning'] = 'softmax gate weights: column 0 = step-wise tower, column 1 = channel-wise tower'
        P, P_attrs = readout_params(self.model, self.net)
        r = h.create_group('readout')
        for k, v in P.items():
            r.create_dataset(k, data=v.detach().float().cpu().numpy())
        for k, v in P_attrs.items():
            r.attrs[k] = v
        r.attrs['formula'] = READOUT_FORMULA[self.fam]
        r.attrs['attribution_note'] = ATTRIBUTION_NOTE[self.fam]
        # Check 3b: logits from the stored fp16 end activations
        N = len(self.logits)
        end_key = 'acts/step/end' if self.fam == 'gtn' else 'acts/end'
        d3b, flips = 0.0, 0
        for s, e in self._batches(N, max(self.batch_size, 64)):
            end = torch.from_numpy(h[end_key][s:e].astype(np.float32)).to(self.device)
            endc = (torch.from_numpy(h['acts/channel/end'][s:e].astype(np.float32)).to(self.device)
                    if self.fam == 'gtn' else None)
            lo, _ = readout_logits(self.model, P, P_attrs, end, endc)
            lo = lo.float().cpu().numpy()
            d3b = max(d3b, float(np.abs(lo - self.logits[s:e]).max()))
            flips += int((lo.argmax(1) != self.y_pred[s:e]).sum())
        self.checks['3b_readout_fp16'] = dict(passed=True, max_abs_diff=d3b, flipped_predictions=flips,
                                              note='reported, not a failure condition')
        log('  [INFO] 3b_readout_fp16  max_abs_diff={:.3g}, flipped_predictions={} of {}'.format(d3b, flips, N))
        self._write_attrs()
        h.flush()
        h.close()
        self.h5 = None
        if os.path.exists(self.path):
            os.remove(self.path)
        os.replace(self.partial, self.path)
        report = dict(file=self.path, model=self.model, dataset=self.dataset, checks=self.checks,
                      mi_counts=self.mi_counts, near_tie_samples=self.near_tie_samples,
                      size_bytes=os.path.getsize(self.path), minutes=round((time.time() - self.t0) / 60, 2))
        with open(os.path.join(self.output_dir, self.name + '_capture_report.json'), 'w') as f:
            f.write(_json(report))
        log('  wrote {} ({:.2f} GB)'.format(self.path, os.path.getsize(self.path) / 1e9))
        return self

    def _write_attrs(self):
        raw, inp, info, a = self.raw, self.inp, self.info, self.h5.attrs
        N, T, C = raw['x_raw'].shape
        cfg = info['config']
        a['model'] = self.model
        a['variant'] = {'vanilla': 'mi', 'gtn': 'best_train_loss', 'tst-sup': 'a2 supervised',
                        'tst-ft': 'b3 pretrained + fine-tuned'}[self.model]
        a['seed'] = str(self.run.get('seed', cfg.get('SEED', cfg.get('seed', ''))))
        a['dataset'] = self.dataset
        a['checkpoint_path'] = self.paths['checkpoint']
        a['checkpoint_sha256'] = self.ckpt_sha
        if 'check_checkpoint' in self.paths:
            a['check_checkpoint_path'] = self.paths['check_checkpoint']
        a['epoch'] = str(info['epoch'])
        a['model_config'] = _json(cfg)
        a['parameters'] = info['parameters']
        a['class_names'] = _str_attr(inp['class_names'])
        a['class_to_raw'] = np.asarray(self.class_to_raw, np.int64)
        a['channel_names'] = _str_attr(raw['channel_names'])
        a['T'], a['C'], a['K'], a['N'] = T, C, len(inp['class_names']), N
        a['N_train'], a['N_test'] = raw['n_train'], raw['n_test']
        a['T_tok'] = T + 1 if self.fam == 'vanilla' else T
        if self.fam == 'gtn':
            a['T_tok_channel'] = C
        a['d_model'] = int(self.h5[('acts/step/end' if self.fam == 'gtn' else 'acts/end')].shape[-1])
        a['n_layers'] = info['n_layers']
        a['hooks'] = _json([{k: v for k, v in s.items() if k != 'module'} for s in self.specs])
        if self.fam == 'vanilla':
            a['cls_position'] = 0
        if self.fam == 'tst':
            a['has_middle'] = any(s['position'] == 'middle' for s in self.specs)
        a['norm_formula'] = inp['norm']['formula'] if inp['norm'] else 'none: raw values, NaN -> 0 (GTN repo protocol)'
        a['mi_split_rule'] = MI_SPLIT_RULE.get(self.dataset, MI_SPLIT_RULE['default'])
        a['mi_split_seed'] = self.mi_split_seed
        a['mi_counts'] = _json(self.mi_counts)
        a['x_raw_sha256'] = sha256_array(raw['x_raw'])
        a['label_raw_sha256'] = sha256_array(raw['label_raw'].astype(np.int64))
        a['mi_split_sha256'] = sha256_array(self.mi_split.astype(np.uint8))
        a['token_order'] = 'acts[n, t] = token t of sample n; as a token matrix: row = n * T_tok + t'
        a['torch_version'] = str(torch.__version__)        # TorchVersion is a str subclass h5py cannot store
        a['gpu'] = str(torch.cuda.get_device_name(0)) if self.device.type == 'cuda' else 'cpu'
        a['capture_dtype'], a['storage_dtype'] = 'float32', 'float16'
        a['batch_size'] = self.batch_size
        a['reported_test_acc'] = float(self.reported_acc) if self.reported_acc is not None else float('nan')
        test = raw['split'] == 1
        a['recomputed_test_acc'] = round(100 * float((self.y_pred[test] == inp['y_true'][test]).mean()), 4)
        a['checks'] = _json(self.checks)
        a['near_tie_samples'] = _json(self.near_tie_samples)
        a['mi_io_version'] = __version__
        a['created_utc'] = datetime.datetime.utcnow().isoformat(timespec='seconds') + 'Z'

    def summary(self):
        import h5py
        log('== summary: {}'.format(self.path))
        with h5py.File(self.path, 'r') as f:
            rows = []
            f.visititems(lambda n, o: rows.append((n, o)) if isinstance(o, h5py.Dataset) else None)
            log('  {:<24} {:<22} {:<8} {:<20} {:>10}'.format('array', 'shape', 'dtype', 'chunks', 'MB'))
            for n, o in rows:
                log('  {:<24} {:<22} {:<8} {:<20} {:>10.1f}'.format(n, str(o.shape), str(o.dtype), str(o.chunks),
                                                                   o.size * o.dtype.itemsize / 1e6))
            log('  file size {:.3f} GB | N={} T={} C={} K={} T_tok={} d_model={}'.format(
                os.path.getsize(self.path) / 1e9, f.attrs['N'], f.attrs['T'], f.attrs['C'], f.attrs['K'],
                f.attrs['T_tok'], f.attrs['d_model']))
            log('  reported test acc {:.2f}% | recomputed {:.2f}%'.format(f.attrs['reported_test_acc'],
                                                                       f.attrs['recomputed_test_acc']))
        log('  checks:')
        for k, v in self.checks.items():
            log('    {:<70} {}'.format(k, 'PASS' if v['passed'] else 'FAIL'))
        log('  MI split (MI-train, MI-test) per raw label: {}'.format(self.mi_counts))
        log('  near-tie samples (Check 2): {}'.format(self.near_tie_samples))
        log('  total {:.1f} min'.format((time.time() - self.t0) / 60))
        return self

    def run_all(self):
        return self.locate().load_model().load_data().pass_a().pass_b().finish().summary()


def open_dataset(path):
    """Convenience reader for MI work: returns an open h5py.File (read-only)."""
    import h5py
    return h5py.File(path, 'r')


def token_matrix(h5, key, mi=0):
    """Load one hook array fully into RAM as a [n_tokens, d] float16 token matrix of the samples with mi_split == mi
    (0 = MI-train, 1 = MI-test). Shuffle the rows yourself before SAE training."""
    sel = np.asarray(h5['data/mi_split'][:]) == mi
    a = h5['acts/' + key][:]
    a = a[sel]
    return a.reshape(-1, a.shape[-1])
