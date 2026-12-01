"""
Local end-to-end test of the on-the-fly FordA SAE pipeline on SYNTHETIC FordA-shaped data (no Kaggle, CPU).

1. writes fake `tst-datasets/FordA/FordA_{TRAIN,TEST}.ts` (1 channel, labels -1 / 1) and a code dataset (sae.py,
   mi_io.py, online_acts.py),
2. trains TINY models with each project's OWN training code (vtsc 3 seeds, GTN run_kaggle with 8 blocks, TST supervised
   1 block and "fine-tuned" 3 blocks), so checkpoints and saved predictions have the genuine formats,
3. module tests, one subprocess per model (one codebase per process):
   - online capture == the arrays the old capture pipeline (mi_io.Capture.run_all) writes to its .h5, byte for byte
   - vanilla: the seed with the median saved test accuracy is chosen
   - validation split by series; the source record reaches ckpt.pt / sae_best.pt / sae_final.pt
   - splice_eval: self-checks pass (identity == clean, spliced == sae.reconstruct, corner == token_mean + b_dec/s),
     vanilla [CLS] is never changed by any pass, intervals contain their point estimates, files written
   - an SAE trained without centring is refused by splice_eval
4. generates the 4 notebooks and executes each with nbclient (paths overridden, small config, CPU).

Run:  python tests_online/dryrun_online_forda.py --work_dir <empty folder>   [--skip_notebooks]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RELU = os.path.dirname(HERE)
MODELS_ROOT = os.environ.get("MODELS_ROOT", r"E:\models")
T_FAKE, N_TRAIN, N_TEST = 48, 60, 40
TAGS = {"tst-sup": "L1_H2_D8_F16", "tst-ft": "L3_H2_D8_F16"}
SITES = {"vanilla": (2, None), "tst-sup": (1, None), "tst-ft": (2, None), "gtn": (4, "step")}


def run_spec(model):
    if model.startswith("tst"):
        return dict(tag=TAGS[model])
    return None                                     # the FordA default (vanilla: median seed)


# ---------------------------------------------------------------------------------------------------------- 1. data
def write_ts(path, n, rng):
    labels = ["-1", "1"]
    order = rng.permutation(np.arange(n) % 2)
    t = np.linspace(0, 1, T_FAKE)
    with open(path, "w") as f:
        f.write("@problemName FordA\n@timeStamps false\n@missing false\n@univariate true\n@equalLength true\n"
                "@seriesLength {}\n@classLabel true -1 1\n@data\n".format(T_FAKE))
        for k in order:
            x = np.sin(2 * np.pi * (3 + 4 * k) * t + rng.uniform(0, 6.3)) + 0.4 * rng.standard_normal(T_FAKE)
            f.write(",".join("{:.6f}".format(v) for v in x) + ":" + labels[k] + "\n")


def make_inputs(input_root):
    rng = np.random.default_rng(0)
    d = os.path.join(input_root, "datasets", "someuser", "tst-datasets", "FordA")
    os.makedirs(d, exist_ok=True)
    write_ts(os.path.join(d, "FordA_TRAIN.ts"), N_TRAIN, rng)
    write_ts(os.path.join(d, "FordA_TEST.ts"), N_TEST, rng)
    return d


def code_dataset(input_root):
    d = os.path.join(input_root, "datasets", "someuser", "sae-code")
    os.makedirs(d, exist_ok=True)
    for f in ("sae.py", "mi_io.py", "online_acts.py"):
        shutil.copy(os.path.join(RELU, f), os.path.join(d, f))


# ---------------------------------------------------------------------------------------------------------- 2. runs
VANILLA_TRAIN = r'''
import os, sys, shutil, numpy as np, torch
sys.path.insert(0, {code!r})
from vtsc.model import VanillaTransformerClassifier
from vtsc.data import load_dataset, pad_series, Standardizer
from vtsc.engine import fit, set_seed
from vtsc.reporting import evaluate_checkpoints
data_dir, out_root = {data_dir!r}, {out_root!r}
ds = load_dataset('ts', data_dir, train_file='FordA_TRAIN.ts', test_file='FordA_TEST.ts')
class_names = [str(c) for c in ds['class_names']]
max_len = max(len(s) for s in ds['train_series'] + ds['test_series'])
Xtr, Ltr = pad_series(ds['train_series'], max_len); Xte, Lte = pad_series(ds['test_series'], max_len)
norm = Standardizer().fit(Xtr, Ltr)
tr = tuple(torch.from_numpy(a) for a in (norm.transform(Xtr, Ltr), Ltr, ds['y_train']))
te = tuple(torch.from_numpy(a) for a in (norm.transform(Xte, Lte), Lte, ds['y_test']))
run = 'FordA-vanilla-transformer'
for seed, epochs in ((0, 1), (1, 4), (2, 2)):       # different lengths -> (most likely) different accuracies
    run_dir = os.path.join(out_root, 'vanilla-out-FordA', run, 'mi', 'seed_{{}}'.format(seed))
    set_seed(seed)
    model = VanillaTransformerClassifier(num_channels=1, num_classes=len(class_names), max_len=max_len,
                                         d_model=16, num_heads=2, num_layers=3, dim_feedforward=32)
    cfg = dict(epochs=epochs, batch_size=8, eval_batch_size=16, lr=1e-3, warmup_epochs=1, adam_betas=(0.9, 0.98),
               adam_eps=1e-9, weight_decay=0.0, label_smoothing=0.0, grad_clip=None, amp=False, seed=seed,
               save_epochs=[])
    meta = dict(dataset='FordA', class_names=class_names, max_len=max_len,
                normalization=dict(mean=norm.mean.tolist(), std=norm.std.tolist()))
    fit(model, tr, te, cfg, run_dir, meta=meta, log=lambda *a: None)
    evaluate_checkpoints(os.path.join(run_dir, 'checkpoints'), VanillaTransformerClassifier, te, class_names, run_dir,
                         torch.device('cpu'), 16, amp_enabled=False, log=lambda *a: None)
shutil.copytree(os.path.join({code!r}, 'vtsc'), os.path.join(out_root, 'vanilla-out-FordA', run, 'vtsc'),
                ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
print('vanilla FordA ok')
'''

GTN_TRAIN = r'''
import os, sys
os.environ['MPLBACKEND'] = 'Agg'
sys.path.insert(0, {code!r})
import run_kaggle as rk
from dataset_process import dataset_process_FordA as loader
cfg = rk.make_config(PROTOCOL='repo', EPOCH=5, BATCH_SIZE=3, LR=1e-3, optimizer_name='Adam', d_model=16,
                     d_hidden=32, q=4, v=4, h=2, N=8, dropout=0.2, PLOT=False)
data = loader.load_dataset({data_dir!r}, normalize=cfg['NORMALIZE'], val_fraction=cfg['VAL_FRACTION'], seed=cfg['SEED'])
out = os.path.join({out_root!r}, 'gtn-out-FordA', 'FordA')
net, history, info = rk.train(cfg, data, out, device=rk.torch.device('cpu'), verbose=False)
rk.final_evaluation(cfg, data, out, info, device=rk.torch.device('cpu'), verbose=False)
print('gtn FordA ok')
'''

TST_TRAIN = r'''
import os, sys
sys.path.insert(0, {code!r})
from options import default_config
from main import run_experiment
for model, L in (('tst-sup', 1), ('tst-ft', 3)):
    stage = ('supervised', 'a2_full_train') if model == 'tst-sup' else ('pretrained', 'b3_finetune_full_train')
    exp = 'FordA' + ('_a2_supervised_full' if model == 'tst-sup' else '_b3_finetune_full')
    cfg = default_config(task='classification', data_class='tsra', data_dir={data_dir!r}, pattern='TRAIN',
                         test_pattern='TEST', full_train=True, epochs=3, num_layers=L, num_heads=2, d_model=8,
                         dim_feedforward=16, exact_arch=True, pos_encoding='learnable', activation='gelu',
                         normalization_layer='BatchNorm', batch_size=8,
                         output_dir=os.path.join({out_root!r}, 'tst-out-FordA', 'FordA', *stage, 'L{{}}_H2_D8_F16'.format(L)),
                         experiment_name=exp, records_file='', seed=42, quiet=True, console_log_level='WARNING',
                         key_metric='accuracy', optimizer='RAdam', lr=1e-3)
    res = run_experiment(cfg)
    assert res['status'] == 'completed', res['status']
    print(model, 'FordA ok')
'''


def run_py(code, cwd, env=None):
    p = subprocess.run([sys.executable, "-c", code], cwd=cwd, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8", **(env or {})))
    if p.returncode != 0:
        print(p.stdout[-6000:])
        print(p.stderr[-6000:])
        raise SystemExit("subprocess failed")
    return p.stdout


def make_runs(input_root, data_dir, scratch):
    gtn_code = os.path.join(input_root, "datasets", "someuser", "gtn-custom")
    tst_code = os.path.join(input_root, "datasets", "someuser", "tst-custom-code", "tst_custom")
    shutil.copytree(os.path.join(MODELS_ROOT, "gtn"), gtn_code,
                    ignore=shutil.ignore_patterns("__pycache__", "notebooks", "*.zip", ".git"))
    shutil.copytree(os.path.join(MODELS_ROOT, "tst"), tst_code,
                    ignore=shutil.ignore_patterns("__pycache__", "notebooks", "tests", "*.zip", ".git"))
    van_code = os.path.join(MODELS_ROOT, "vanilla_transformer")
    out_root = os.path.join(input_root, "notebooks", "someuser")
    print(run_py(VANILLA_TRAIN.format(code=van_code, data_dir=data_dir, out_root=out_root), scratch).strip())
    print(run_py(GTN_TRAIN.format(code=gtn_code, data_dir=data_dir, out_root=out_root), scratch,
                 env=dict(MPLBACKEND="Agg")).strip())
    print(run_py(TST_TRAIN.format(code=tst_code, data_dir=data_dir, out_root=out_root), scratch).strip())


# ---------------------------------------------------------------------------------------------------------- 3. modules
MODULE_TEST = r'''
import os, sys, json, glob, numpy as np, pandas as pd, torch, h5py
sys.path.insert(0, {relu!r})
import mi_io, online_acts, sae
model, layer, tower, run, input_root, tmp = {model!r}, {layer!r}, {tower!r}, {run!r}, {input_root!r}, {tmp!r}

# CLS guard: every replacement of a vanilla block output must leave position 0 untouched
calls = dict(n=0)
orig_replace = mi_io.replace_hook
def checked_replace(m, module, fn, pre=False):
    def g(a):
        out = fn(a)
        if m == 'vanilla':
            assert torch.equal(out[:, 0], a[:, 0]), '[CLS] was changed'
        calls['n'] += 1
        return out
    return orig_replace(m, module, g, pre=pre)
mi_io.replace_hook = checked_replace

site = online_acts.OnlineSite(mi_io, model, 'FordA', layer, tower, run=run, input_root=input_root, expected=None,
                              expected_arch=None, device='cpu')
site.prepare()
acts = site.capture(mi=0)
assert acts.dtype == np.float16 and acts.shape[1] == {T}, acts.shape

# vanilla: median seed of the saved last_epoch test accuracies
if model == 'vanilla':
    rows = site.vanilla_seeds
    accs = sorted((r['test_acc'], r['seed']) for r in rows)
    assert len(rows) == 3 and site.run['seed'] == accs[1][1], (rows, site.run)
    print('median seed', site.run['seed'], 'of', accs)

# equivalence with the old capture pipeline (writes the .h5 the other datasets use)
cap = mi_io.Capture(model, 'FordA', site.run, input_root=input_root, output_dir=tmp, expected=None, device='cpu')
cap.run_all()
with h5py.File(cap.path, 'r') as f:
    ref = f['acts/' + site.spec['key']][:]
    mi = f['data/mi_split'][:]
    assert int(f['acts/' + site.spec['key']].attrs['block_number']) == layer
ref = ref[mi == 0]
if model == 'vanilla':
    ref = ref[:, 1:]
assert ref.shape == acts.shape and np.array_equal(ref, acts), 'online capture differs from the .h5 capture'
print('online capture == .h5 capture, byte for byte:', acts.shape)
src = site.source()
assert src['checkpoint_sha256'] == cap.ckpt_sha and src['block_number'] == layer
assert all(v['passed'] for v in src['checks'].values()), src['checks']
json.dumps(src)

# SAE on the in-memory array: split by series, source stored
out = os.path.join(tmp, 'sae_out')
cfg = sae.Config(center='both', pre_bias=True, expansion=2, batch_size=256, total_steps=300, lr=1e-3, l1_coeff=1.0,
                 l1_warmup_frac=0.05, eval_every=100, ckpt_every=100, log_every=50, device='cpu', out_dir=out,
                 val_frac=0.2, dead_window=10000, drop_cls=False, mi_split=None, acts_key=site.spec['key'])
data = sae.ActivationData(acts, cfg)
assert not set(data.val_idx) & set(data.train_idx) and len(data.val_idx) + len(data.train_idx) == len(acts)
assert data.n_train == len(data.train_idx) * acts.shape[1]
data.source = src
sae.train(cfg, data, verbose=False)
for fname in ('sae_final.pt', 'sae_best.pt', 'ckpt.pt'):
    ck = torch.load(os.path.join(out, fname), map_location='cpu', weights_only=False)
    assert ck['source']['checkpoint_sha256'] == cap.ckpt_sha, fname
m, s = sae.load_sae(os.path.join(out, 'sae_final.pt'))
assert m.centering is not None and m.centering.mode == 'both'

# splice
n_before = calls['n']
rep = online_acts.splice_eval(site, m, s, mi=1, n_boot=300, seed=0, out_dir=tmp, sae_lib=sae, verbose=True)
assert calls['n'] > n_before
assert all(v['passed'] for v in rep['checks'].values())
assert rep['n_samples'] == {n_test}
for p, c in rep['ce'].items():
    assert np.isfinite(c['value']) and c['lo'] <= c['value'] + 1e-9 and c['value'] <= c['hi'] + 1e-9, (p, c)
assert abs(rep['ce']['identity']['value'] - rep['ce']['clean']['value']) < 1e-4
assert rep['kl_vs_clean']['clean']['value'] < 1e-9
for k, sc in rep['scores'].items():
    assert (sc['value'] is not None) == sc['defined'] == (sc['denominator']['lo'] > 0), (k, sc)
z = np.load(os.path.join(tmp, 'splice_per_sample.npz'))
assert len(z['ce_spliced']) == {n_test} and os.path.isfile(os.path.join(tmp, 'splice.json'))
json.load(open(os.path.join(tmp, 'splice.json')))

# refused: an SAE without double centring
cfg0 = sae.Config(center='none', expansion=2, batch_size=256, total_steps=20, device='cpu', out_dir=out + '_plain',
                  val_frac=0.2, eval_every=10 ** 9, ckpt_every=10 ** 9, log_every=10)
d0 = sae.ActivationData(acts, cfg0)
sae.train(cfg0, d0, verbose=False)
m0, s0 = sae.load_sae(os.path.join(out + '_plain', 'sae_final.pt'))
try:
    online_acts.splice_eval(site, m0, s0, verbose=False)
    raise SystemExit('uncentred SAE was not refused')
except ValueError as e:
    print('uncentred SAE refused:', str(e)[:60])
print('MODULE TEST OK', model)
'''


def test_pick_seed(work):
    """pick_vanilla_seed on a fake run tree with known accuracies 80 / 60 / 70 % -> seed 2 (median 70%); with one seed
    missing, the lower-middle of the remaining two."""
    import pandas as pd
    sys.path.insert(0, RELU)
    import mi_io
    import online_acts
    root = os.path.join(work, "pick_seed")
    shutil.rmtree(root, ignore_errors=True)
    y = np.array([0, 1] * 5)
    for seed, n_wrong in ((0, 2), (1, 4), (2, 3)):
        d = os.path.join(root, "FordA-vanilla-transformer", "mi", "seed_{}".format(seed))
        os.makedirs(os.path.join(d, "checkpoints"))
        os.makedirs(os.path.join(d, "reports"))
        open(os.path.join(d, "checkpoints", "last_epoch.pt"), "wb").close()
        pred = y.copy()
        pred[:n_wrong] = 1 - pred[:n_wrong]
        pd.DataFrame(dict(true=y, pred=pred)).to_csv(os.path.join(d, "reports", "last_epoch_test_predictions.csv"),
                                                    index=False)
    seed, rows = online_acts.pick_vanilla_seed(mi_io, root)
    assert seed == 2 and sorted(r["test_acc"] for r in rows) == [60.0, 70.0, 80.0], (seed, rows)
    shutil.rmtree(os.path.join(root, "FordA-vanilla-transformer", "mi", "seed_2"))
    seed, rows = online_acts.pick_vanilla_seed(mi_io, root)
    assert seed == 1 and len(rows) == 2, (seed, rows)            # 60% and 80% -> lower-middle = 60% (seed 1)
    print("pick_vanilla_seed OK (80/60/70 -> seed 2; 80/60 -> seed 1)")


# ---------------------------------------------------------------------------------------------------------- 4. notebooks
def execute_notebook(path, model, input_root, working, quick_tests):
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.read(path, as_version=4)
    run = next(c for c in nb.cells if c.cell_type == "code" and c.source.startswith("# ===================== RUN"))
    over = ["INPUT_ROOT = {!r}".format(input_root), "WORK_DIR = {!r}".format(working), "DEVICE = 'cpu'",
            "CHECK_SIZES = False"]
    if model.startswith("tst"):
        over.append("RUN = {!r}".format(run_spec(model)))
    run.source += "\n# ---- dry-run overrides ----\n" + "\n".join(over) + "\n"
    i = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and "# ===================== CONFIG" in c.source)
    nb.cells.insert(i + 1, nbformat.v4.new_code_cell(
        "# ---- dry-run overrides ----\nimport dataclasses\n"
        "cfg = dataclasses.replace(cfg, total_steps=300, batch_size=256, eval_every=100, ckpt_every=100, log_every=50,\n"
        "                          device='cpu', val_frac=0.2, lr=1e-3, l1_coeff=1.0, dead_window=10000)\n"
        "RUN_TESTS = {}\n".format(quick_tests)))
    nb.cells[i + 1]["id"] = "dryrun-override"
    os.makedirs(working, exist_ok=True)
    NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": working}}).execute()
    out = os.path.join(os.path.dirname(working), "executed")
    os.makedirs(out, exist_ok=True)
    nbformat.write(nb, os.path.join(out, os.path.basename(path)))
    text = "\n".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))
    return text


def check_notebook_outputs(working, model):
    import torch
    out = os.path.join(working, "sae_out")
    for f in ("sae_final.pt", "sae_best.pt", "ckpt.pt", "site.json", "splice.json", "splice_per_sample.npz",
              "log.jsonl"):
        assert os.path.isfile(os.path.join(out, f)), (model, f)
    ck = torch.load(os.path.join(out, "sae_final.pt"), map_location="cpu", weights_only=False)
    site = json.load(open(os.path.join(out, "site.json")))
    assert ck["source"]["checkpoint_sha256"] == site["checkpoint_sha256"]
    assert site["model"] == model and site["block_number"] == SITES[model][0]
    sp = json.load(open(os.path.join(out, "splice.json")))
    assert all(v["passed"] for v in sp["checks"].values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="models, e.g. vanilla gtn")
    ap.add_argument("--skip_notebooks", action="store_true")
    ap.add_argument("--skip_modules", action="store_true")
    args = ap.parse_args()
    work = os.path.abspath(args.work_dir)
    input_root = os.path.join(work, "input")
    sys.path.insert(0, RELU)
    import make_online_forda_notebooks as mk
    mk.main()                                         # also refreshes relu_sae/mi_io.py from E:/models/mi_capture
    if not os.path.isdir(os.path.join(input_root, "notebooks")):
        data_dir = make_inputs(input_root)
        make_runs(input_root, data_dir, work)
    code_dataset(input_root)                          # always the current files
    test_pick_seed(work)
    models = args.only or ["vanilla", "tst-sup", "tst-ft", "gtn"]
    if not args.skip_modules:
        for model in models:
            layer, tower = SITES[model]
            tmp = os.path.join(work, "module_" + model)
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            out = run_py(MODULE_TEST.format(relu=RELU, model=model, layer=layer, tower=tower, run=run_spec(model),
                                            input_root=input_root, tmp=tmp, T=T_FAKE, n_test=N_TEST), tmp)
            assert "MODULE TEST OK" in out
            print("\n".join(l for l in out.splitlines() if l.startswith(("  [", "median", "online capture", "==",
                                                                          "uncentred", "MODULE", "   "))))
    if not args.skip_notebooks:
        for model in models:
            nb = os.path.join(RELU, "notebooks_online",
                              "train_sae_online_{}_centred.ipynb".format(mk.run_name(model)))
            working = os.path.join(work, "nb_" + model, "working")
            shutil.rmtree(os.path.dirname(working), ignore_errors=True)
            text = execute_notebook(nb, model, input_root, working, quick_tests=(model == "vanilla"))
            assert "FAIL" not in text, text[-3000:]
            check_notebook_outputs(working, model)
            print("NOTEBOOK OK", model)
    print("ALL ONLINE DRY-RUN TESTS PASSED")


if __name__ == "__main__":
    main()
