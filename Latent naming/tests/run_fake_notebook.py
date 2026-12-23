"""Run a generated latent-naming notebook top to bottom on a FAKE site, locally (CPU, no Kaggle data).

The notebook is built with make_probe_notebooks.build(); its code cells are executed in order in one namespace.
Two cells are swapped for fakes: IMPORTS (Kaggle code search) and LOAD (capture file, SAE checkpoint, model code).
The fakes define the same names the later cells use (settings, an, site, r1, runner, predict, OUT, DEV, ...):

* fake data: UCI HAR-like (T=128, 9 channels with the real channel names, 6 classes) or PEMS-SF-like (T=144, a few
  dozen sensors with a daily pattern, occupancy 0-1, 7 classes); split into MI-train / MI-test;
* fake model: a fixed random 1-D convolution (window of 9 steps; causal = past only) + tanh + random mixing, d=32;
* fake SAE: double-centring (sample token mean and MI-train token-index mean) and a random ReLU SAE with 64 latents.

Every other cell is the real generated code, so a cell that fails here would also fail on Kaggle (apart from data).
Figures are saved as PNG files; tables shown with display() are printed in short form.

    python run_fake_notebook.py                       # the three standard fake sites
    python run_fake_notebook.py --site UCIHAR,tst-sup,4,none --out C:/somewhere
"""
import argparse
import io
import json
import os
import sys
import time
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
NAMING = os.path.dirname(HERE)
ROOT = os.path.dirname(NAMING)
sys.path.insert(0, NAMING)
sys.path.insert(0, os.path.join(ROOT, 'signal_analysis'))
sys.path.insert(0, ROOT)

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')     # sklearn: skip the physical-core count (wmic) on Windows
os.environ.setdefault('OMP_NUM_THREADS', '4')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import make_probe_notebooks as gen

DEFAULT_SITES = [('UCIHAR', 'tst-sup', 4, None), ('UCIHAR', 'gtn', 4, 'step'), ('PEMS-SF', 'vanilla', 2, None)]
# small sizes so a full run takes about a minute on a CPU
SMALL = dict(N_PER_CLASS=8, N_CHECK_PER_CLASS=4)
UCI_SIGNALS = ['body_acc_x', 'body_acc_y', 'body_acc_z', 'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
               'total_acc_x', 'total_acc_y', 'total_acc_z']


# ----------------------------------------------------------------------------------------------------------------------
# fake site, model and SAE
# ----------------------------------------------------------------------------------------------------------------------
def fake_data(dataset, rng, n_per_class=30, n_sensors=24):
    if dataset == 'UCIHAR':
        T, C, K, fs = 128, 9, 6, 50.0
        names = ['WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', 'SITTING', 'STANDING', 'LAYING']
        t = np.arange(T) / fs
        xs, ys = [], []
        for k in range(K):
            moving = k < 3
            for _ in range(n_per_class):
                f = (1.8 + 0.3 * k + 0.2 * rng.standard_normal()) if moving else 0.3
                a = (0.25 if moving else 0.02) * (1 + 0.2 * rng.standard_normal())
                ph = rng.uniform(0, 2 * np.pi, 6)
                body = np.stack([a * np.sin(2 * np.pi * f * t + ph[i]) for i in range(6)], 1)
                body += 0.03 * rng.standard_normal((T, 6))
                grav = np.array([1.0, 0.0, 0.0]) if k != 5 else np.array([0.0, 0.0, 1.0])
                total = body[:, :3] + grav + 0.01 * rng.standard_normal((T, 3))
                xs.append(np.concatenate([body, total], 1)); ys.append(k)
        channel_names = UCI_SIGNALS
    else:
        T, C, K, fs = 144, n_sensors, 7, 1 / 600.0
        names = ['MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT', 'SUN']
        h = np.arange(T) / 6.0
        base = rng.uniform(0.02, 0.08, C)
        peak = rng.uniform(0.05, 0.2, C)
        xs, ys = [], []
        for k in range(K):
            work = k < 5
            for _ in range(n_per_class):
                rush = (np.exp(-((h - 8) / 1.2) ** 2) + np.exp(-((h - 17.5) / 1.5) ** 2)) if work else \
                    0.5 * np.exp(-((h - 14) / 3) ** 2)
                day = base + np.outer(rush, peak) * (1 + 0.1 * rng.standard_normal())
                day += 0.005 * rng.standard_normal((T, C))
                xs.append(np.clip(day, 0, 1)); ys.append(k)
        channel_names = ['sensor{}'.format(i) for i in range(C)]
    x = np.stack(xs).astype(np.float32)
    y = np.array(ys)
    n = len(y)
    mi = (rng.random(n) < 0.3).astype(int)                       # ~70% MI-train, 30% MI-test
    for k in range(K):                                           # every class in both splits
        idx = np.flatnonzero(y == k)
        mi[idx[:2]] = 1; mi[idx[2:4]] = 0
    subj = rng.integers(1, 31, n)
    return dict(T=T, C=C, K=K, fs=fs, class_names=names, channel_names=channel_names, x_raw=x, y_true=y,
                mi_split=mi, subject_id=subj)


class FakeModel:
    """Fixed random conv (kernel 9; causal = past only) + tanh + mixing: activations [n, T, d]."""

    def __init__(self, C, K, causal, d=32, seed=1, sd=None):
        g = torch.Generator().manual_seed(seed)
        self.causal, self.d = causal, d
        self.sd = torch.as_tensor(sd if sd is not None else np.ones(C), dtype=torch.float32)
        self.conv = torch.randn(d, C, 9, generator=g) / np.sqrt(C * 9)
        self.mix = torch.randn(d, d, generator=g) / np.sqrt(d)
        self.pos = 0.3 * torch.randn(1, 1, d, generator=g)
        self.cls = torch.randn(d, K, generator=g) / np.sqrt(d)
        self.batch = 64

    @torch.no_grad()
    def acts(self, x):
        x = torch.as_tensor(np.asarray(x), dtype=torch.float32) / self.sd
        z = x.transpose(1, 2)                                     # [n, C, T]
        z = torch.nn.functional.pad(z, (8, 0) if self.causal else (4, 4), mode='replicate')
        h = torch.tanh(3 * torch.nn.functional.conv1d(z, self.conv)).transpose(1, 2)   # [n, T, d]
        return (h @ self.mix + self.pos).numpy().astype(np.float32)

    @torch.no_grad()
    def logits(self, x):                                          # numpy, like sae_edits.ModelRunner.logits
        return (torch.as_tensor(self.acts(x)).mean(1) @ self.cls).numpy()


class FakeSAE:
    """Double-centring + random ReLU SAE, with the attributes the notebook reads (an.sw.*)."""

    def __init__(self, acts_train, L=64, seed=2):
        g = torch.Generator().manual_seed(seed)
        a = torch.as_tensor(acts_train)
        a = a - a.mean(1, keepdim=True)
        self.tok_mean = a.mean(0, keepdim=True)                    # [1, T, d] MI-train token-index mean
        c = (a - self.tok_mean).reshape(-1, a.shape[-1])
        self.scale = float(np.sqrt(c.shape[1]) / c.norm(dim=1).mean())
        d = c.shape[1]
        # decoder: top principal directions (+/-) and random directions, so the SAE reconstructs a fair share
        u, s, vt = torch.linalg.svd(c * self.scale - (c * self.scale).mean(0), full_matrices=False)
        dirs = torch.cat([vt[:d // 2], -vt[:d // 2], torch.randn(L - d, d, generator=g)], 0)[:L]
        W_dec = dirs / dirs.norm(dim=1, keepdim=True)
        self.model = types.SimpleNamespace(W_enc=W_dec.T.clone(), b_enc=torch.full((L,), -0.2),
                                           W_dec=W_dec, b_dec=torch.zeros(d))
        self.d_sae = L
        self.centering = 'fake'
        self.center_mode = 'both'

    def center(self, a):
        a = torch.as_tensor(a, dtype=torch.float32)
        return a - a.mean(1, keepdim=True) - self.tok_mean.to(a.device)


def fake_site(dataset, model, layer, tower, rng):
    D = fake_data(dataset, rng)
    causal = model == 'gtn' and tower == 'step'
    site = types.SimpleNamespace(dataset=dataset, model=model, layer=layer, tower=tower, kind='time',
                                 use_past=causal, **{k: D[k] for k in ('T', 'C', 'class_names', 'channel_names',
                                                                       'x_raw', 'y_true', 'mi_split', 'subject_id')})
    sd = D['x_raw'][D['mi_split'] == 0].reshape(-1, D['C']).std(0)
    net = FakeModel(D['C'], D['K'], causal, sd=np.maximum(sd, 1e-3))
    site.load_acts = lambda idx: net.acts(site.x_raw[idx])
    return site, net, D['fs']


# ----------------------------------------------------------------------------------------------------------------------
# fake IMPORTS and LOAD cells
# ----------------------------------------------------------------------------------------------------------------------
FAKE_IMPORTS = '''import glob, shutil, sys, time, math, zlib
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
import sae_props as sp
from IPython.display import display
DEV = torch.device('cpu')
'''


def make_namespace(dataset, model, layer, tower, out_dir, figs):
    rng = np.random.default_rng(0)
    site, net, fs = fake_site(dataset, model, layer, tower, rng)
    acts_train = net.acts(site.x_raw[site.mi_split == 0])
    sw = FakeSAE(acts_train)
    import sae_props as sp
    settings = sp.Settings()
    an = types.SimpleNamespace(site=site, sw=sw, out=os.path.join(out_dir, gen.site_name(dataset, model, layer, tower)))
    runner = types.SimpleNamespace(acts=net.acts, logits=net.logits, batch=64, net=None)

    def predict(x):
        return runner.logits(x).argmax(1)

    shown = []

    def display(obj=None, *a, **k):
        shown.append(obj)
        txt = obj.to_string(max_rows=8, max_cols=10) if hasattr(obj, 'to_string') else repr(obj)
        print('[display]', type(obj).__name__, getattr(obj, 'shape', ''), '\n' + txt[:1500])

    def show(*a, **k):
        for num in plt.get_fignums():
            fig = plt.figure(num)
            path = os.path.join(figs, 'fig{:02d}.png'.format(len(os.listdir(figs)) + 1))
            fig.savefig(path, dpi=80)
        plt.close('all')

    plt.show = show
    ns = dict(settings=settings, an=an, site=site, r1={'chosen': {'logged_val_var_explained': 0.9,
                                                                    'val_var_explained': 0.9, 'path': 'fake'},
                                                         'checks_ok': True},
              runner=runner, predict=predict, OUT=an.out, display=display, __name__='__main__')
    os.makedirs(an.out, exist_ok=True)
    return ns, shown


def run_site(dataset, model, layer, tower, out_root, overrides=None, quiet=True, stop_after=None,
             small=True):
    """stop_after: stop after the first cell starting with this text;
    small: smaller sizes (N_PER_CLASS 8) for speed."""
    name = gen.site_name(dataset, model, layer, tower)
    figs = os.path.join(out_root, name, 'figures')
    os.makedirs(figs, exist_ok=True)
    for f in os.listdir(figs):
        os.remove(os.path.join(figs, f))
    nb = gen.build(dataset, model, layer, tower)
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    ns, shown = make_namespace(dataset, model, layer, tower, out_root, figs)
    log = io.StringIO()
    results = []
    for i, src in enumerate(code):
        if src.strip() == gen.IMPORTS.strip():
            src, tag = FAKE_IMPORTS, 'IMPORTS (fake)'
        elif src.strip() == gen.LOAD.strip():
            src, tag = '', 'LOAD (fake)'
        else:
            tag = src.strip().splitlines()[0][:60]
        t0 = time.time()
        old = sys.stdout
        sys.stdout = log if quiet else old
        try:
            exec(compile(src, '<cell {}>'.format(i), 'exec'), ns)
            if i == 0:                                       # RUN cell: smaller sizes for a fast local run
                if small:
                    ns.update(SMALL)
                ns.update(overrides or {})
                ns['OUTPUT_DIR'] = out_root
            ok, err = True, ''
        except Exception:
            ok, err = False, traceback.format_exc()
        finally:
            sys.stdout = old
        results.append(dict(cell=i, tag=tag, ok=ok, seconds=round(time.time() - t0, 1), error=err))
        if not ok or (stop_after and src.lstrip().startswith(stop_after)):
            break
    with open(os.path.join(out_root, name, 'cell_output.txt'), 'w', encoding='utf-8') as f:
        f.write(log.getvalue())
    return results, ns, shown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--site', action='append', help='dataset,model,layer,tower (tower: step | none)')
    ap.add_argument('--out', default=os.path.join(HERE, '_out'))
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    sites = DEFAULT_SITES
    if args.site:
        sites = []
        for s in args.site:
            d, m, l, t = s.split(',')
            sites.append((d, m, int(l), None if t.lower() == 'none' else t))
    all_ok = True
    for site in sites:
        res, ns, _ = run_site(*site, out_root=args.out, quiet=not args.verbose, )
        ok = all(r['ok'] for r in res) and len(res) == len([c for c in gen.build(*site)['cells']
                                                            if c['cell_type'] == 'code'])
        all_ok &= ok
        print('{:<32} {}  ({} cells, {:.0f} s, {} figures)'.format(
            gen.site_name(*site), 'PASS' if ok else 'FAIL', len(res), sum(r['seconds'] for r in res),
            len(os.listdir(os.path.join(args.out, gen.site_name(*site), 'figures')))))
        for r in res:
            if not r['ok']:
                print('  cell {} [{}] failed:\n{}'.format(r['cell'], r['tag'], r['error']))
    print('ALL PASS' if all_ok else 'SOME FAILED')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
