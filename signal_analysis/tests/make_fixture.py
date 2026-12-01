"""
Test fixtures in the real capture / SAE formats, for local runs of the analysis (no Kaggle needed).

    python tests/make_fixture.py --out <folder> [--uci "E:/datasets/UCI HAR Dataset/UCI HAR Dataset"]

Writes <folder>/input/ (like /kaggle/input):
    capture/vanilla_UCIHAR.h5 (+ _capture_report.json)      real UCI HAR windows (whole recording chains of every
                                                            subject) or synthetic signals if --uci is not given;
                                                            SYNTHETIC activations with planted latents
    sae_vanilla_UCIHAR_layer2/sae_out/sae_final.pt, log.jsonl   an exact ReLU SAE (sae.py format) for those latents
    capture/gtn_PEMS-SF.h5, capture/tst-ft_PEMS-SF.h5, capture/gtn_UCIHAR.h5 (small, for smoke tests) + their SAEs

Planted latents of the vanilla UCI HAR fixture (truth for the tests):
    0  rising acc_norm over ~17 steps (acc_norm[t+8] - acc_norm[t-8] > 0)          token, medium window, slope/step
    1  3-8 Hz power of body_acc_x around t (band-passed envelope over ~65 steps)    token, long window band 3-8 Hz
    2  spikes of gyro_norm (gyro_norm - local median, short)                        token, short window spike
    3  whole-series spread of acc_norm (constant within a sample)                   sample-level
    4  positions 100-110, any signal                                                position latent
    5  gravity x level above 0.6 g (short window)                                   level, class-like
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.dirname(PKG))          # relu_sae/ (sae.py)
import sae  # noqa: E402

SIG = ['body_acc_x', 'body_acc_y', 'body_acc_z', 'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
       'total_acc_x', 'total_acc_y', 'total_acc_z']
ALL_PASS = {'1_hooks_do_not_change_logits': {'passed': True, 'max_abs_diff': 0.0},
            '2_trained_model': {'passed': True, 'mismatches': 0},
            '3a_readout_fp32': {'passed': True}, '3b_readout_fp16': {'passed': True, 'note': 'reported'},
            '4_fp16_cast': {'passed': True}, '5_input_formula': {'passed': True, 'max_abs_diff': 0.0},
            '6_counts_labels_split': {'passed': True}}
GTN_PASS = dict(ALL_PASS)
GTN_PASS.pop('2_trained_model')
GTN_PASS['2a_order_and_preprocessing'] = {'passed': True}
GTN_PASS['2b_trained_model'] = {'passed': True}


def load_uci(root, n_chains_per_subject=6, seed=0):
    """Whole recording chains (consecutive windows), a few per subject and split."""
    sys.path.insert(0, PKG)
    import sae_props as sp
    rng = np.random.default_rng(seed)
    out = {}
    for split in ('train', 'test'):
        x = np.stack([np.loadtxt(os.path.join(root, split, 'Inertial Signals', '{}_{}.txt'.format(s, split)),
                                 dtype=np.float32) for s in SIG], -1)
        y = np.loadtxt(os.path.join(root, split, 'y_{}.txt'.format(split)), dtype=np.int64)
        subj = np.loadtxt(os.path.join(root, split, 'subject_{}.txt'.format(split)), dtype=np.int64)
        chain, place = sp.build_chains(x)
        keep = []
        for s in np.unique(subj):
            cs = np.unique(chain[subj == s])
            for c in rng.permutation(cs)[:n_chains_per_subject]:
                keep += list(np.flatnonzero(chain == c))
        keep = np.sort(keep)
        out[split] = (x[keep], y[keep], subj[keep])
    return out


def synthetic_uci(n_train=900, n_test=360, seed=0):
    """Fallback when the real data is not available: chains of overlapping synthetic windows."""
    rng = np.random.default_rng(seed)
    out = {}
    for split, n, subs in (('train', n_train, np.arange(1, 22)), ('test', n_test, np.arange(22, 31))):
        xs, ys, ss = [], [], []
        while sum(len(a) for a in xs) < n:
            s = rng.choice(subs)
            act = rng.integers(1, 7)
            L = 64 * (rng.integers(4, 12) + 1)
            t = np.arange(L) / 50.0
            f = rng.uniform(1.5, 2.5) if act <= 3 else 0.2
            amp = 0.3 if act <= 3 else 0.02
            body = np.stack([amp * np.sin(2 * np.pi * f * t + p) + 0.02 * rng.standard_normal(L)
                             for p in rng.uniform(0, 6, 3)], -1)
            gyro = np.stack([amp * np.cos(2 * np.pi * f * t + p) + 0.02 * rng.standard_normal(L)
                             for p in rng.uniform(0, 6, 3)], -1)
            g = np.array([0.0, 0.0, 1.0]) if act == 6 else np.array([0.95, 0.1, 0.1])
            tot = body + g
            sig = np.concatenate([body, gyro, tot], -1).astype(np.float32)
            for k in range(0, L - 128 + 1, 64):
                xs.append(sig[k:k + 128][None])
                ys.append(act)
                ss.append(s)
        out[split] = (np.concatenate(xs)[:n], np.array(ys)[:n], np.array(ss)[:n])
    return out


def planted_uci(x, rng, consts=None):
    """Planted latent magnitudes [n, T, 6] from the raw signal (independent of sae_props' formulas).
    consts: thresholds / scales from the fixture build (pass them to use this as a fixed model of x_raw)."""
    fixed = consts is not None
    consts = dict(consts or {})

    def c(name, value):
        if not fixed:
            consts[name] = float(value)
        return consts[name]
    from scipy.ndimage import median_filter, uniform_filter1d
    from scipy.signal import butter, sosfiltfilt
    n, T, _ = x.shape
    acc = np.sqrt((x[:, :, 0:3] ** 2).sum(-1))
    gyro = np.sqrt((x[:, :, 3:6] ** 2).sum(-1))
    F = np.zeros((n, T, 6), np.float32)
    d = np.zeros_like(acc)
    d[:, 8:-8] = acc[:, 16:] - acc[:, :-16]
    q = c('q0', np.quantile(d, 0.93) if not fixed else 0)
    F[:, :, 0] = np.maximum(d - q, 0) / c('s0', np.std(d) + 1e-9 if not fixed else 0) * 3                 # rising acc_norm, top 7%
    sos = butter(4, [3, 8], btype='band', fs=50, output='sos')
    bp = sosfiltfilt(sos, x[:, :, 0].astype(np.float64), axis=1)
    env = uniform_filter1d(bp ** 2, 65, axis=1, mode='nearest')
    F[:, :, 1] = np.maximum(env - c('q1', np.quantile(env, 0.9) if not fixed else 0), 0) / c('s1', env.std() + 1e-12 if not fixed else 0)   # 3-8 Hz power, top 10%
    sp_ = gyro - median_filter(gyro, size=(1, 9), mode='nearest')
    F[:, :, 2] = np.maximum(sp_ - c('q2', np.quantile(sp_, 0.97) if not fixed else 0), 0) / c('s2', np.std(sp_) + 1e-9 if not fixed else 0) * 3
    spread = acc.std(1, keepdims=True)
    lvl = np.maximum(spread - c('q3', np.quantile(spread, 0.85) if not fixed else 0), 0) / c('s3', spread.std() + 1e-9 if not fixed else 0)
    F[:, :, 3] = lvl * (1 + (0.05 * rng.standard_normal((n, T)) if rng is not None else 0))                    # sample-level, top 15% samples
    F[:, 100:111, 4] = 2.0
    grav = x[:, :, 6] - x[:, :, 0]
    gl = uniform_filter1d(grav, 9, axis=1, mode='nearest')
    F[:, :, 5] = np.maximum(0.2 - gl, 0) * 5                                       # gravity x low (lying)
    return F, consts


def write_capture(path, model, dataset, x, y, subj, split, acts, d_model, T_tok, cls, extra_attrs=None,
                  class_names=None, checks=None, norm=True):
    import h5py
    N, T, C = x.shape
    K = int(y.max()) + 1
    with h5py.File(path, 'w') as f:
        g = f.create_group('data')
        g['x_raw'] = x.astype(np.float32)
        g['label_raw'] = (y + 1).astype(np.int64)
        g['y_true'] = y.astype(np.int64)
        g['y_true'].attrs['class_names'] = np.array(class_names or [str(k + 1) for k in range(K)],
                                                    dtype=h5py.string_dtype())
        g['y_true'].attrs['class_to_raw'] = np.arange(1, K + 1)
        g['split'] = split.astype(np.uint8)
        g['mi_split'] = split.astype(np.uint8)
        g['sample_id'] = np.arange(N)
        if subj is not None:
            g['subject_id'] = subj.astype(np.int64)
        if norm:
            n = f.create_group('norm')
            n['mean'] = x[split == 0].reshape(-1, C).mean(0)
            n['std'] = x[split == 0].reshape(-1, C).std(0) + 1e-6
            n.attrs['formula'] = '(x - mean) / std, numpy float32'
        o = f.create_group('outputs')
        rng = np.random.default_rng(1)
        logits = rng.standard_normal((N, K)).astype(np.float32)
        logits[np.arange(N), y] += 3
        o['logits'] = logits
        o['y_pred'] = logits.argmax(1)
        for i, (key, a) in enumerate(acts.items()):
            ds = f.create_dataset('acts/' + key, data=a.astype(np.float16), chunks=(min(64, N), a.shape[1],
                                                                                   a.shape[2]))
            ds.attrs['block_number'] = a_block(key, model, dataset)
            ds.attrs['hook_name'] = 'fixture.' + key
            ds.attrs['position'] = key.split('/')[-1]
            ds.attrs['layer_index'] = a_block(key, model, dataset) - 1
        a = f.attrs
        a['model'], a['dataset'] = model, dataset
        a['N'], a['T'], a['C'], a['K'] = N, T, C, K
        a['T_tok'] = T_tok
        a['d_model'] = d_model
        a['n_layers'] = 3
        a['channel_names'] = np.array(SIG if dataset == 'UCIHAR' else ['sensor_{}'.format(i + 1) for i in range(C)],
                                      dtype=h5py.string_dtype())
        a['class_names'] = np.array(class_names or [str(k + 1) for k in range(K)], dtype=h5py.string_dtype())
        a['checks'] = json.dumps(checks or ALL_PASS)
        a['norm_formula'] = '(x - mean) / std' if norm else 'none: raw values, NaN -> 0 (GTN repo protocol)'
        a['model_config'] = json.dumps((extra_attrs or {}).pop('model_config', {}))
        if cls:
            a['cls_position'] = 0
        for k, v in (extra_attrs or {}).items():
            a[k] = v
    rep = dict(file=path, model=model, dataset=dataset, checks=checks or ALL_PASS)
    with open(path.replace('.h5', '_capture_report.json'), 'w') as f:
        json.dump(rep, f)


def a_block(key, model, dataset):
    pos = key.split('/')[-1]
    if model == 'gtn':
        return {'start': 1, 'middle': 4, 'end': 8}[pos]
    if model == 'tst-ft' and dataset == 'PEMS-SF':
        return {'start': 0, 'end': 1}[pos]
    return {'start': 1, 'middle': 2, 'end': 3}[pos]


def exact_sae(dirs, thr, extra, d, act_scale, rng):
    """ReLU SAE whose first latents read the planted directions: pre_k = s * (x . dir_k) - s * thr_k."""
    import torch
    k = len(dirs)
    D = k + extra
    m = sae.SparseAutoencoder(d, D)
    with torch.no_grad():
        W = np.zeros((d, D), np.float32)
        W[:, :k] = dirs.T
        R = rng.standard_normal((d, extra)).astype(np.float32)
        W[:, k:] = R / np.linalg.norm(R, axis=0, keepdims=True)
        b = np.zeros(D, np.float32)
        b[:k] = -act_scale * thr
        b[k:] = -act_scale * 2.5
        m.W_enc.copy_(torch.from_numpy(W))
        m.b_enc.copy_(torch.from_numpy(b))
        m.W_dec.copy_(torch.from_numpy(W.T.copy()))
        m.b_dec.zero_()
    return m


def write_sae(out_dir, m, act_scale, model, dataset, acts_key, val_frac, val_ve_fn):
    os.makedirs(out_dir, exist_ok=True)
    cfg = sae.Config(data_path='/kaggle/input/capture/{}_{}.h5'.format(model, dataset), acts_key=acts_key,
                     val_frac=val_frac, out_dir=out_dir)
    from pathlib import Path
    sae.save_final(Path(out_dir) / 'sae_final.pt', m, act_scale, cfg)
    ve = val_ve_fn(m, act_scale, cfg)
    with open(os.path.join(out_dir, 'log.jsonl'), 'w') as f:
        f.write(json.dumps({'step': 100, 'loss': 1.0}) + '\n')
        f.write(json.dumps({'step': 50000, 'val_var_explained': ve, 'val_l0': 3.0}) + '\n')


def val_ve(h5, key, cls):
    import h5py
    import torch

    def fn(m, scale, cfg):
        with h5py.File(h5, 'r') as f:
            mi = f['data/mi_split'][:]
            a = f['acts/' + key][:]
        if cls:
            a = a[:, 1:]
        idx = np.flatnonzero(mi == 0)
        rng = np.random.default_rng(cfg.seed)
        perm = rng.permutation(idx)
        n_val = min(len(perm) - 1, max(1, int(round(cfg.val_frac * len(perm)))))
        v = np.sort(perm[:n_val])
        x = torch.from_numpy(a[v].reshape(-1, a.shape[-1]).astype(np.float32)) * scale
        with torch.no_grad():
            _, xh = m(x)
        sse = float((x - xh).double().pow(2).sum())
        tot = float(x.double().pow(2).sum()) - float(x.double().sum(0).pow(2).sum()) / len(x)
        return 1 - sse / tot
    return fn


def build_vanilla_uci(root, uci_dir, seed=0):
    rng = np.random.default_rng(seed)
    data = load_uci(uci_dir) if uci_dir and os.path.isdir(uci_dir) else synthetic_uci()
    x = np.concatenate([data['train'][0], data['test'][0]])
    y = np.concatenate([data['train'][1], data['test'][1]]) - 1
    subj = np.concatenate([data['train'][2], data['test'][2]])
    split = np.r_[np.zeros(len(data['train'][0])), np.ones(len(data['test'][0]))].astype(np.uint8)
    N, T, C = x.shape
    d = 32
    Fp, consts = planted_uci(x, rng)
    k = Fp.shape[-1]
    noise_lat = 6
    Fn = np.maximum(rng.standard_normal((N, T, noise_lat)) - 2.0, 0) * 2
    Fall = np.concatenate([Fp, Fn], -1)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    dirs = Q[:, :k + noise_lat].T.astype(np.float32)
    base = rng.standard_normal(d).astype(np.float32) * 0.3
    acts_tok = Fall @ dirs + base + 0.03 * rng.standard_normal((N, T, d))
    cls_tok = np.broadcast_to(rng.standard_normal(d).astype(np.float32) * 2, (N, 1, d))
    acts = np.concatenate([cls_tok, acts_tok], 1).astype(np.float32)
    cap = os.path.join(root, 'input', 'capture')
    os.makedirs(cap, exist_ok=True)
    h5 = os.path.join(cap, 'vanilla_UCIHAR.h5')
    names = ['WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', 'SITTING', 'STANDING', 'LAYING']
    write_capture(h5, 'vanilla', 'UCIHAR', x, y, subj, split,
                  {'start': acts * 0.5, 'middle': acts, 'end': acts * 1.5}, d, T + 1, True,
                  extra_attrs={'model_config': {'pooling': 'cls', 'norm_first': True}}, class_names=names)
    xt = acts_tok[split == 0].reshape(-1, d)
    scale = float(np.sqrt(d) / np.linalg.norm(xt[:100000], axis=1).mean())
    thr = np.r_[np.full(k, 0.05), np.full(noise_lat, 0.05)].astype(np.float32)
    thr = thr + (base @ dirs.T)
    m = exact_sae(dirs, thr, 20, d, scale, rng)
    write_sae(os.path.join(root, 'input', 'sae_vanilla_UCIHAR_layer2', 'sae_out'), m, scale, 'vanilla', 'UCIHAR',
              'middle', 0.05, val_ve(h5, 'middle', True))
    np.savez(os.path.join(root, 'vanilla_generator.npz'), dirs=dirs, base=base, n_planted=k,
             consts=json.dumps(consts))
    return h5


def vanilla_model_fn(root):
    """The fixture's 'model' as a fixed function of x_raw (planted part only, no noise): for Step 12 tests."""
    g = np.load(os.path.join(root, 'vanilla_generator.npz'))
    dirs, base, k = g['dirs'], g['base'], int(g['n_planted'])
    consts = json.loads(str(g['consts']))

    def fn(x):
        F, _ = planted_uci(np.asarray(x, np.float64), None, consts)
        return (F @ dirs[:k] + base).astype(np.float32)
    return fn


def build_small(root, seed=1):
    """Small PEMS-SF (GTN step + channel, TST-ft layer 0) and GTN UCI HAR channel-tower fixtures (smoke tests)."""
    rng = np.random.default_rng(seed)
    cap = os.path.join(root, 'input', 'capture')
    os.makedirs(cap, exist_ok=True)
    # PEMS-SF: 7 day classes, 144 steps, C sensors
    C, T = 963, 144
    n_tr, n_te = 70, 42
    N = n_tr + n_te
    y = np.r_[np.arange(n_tr) % 7, np.arange(n_te) % 7]
    t = np.arange(T)
    prof = rng.uniform(0.02, 0.1, C)[None, None, :] * (1 + np.exp(-0.5 * ((t[None, :, None] - 50) / 6) ** 2)
                                                      * (y[:, None, None] < 5) * rng.uniform(0.5, 3, C))
    x = np.clip(prof + 0.01 * rng.standard_normal((N, T, C)), 0, 1).astype(np.float32)
    split = np.r_[np.zeros(n_tr), np.ones(n_te)].astype(np.uint8)
    occ = x.mean(-1)
    lev = (occ - occ.mean()) / occ.std()
    d = 16
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    F = np.stack([np.maximum(lev, 0), np.maximum(-lev, 0), np.zeros_like(lev)], -1)
    F[:, 40:60, 2] = 1.0
    step = F @ Q[:, :3].T + 0.05 * rng.standard_normal((N, T, d))
    sens = x.transpose(0, 2, 1)                                       # [N, C, T]
    clev = (sens.mean(-1) - sens.mean()) / sens.mean(-1).std()
    Fc = np.stack([np.maximum(clev, 0), np.maximum(-clev, 0)], -1)
    chan = Fc @ Q[:, 3:5].T + 0.05 * rng.standard_normal((N, C, d))
    acts = {'step/start': step, 'step/middle': step, 'step/end': step,
            'channel/start': chan, 'channel/middle': chan, 'channel/end': chan}
    h5 = os.path.join(cap, 'gtn_PEMS-SF.h5')
    write_capture(h5, 'gtn', 'PEMS-SF', x, y, None, split, acts, d, T, False, checks=GTN_PASS, norm=False,
                  extra_attrs={'model_config': {'NORMALIZE': False, 'mask': True, 'pe': True, 'VAL_FRACTION': 0.0,
                                                'd_model': d, 'N': 8}, 'T_tok_channel': C})
    for key, A, dirs, thr in (('step/middle', step, Q[:, :3].T, [0.3, 0.3, 0.3]),
                              ('channel/middle', chan, Q[:, 3:5].T, [0.3, 0.3])):
        xt = A[split == 0].reshape(-1, d)
        scale = float(np.sqrt(d) / np.linalg.norm(xt, axis=1).mean())
        m = exact_sae(dirs.astype(np.float32), np.asarray(thr, np.float32), 12, d, scale, rng)
        tw = key.split('/')[0]
        write_sae(os.path.join(root, 'input', 'sae_gtn_PEMS-SF_layer4_' + tw, 'sae_out'), m, scale, 'gtn', 'PEMS-SF',
                  key, 0.15, val_ve(h5, key, False))
    # TST-ft PEMS-SF layer 0: affine in the standardized input
    mean, std = x[split == 0].reshape(-1, C).mean(0), x[split == 0].reshape(-1, C).std(0) + 1e-6
    xs = (x - mean) / (std + np.finfo(float).eps)
    Wp = rng.standard_normal((d, C)).astype(np.float32) * 0.05
    Wp[0, :5] = 1.0
    pe = 0.5 * np.sin(np.arange(T)[:, None] / 10 + np.arange(d)[None, :])
    a0 = xs @ Wp.T + pe[None]
    h5t = os.path.join(cap, 'tst-ft_PEMS-SF.h5')
    write_capture(h5t, 'tst-ft', 'PEMS-SF', x, y, None, split, {'start': a0, 'end': a0 * 0.7}, d, T, False,
                  extra_attrs={'model_config': {'exact_arch': True}})
    with __import__('h5py').File(h5t, 'a') as f:
        f['norm/std'][...] = std
        f['norm'].attrs['formula'] = '(x - mean) / (std + eps), float64'
    xt = a0[split == 0].reshape(-1, d)
    scale = float(np.sqrt(d) / np.linalg.norm(xt, axis=1).mean())
    dirs = np.eye(d, dtype=np.float32)[:4]
    m = exact_sae(dirs, np.zeros(4, np.float32), 12, d, scale, rng)
    write_sae(os.path.join(root, 'input', 'sae_tst-ft_PEMS-SF_layer0', 'sae_out'), m, scale, 'tst-ft', 'PEMS-SF',
              'start', 0.15, val_ve(h5t, 'start', False))
    return h5, h5t


def build_gtn_uci_channel(root, uci_h5, seed=2):
    """GTN UCI HAR fixture (both towers) re-using the vanilla fixture's raw windows."""
    import h5py
    rng = np.random.default_rng(seed)
    with h5py.File(uci_h5, 'r') as f:
        x = f['data/x_raw'][:]
        y = f['data/y_true'][:]
        subj = f['data/subject_id'][:]
        split = f['data/split'][:]
    N, T, C = x.shape
    d = 16
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    lev = x.mean(1)                                                    # [N, C]
    sd = x.std(1)
    Fc = np.stack([np.maximum(lev - 0.5, 0) * 3, sd / sd.mean()], -1)  # level high (total_acc_x), spread
    chan = Fc @ Q[:, :2].T + 0.03 * rng.standard_normal((N, C, d))
    acc = np.sqrt((x[:, :, :3] ** 2).sum(-1))
    step = np.maximum(acc - acc.mean(), 0)[..., None] * Q[:, 2][None, None] + 0.03 * rng.standard_normal((N, T, d))
    acts = {'step/start': step, 'step/middle': step, 'step/end': step,
            'channel/start': chan, 'channel/middle': chan, 'channel/end': chan}
    h5 = os.path.join(root, 'input', 'capture', 'gtn_UCIHAR.h5')
    write_capture(h5, 'gtn', 'UCIHAR', x, y, subj, split, acts, d, T, False, checks=GTN_PASS, norm=False,
                  extra_attrs={'model_config': {'NORMALIZE': False, 'mask': True, 'pe': True, 'VAL_FRACTION': 0.0},
                               'T_tok_channel': C},
                  class_names=['WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', 'SITTING', 'STANDING', 'LAYING'])
    for key, A, dirs, thr in (('channel/middle', chan, Q[:, :2].T, [0.2, 0.2]),
                              ('step/middle', step, Q[:, 2:3].T, [0.05])):
        xt = A[split == 0].reshape(-1, d)
        scale = float(np.sqrt(d) / np.linalg.norm(xt, axis=1).mean())
        m = exact_sae(dirs.astype(np.float32), np.asarray(thr, np.float32), 10, d, scale, rng)
        write_sae(os.path.join(root, 'input', 'sae_gtn_UCIHAR_layer4_' + key.split('/')[0], 'sae_out'), m, scale,
                  'gtn', 'UCIHAR', key, 0.05, val_ve(h5, key, False))
    return h5


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--uci', default=r'E:/datasets/UCI HAR Dataset/UCI HAR Dataset')
    ap.add_argument('--small', action='store_true', help='also write the PEMS-SF / GTN fixtures')
    a = ap.parse_args()
    h5 = build_vanilla_uci(a.out, a.uci)
    print('wrote', h5)
    if a.small:
        print('wrote', build_small(a.out))
        print('wrote', build_gtn_uci_channel(a.out, h5))
