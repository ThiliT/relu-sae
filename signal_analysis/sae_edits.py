"""
sae_edits: plan Step 12 (edit, sham and transplant tests) and the optional Step 5 ablation.

Change only the labeled property in real samples (x_raw, physical units), re-run the trained classifier, and check
that the latent follows the change more than it follows a same-size unrelated change (sham).

    runner = ModelRunner.from_kaggle(an.site)            # needs the model checkpoint + code inputs (see notebook)
    runner.verify(an)                                    # re-run == stored activations
    tab, summ = edit_tests(an, runner, latents)          # removal / injection x 3 strengths / sham / transplant
    abl = ablation_effect(an, runner, latents)           # does the classifier use the latent? (logit change)

A pass means the latent RESPONDS to the property; whether the model USES it is the ablation's question.

UCI HAR channel consistency: total_acc = body_acc + gravity, so a body_acc edit is also added to total_acc on that
axis; a gravity edit changes total_acc only; gyro is independent. Norm channels (acc_norm, gyro_norm) are edited by
rescaling the 3-axis vector (direction kept). PEMS-SF edits stay in the occupancy range 0-1.
"""
from __future__ import annotations

import glob
import importlib
import os
import sys

import numpy as np
import torch

import sae_props as sp
import sae_scoring as sc
from sae_props import log

VANILLA_SEED = {'UCIHAR': 1, 'ECG5000': 2, 'PEMS-SF': 0}
TST_TAG = {('tst-sup', 'UCIHAR'): 'L4_H8_D64_F512', ('tst-sup', 'PEMS-SF'): 'L3_H8_D256_F256',
           ('tst-ft', 'UCIHAR'): 'L4_H8_D64_F512', ('tst-ft', 'PEMS-SF'): 'L1_H8_D64_F512'}


def default_run(model, dataset):
    """The RUN dict of the capture notebooks (make_capture_notebooks.run_spec)."""
    if model == 'vanilla':
        return dict(run_name='{}-vanilla-transformer'.format(dataset), variant='mi', seed=VANILLA_SEED[dataset],
                    checkpoint='last_epoch')
    if model == 'gtn':
        return dict()
    return dict(tag=TST_TAG[(model, dataset)])


def import_mi_io(input_root):
    try:
        return importlib.import_module('mi_io')
    except ImportError:
        hits = sorted(glob.glob(os.path.join(input_root, '**', 'mi_io.py'), recursive=True))
        if not hits:
            raise FileNotFoundError('mi_io.py not found under {}: attach the capture notebook output'.format(
                input_root))
        sys.path.insert(0, os.path.dirname(hits[0]))
        return importlib.import_module('mi_io')


# ======================================================================================================================
# re-running the model
# ======================================================================================================================
class ModelRunner:
    """x_raw [n, T, C] -> the site's activations [n, n_pos, d] (CLS dropped) and logits."""

    def __init__(self, site, device=None, fn=None, net=None, mi_io=None, spec=None, batch=64):
        self.site, self.fn, self.net, self.mi_io, self.spec = site, fn, net, mi_io, spec
        self.device = torch.device(device) if device else sp.default_device()
        self.batch = batch

    @classmethod
    def from_function(cls, site, fn):
        """Tests: fn(x_raw) -> activations [n, n_pos, d]. No logits, no ablation."""
        return cls(site, fn=fn)

    @classmethod
    def from_kaggle(cls, site, input_root=None, run=None, device=None, run_root=None, code_dir=None):
        """Load the trained model with mi_io (the capture notebooks' module) from the attached Kaggle inputs."""
        input_root = input_root or site.input_root
        mi_io = import_mi_io(input_root)
        dev = torch.device(device) if device else sp.default_device()
        run = run or default_run(site.model, site.dataset)
        if site.model == 'vanilla' and str(site.attrs.get('seed', '')).strip().isdigit():
            seed = int(site.attrs['seed'])                    # the seed the capture used (stored in the .h5)
            if seed != run.get('seed'):
                log('using seed {} recorded in the capture file (table says {})'.format(seed, run.get('seed')))
            run = dict(run, seed=seed)
        search = run_root or input_root
        try:
            paths = mi_io.locate_run(site.model, site.dataset, run, search)
            extracted = None
        except FileNotFoundError:
            extracted = mi_io.extract_zipped_runs(site.model, run, search)
            if extracted is None:
                raise
            paths = mi_io.locate_run(site.model, site.dataset, run, extracted)
        near = paths.get('run_root') or paths['run_dir']
        roots = ([extracted] if extracted else []) + [input_root]
        code = None
        for i, root in enumerate(roots):
            try:
                code = mi_io.locate_code(site.model, root, near=near, code_dir=code_dir)
                break
            except FileNotFoundError:
                if i == len(roots) - 1:
                    raise
        want = site.attrs.get('checkpoint_sha256')
        if want:                                              # the exact checkpoint whose activations were captured
            got = mi_io.sha256_file(paths['checkpoint'])
            if got != want:
                raise ValueError('checkpoint {} is not the one captured in {} (sha256 {}... != {}...): attach the '
                                 'run that the capture notebook used'.format(paths['checkpoint'], site.h5_path,
                                                                             got[:12], want[:12]))
            log('checkpoint sha256 matches the capture file')
        mi_io.use_code(code)
        net, info = mi_io.load_model(site.model, paths, dev)
        specs = [s for s in mi_io.hook_specs(site.model, net) if s['key'] == site.acts_key]
        if len(specs) != 1:
            raise ValueError('hook {} not found in the model'.format(site.acts_key))
        log('model loaded: {} (epoch {}, {:,} parameters), hook {} <- {}'.format(
            paths['checkpoint'], info.get('epoch'), info['parameters'], site.acts_key, specs[0]['hook_name']))
        r = cls(site, device=dev, net=net, mi_io=mi_io, spec=specs[0])
        r.paths, r.info = paths, info
        return r

    @classmethod
    def from_net(cls, site, net, mi_io, device=None):
        specs = [s for s in mi_io.hook_specs(site.model, net) if s['key'] == site.acts_key]
        return cls(site, device=device, net=net, mi_io=mi_io, spec=specs[0])

    def _aux(self, n):
        T = self.site.T
        if self.site.fam == 'vanilla':
            return torch.full((n,), T, dtype=torch.long, device=self.device)
        if self.site.fam == 'tst':
            return torch.ones(n, T, dtype=torch.bool, device=self.device)
        return None

    @torch.no_grad()
    def acts(self, x_raw):
        x_raw = np.asarray(x_raw, dtype=np.float32)
        if self.fn is not None:
            return np.asarray(self.fn(x_raw), dtype=np.float32)
        out = []
        for s in range(0, len(x_raw), self.batch):
            xb = torch.from_numpy(self.site.model_input(x_raw[s:s + self.batch])).to(self.device)
            store = {}
            with self.mi_io.capture(self.site.model, [self.spec], store):
                self.mi_io.forward(self.site.model, self.net, xb, self._aux(len(xb)))
            a = store[self.spec['key']].float()
            if self.site.cls_position is not None and self.site.kind != 'channel':
                keep = [i for i in range(a.shape[1]) if i != int(self.site.cls_position)]
                a = a[:, keep]
            out.append(a.cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def logits(self, x_raw, replace_fn=None):
        if self.net is None:
            raise RuntimeError('logits need the real model (ModelRunner.from_kaggle)')
        x_raw = np.asarray(x_raw, dtype=np.float32)
        out = []
        for s in range(0, len(x_raw), self.batch):
            xb = torch.from_numpy(self.site.model_input(x_raw[s:s + self.batch])).to(self.device)
            if replace_fn is None:
                lo = self.mi_io.forward(self.site.model, self.net, xb, self._aux(len(xb)))[0]
            else:
                with self.mi_io.replace_hook(self.site.model, self.spec['module'], replace_fn,
                                             pre=self.spec['kind'] == 'pre'):
                    lo = self.mi_io.forward(self.site.model, self.net, xb, self._aux(len(xb)))[0]
            out.append(lo.float().cpu().numpy())
        return np.concatenate(out)

    def verify(self, an, n=16):
        """Re-run on unedited samples == stored float16 activations (relative RMS error)."""
        idx = an.lab.samples[:n]
        a = self.acts(an.site.x_raw[idx])
        b = an.site.load_acts(idx).astype(np.float32)
        rel = float(np.sqrt(((a - b) ** 2).mean() / max((b ** 2).mean(), 1e-30)))
        log('re-run vs stored activations: relative RMS error {:.2e} (float16 storage ~1e-3)'.format(rel))
        return rel


# ======================================================================================================================
# edits on one derived channel
# ======================================================================================================================
def tukey(W, alpha=0.5):
    from scipy.signal.windows import tukey as tk
    return tk(W, alpha)


def _band_noise(W, fs, lo, hi, rng):
    f = np.fft.rfftfreq(W, 1 / fs)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * ((f >= lo) & (f < hi))
    y = np.fft.irfft(spec, n=W)
    return y / (np.abs(y).max() + 1e-12)


def _bandpass(seg, fs, lo, hi):
    W = len(seg)
    t = np.arange(W) - (W - 1) / 2
    b = (seg * t).sum() / (t ** 2).sum()
    z = seg - seg.mean() - b * t
    F = np.fft.rfft(z)
    f = np.fft.rfftfreq(W, 1 / fs)
    F[~((f >= lo) & (f < hi))] = 0
    return np.fft.irfft(F, n=W)


def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def _scale_to(x, rms):
    r = _rms(x)
    return x * (rms / r) if r > 0 else x


def edit_deltas(seg, family, sign, strengths, fs, band=None, rng=None, neighbour_band=None):
    """Edits of one window (before the taper). Returns dict:
        remove, remove_sham, inject[k], inject_sham[k]  (each an array of len(seg))
    sign = +1 when the label is 'high' / 'rising' (removal lowers the property), -1 otherwise.
    Injected amplitude (peak of the shape) = strength x window spread; shams are RMS-matched (same channel,
    neighbouring band where it applies)."""
    rng = rng or np.random.default_rng(0)
    W = len(seg)
    t = np.arange(W) - (W - 1) / 2
    sd = float(seg.std()) or float(np.abs(seg).mean() + 1e-6)
    one_cycle = np.sin(2 * np.pi * (t - t[0]) / W)
    out = {}
    if family == 'level':
        rem = np.full(W, -sign * sd)
        shape = np.full(W, sign * 1.0)
        sham = one_cycle
    elif family == 'slope':
        b = (seg * t).sum() / (t ** 2).sum()
        rem = -b * t
        shape = sign * t / np.abs(t).max()
        sham = one_cycle
    elif family == 'curvature':
        p2 = t ** 2 - (t ** 2).mean()
        c = (seg * p2).sum() / (p2 ** 2).sum()
        rem = -c * p2
        shape = sign * p2 / np.abs(p2).max()
        sham = t / np.abs(t).max()
    elif family == 'step':
        st = np.tanh(t / max(W / 16, 1))
        h = (seg[t > 0].mean() - seg[t < 0].mean()) / 2
        rem = -h * st
        shape = sign * st
        sham = np.exp(-0.5 * (t / (W / 8)) ** 2)
    elif family == 'spike':
        med = np.median(seg)
        k = int(np.argmax(np.abs(seg - med)))
        lo, hi = max(k - 2, 0), min(k + 2, W - 1)
        fixed = seg.copy()
        fixed[lo:hi + 1] = np.interp(np.arange(lo, hi + 1), [lo - 1 if lo > 0 else lo, hi + 1 if hi < W - 1 else hi],
                                     [seg[lo - 1] if lo > 0 else med, seg[hi + 1] if hi < W - 1 else med])
        rem = (fixed - seg) * (sign > 0) + (np.median(seg) - seg) * 0 * (sign < 0)
        shape = sign * np.exp(-0.5 * (t / 1.0) ** 2)
        sham = sign * np.exp(-0.5 * (t / 4.0) ** 2)                      # same height, wider bump
    elif family == 'roughness':
        from scipy.ndimage import uniform_filter1d
        smooth = uniform_filter1d(seg, 5, mode='nearest')
        rem = (smooth - seg) if sign > 0 else np.zeros(W)
        if fs >= 1:
            shape = _band_noise(W, fs, 8, 20, rng)
            sham = _band_noise(W, fs, 1.5, 3, rng)
        else:
            shape = np.diff(np.r_[0, rng.standard_normal(W)])
            shape /= np.abs(shape).max()
            sham = np.cumsum(rng.standard_normal(W))
            sham -= sham.mean()
        shape = sign * shape
    elif family == 'spread':
        dev = seg - seg.mean()
        rem = -0.5 * dev * sign
        shape = sign * dev / (np.abs(dev).max() + 1e-12)
        sham = one_cycle
    elif family == 'band' and band is not None:
        lo, hi = band
        bp = _bandpass(seg, fs, lo, hi)
        rem = -bp if sign > 0 else np.zeros(W)
        fc = (lo + hi) / 2
        shape = sign * np.sin(2 * np.pi * fc * (t - t[0]) / fs)
        nb = neighbour_band or ((lo / 2, lo) if lo > 1 else (hi, hi * 2))
        sham = np.sin(2 * np.pi * (nb[0] + nb[1]) / 2 * (t - t[0]) / fs)
    else:
        return None
    out['remove'] = rem
    out['remove_sham'] = _scale_to(sham, _rms(rem))
    for k in strengths:
        inj = shape * k * sd
        out['inject_{}'.format(k)] = inj
        out['inject_sham_{}'.format(k)] = _scale_to(sham, _rms(inj))
    return out


# ======================================================================================================================
# applying a derived-channel delta to x_raw
# ======================================================================================================================
UCI_AXES = {'x': 0, 'y': 1, 'z': 2}


def apply_delta(site, x, channel, delta, clusters=None, pos=None):
    """x [T, C] raw (copied); delta [T] on the derived channel (zero outside the window). Returns edited x.
    channel tower: channel = raw channel index (pos)."""
    x = x.astype(np.float64).copy()
    ds = site.dataset
    if site.kind == 'channel':
        c = int(pos)
        x[:, c] += delta
        if ds == 'UCIHAR' and c < 3:                    # body_acc channel: total_acc on that axis too
            x[:, 6 + c] += delta
        return _clip(site, x)
    if ds == 'UCIHAR':
        if channel in ('acc_norm', 'gyro_norm'):
            sl = slice(0, 3) if channel == 'acc_norm' else slice(3, 6)
            v = x[:, sl]
            n = np.linalg.norm(v, axis=1)
            target = np.maximum(n + delta, 0)
            scale = np.where(n > 1e-9, target / np.maximum(n, 1e-9), 1.0)
            new = v * scale[:, None]
            small = n <= 1e-9
            new[small, 0] += target[small]
            dv = new - v
            x[:, sl] = new
            if channel == 'acc_norm':
                x[:, 6:9] += dv
        elif channel.startswith('body_acc_'):
            a = UCI_AXES[channel[-1]]
            x[:, a] += delta
            x[:, 6 + a] += delta
        elif channel.startswith('body_gyro_'):
            x[:, 3 + UCI_AXES[channel[-1]]] += delta
        elif channel.startswith('grav_') or channel.startswith('total_acc_'):
            x[:, 6 + UCI_AXES[channel[-1]]] += delta
        else:
            return None
        return x
    # PEMS-SF
    if channel == 'occ_mean':
        x += delta[:, None]
    elif channel == 'occ_spread':
        m = x.mean(1, keepdims=True)
        s = x.std(1, keepdims=True)
        x = m + (x - m) * np.where(s > 1e-9, (s + delta[:, None]) / np.maximum(s, 1e-9), 1.0)
    elif channel.startswith('cluster_'):
        x[:, clusters == int(channel.split('_')[1])] += delta[:, None]
    elif channel.startswith('sensor_'):
        x[:, int(channel.split('_')[1]) - 1] += delta
    else:
        return None
    return _clip(site, x)


def _clip(site, x):
    if site.dataset == 'PEMS-SF':
        return np.clip(x, 0.0, 1.0)
    return x


def channel_group(site, channel):
    """Raw channel indices that a transplant of this label channel replaces (UCI HAR keeps total = body + gravity)."""
    if site.dataset == 'UCIHAR':
        if channel in ('acc_norm',) or channel.startswith('body_acc_') or channel == 'body_acc':
            return 'body'
        if channel == 'gyro_norm' or channel.startswith('body_gyro_'):
            return 'gyro'
        if channel.startswith('grav') or channel == 'gravity':
            return 'grav'
    return 'all'


def transplant(site, x_rec, x_don, a, b, a2, group, mean_match, clusters=None, channel=None, pos=None):
    """Taper the donor's window [a2, a2 + (b - a)] into the recipient's window [a, b]."""
    W = b - a + 1
    w = tukey(W)[:, None]
    xr = x_rec.astype(np.float64).copy()
    xd = x_don.astype(np.float64)
    if site.kind == 'channel':
        c = int(pos)
        seg = xd[:, c] - (xd[:, c].mean() - xr[:, c].mean()) * mean_match
        xr[:, c] = xr[:, c] * (1 - w[:, 0]) + seg * w[:, 0] if W == site.T else xr[:, c]
        if site.dataset == 'UCIHAR' and c < 3:
            xr[:, 6 + c] = xr[:, c] + (x_rec[:, 6 + c] - x_rec[:, c])
        return _clip(site, xr)
    seg_r = xr[a:b + 1]
    seg_d = xd[a2:a2 + W]
    if site.dataset == 'UCIHAR':
        grav_r = seg_r[:, 6:9] - seg_r[:, 0:3]
        grav_d = seg_d[:, 6:9] - seg_d[:, 0:3]
        if group == 'body':
            nb = seg_d[:, 0:3] - (seg_d[:, 0:3].mean(0) - seg_r[:, 0:3].mean(0)) * mean_match
            body = seg_r[:, 0:3] * (1 - w) + nb * w
            seg_r[:, 0:3] = body
            seg_r[:, 6:9] = body + grav_r
        elif group == 'gyro':
            ng = seg_d[:, 3:6] - (seg_d[:, 3:6].mean(0) - seg_r[:, 3:6].mean(0)) * mean_match
            seg_r[:, 3:6] = seg_r[:, 3:6] * (1 - w) + ng * w
        else:
            ngr = grav_d - (grav_d.mean(0) - grav_r.mean(0)) * mean_match
            seg_r[:, 6:9] = seg_r[:, 0:3] + grav_r * (1 - w) + ngr * w
    else:
        cols = slice(None) if not (channel or '').startswith('cluster_') else (clusters == int(channel.split('_')[1]))
        nd = seg_d[:, cols] - (seg_d[:, cols].mean(0) - seg_r[:, cols].mean(0)) * mean_match
        seg_r[:, cols] = seg_r[:, cols] * (1 - w) + nd * w
    xr[a:b + 1] = seg_r
    return _clip(site, xr)


# ======================================================================================================================
# Step 12 driver
# ======================================================================================================================
def _window_bounds(an, m, p):
    s, site = an.settings, an.site
    w = m['window']
    if site.kind == 'channel' or w in ('series', 'whole'):
        return 0, site.T - 1
    if w == 'point':
        h = s.windows[site.dataset]['short']
        return max(p - h, 0), min(p + h, site.T - 1)
    if w.startswith('past'):
        L = int(w[4:])
        return p - L, p
    h = sp.window_half(s, site.dataset, w)
    if h is None:
        h = s.windows[site.dataset]['medium']
    if m['prop'] in ('time_shift', 'lag_vs_mean'):            # these compare windows shifted by up to shift_max_lag
        h += int(getattr(s, 'shift_max_lag', 6))
    if m['prop'] == 'lag_vs_acc':                              # UCI HAR: shifted by up to uci_lag_max
        h += int(getattr(s, 'uci_lag_max', 8))
    return p - h, p + h


def _label_sign(an, j, best):
    d = an.results[j]['details'][best]
    a = d.get('auroc', np.nan)
    if np.isfinite(a):
        return 1 if a >= 0.5 else -1
    return 1


def _derived(an, x, ch):
    if an.site.kind == 'channel':
        return None
    return sp.derived_channels(an.site.dataset, x[None], [ch], getattr(an, 'clusters', None))[ch][0]


def _tokens_for(an, ex_list, need, rng):
    """Up to `need` tokens from >= edit_min_units units (round robin over units)."""
    by_unit = {}
    for r, p in ex_list:
        by_unit.setdefault(an.lab.unit[r], []).append((r, p))
    out = []
    while len(out) < need and any(by_unit.values()):
        for u in list(by_unit):
            if by_unit[u]:
                out.append(by_unit[u].pop(0))
            if len(out) >= need:
                break
    return out


def edit_tests(an, runner, latents=None, n_tokens=None, n_boot=None, neighbours=4):
    """Step 12 for latents labeled clear or partial (or the given list). Returns (per-token table, summary)."""
    import pandas as pd
    s = an.settings
    rng = np.random.default_rng(s.seed + 12)
    n_tokens = n_tokens or s.edit_max_tokens
    n_boot = n_boot or s.n_boot
    lab = an.labels
    if latents is None:
        sel = lab[lab.confidence.astype(str).str.startswith(('clear', 'partial')) & (lab.path == 'token')]
        latents = list(sel.latent)
    rows = []
    for j in latents:
        best = lab.set_index('latent').loc[j, 'best']
        if not isinstance(best, str) or best not in an.prep_lab.meta.index:
            continue
        m = an.prep_lab.meta.loc[best]
        fam = m['family']
        band = tuple(m['band']) if isinstance(m.get('band'), (list, tuple)) else None
        if fam == 'band' and band is None and str(m['prop']).startswith('band_'):
            band = _parse_band(m['prop'])
        sign = _label_sign(an, j, best)
        ex = __import__('sae_pages').pick_examples(an, j, prop=best, rng=rng)
        top_all = _all_on_tokens(an, j, best)
        rem_tok = _tokens_for(an, top_all, n_tokens, rng)
        inj_tok = ex['off_matched'] + _more_matched_off(an, j, best, ex['mode'], n_tokens, rng)
        inj_tok = inj_tok[:n_tokens]
        fs = s.fs[an.site.dataset] if an.site.dataset == 'UCIHAR' else 1.0
        if fam == 'none' or fam is None:
            log('latent {}: no edit defined for {} (family {}); transplant only'.format(j, best, fam))
        batch, meta_rows = [], []
        for kind, toks in (('removal', rem_tok), ('injection', inj_tok)):
            for r, p in toks:
                x = an.lab.x_raw[r]
                a, b = _window_bounds(an, m, p)
                if a < 0 or b >= an.site.T:
                    continue
                if fam not in ('none', None):
                    y = _derived(an, x, m['channel']) if an.site.kind != 'channel' else x[:, p].astype(np.float64)
                    seg = y[a:b + 1]
                    D = edit_deltas(seg, fam, sign, s.edit_strengths, fs, band=band, rng=rng)
                    if D is not None:
                        tw = tukey(b - a + 1)
                        keys = ['remove', 'remove_sham'] if kind == 'removal' else \
                            [k for k in D if k.startswith('inject')]
                        for k in keys:
                            delta = np.zeros(an.site.T)
                            delta[a:b + 1] = D[k] * tw
                            xe = apply_delta(an.site, x, m['channel'], delta, getattr(an, 'clusters', None), pos=p)
                            if xe is None:
                                continue
                            batch.append(xe)
                            meta_rows.append(dict(latent=j, kind=kind, edit=k, row=r, pos=p, unit=an.lab.unit[r],
                                                  rms=_rms(D[k])))
                # transplant (injection tokens only): natural high / low windows from another sample
                if kind == 'injection':
                    for lvl in ('high', 'low'):
                        don = _donor(an, j, best, r, p, lvl, sign, rng)
                        if don is None:
                            continue
                        rd, pd_ = don
                        a2 = pd_ - (p - a)
                        if a2 < 0 or a2 + (b - a) >= an.site.T:
                            continue
                        xe = transplant(an.site, x, an.lab.x_raw[rd], a, b, a2, channel_group(an.site, m['channel']),
                                        mean_match=0.0 if fam == 'level' else 1.0,
                                        clusters=getattr(an, 'clusters', None), channel=m['channel'], pos=p)
                        batch.append(xe)
                        meta_rows.append(dict(latent=j, kind='transplant', edit='transplant_' + lvl, row=r, pos=p,
                                              unit=an.lab.unit[r], rms=np.nan, donor=rd))
        if not batch:
            continue
        rows_orig = sorted({mr['row'] for mr in meta_rows})
        pre_o = _pre_of(an, runner, an.lab.x_raw[rows_orig], j)
        orig_of = dict(zip(rows_orig, pre_o))
        pre_e = _pre_of(an, runner, np.stack(batch), j)
        for mr, pe in zip(meta_rows, pre_e):
            po = orig_of[mr['row']]
            p = mr['pos']
            mr['pre_orig'] = float(po[p])
            mr['delta_target'] = float(pe[p] - po[p])
            nb = [q for q in range(p - neighbours, p + neighbours + 1) if q != p and 0 <= q < len(po)]
            mr['delta_neighbours'] = float(np.mean(pe[nb] - po[nb])) if nb else np.nan
            if an.site.kind == 'channel':
                others = [q for q in range(len(po)) if q != p]
                mr['delta_other_channels'] = float(np.mean(np.abs(pe[others] - po[others])))
            rows.append(mr)
        log('  latent {}: {} edited inputs'.format(j, len(batch)))
    tab = pd.DataFrame(rows)
    summ = summarize_edits(an, tab, n_boot, rng) if len(tab) else pd.DataFrame()
    if len(tab):
        tab.to_csv(an.path('step12_edits.csv'), index=False)
        summ.to_csv(an.path('step12_summary.csv'), index=False)
        for j, g in summ.groupby('latent'):
            v = g.verdict.iloc[0]
            an.labels.loc[an.labels.latent == j, 'edit_result'] = v
        an.labels.to_csv(an.path('label_table.csv'), index=False)
    return tab, summ


def _parse_band(prop):
    import re
    m = re.match(r'band_([\d.]+)-([\d.]+)Hz', prop)
    return (float(m.group(1)), float(m.group(2))) if m else None


def _all_on_tokens(an, j, best):
    ld = an.latent_data(j)
    ok = np.isfinite(an.ps_lab.values[best])
    rr, pp = np.nonzero(ld.on & ok)
    o = np.argsort(-ld.value[rr, pp])
    seen_chain, out = set(), []
    for k in o:
        c = an.lab.chain[rr[k]]
        if c in seen_chain:
            continue
        seen_chain.add(c)
        out.append((int(rr[k]), int(pp[k])))
    return out


def _more_matched_off(an, j, best, mode, n, rng):
    ld = an.latent_data(j)
    m = an.prep_lab.meta.loc[best]
    ok = np.isfinite(an.ps_lab.values[best])
    el = ld.eligible_off(int(m['half']), mode, ok)
    rows = np.flatnonzero(ld.on.any(1)) if mode == 'within' else np.arange(an.lab.n)
    cand = [(int(r), int(p)) for r in rng.permutation(rows)[:4 * n] for p in np.flatnonzero(el[r])[:1]]
    return cand


def _donor(an, j, best, r, p, lvl, sign, rng):
    """A natural window with a high (or low) value of the label property, from another sample of the same class
    (UCI HAR: same subject when possible), at any valid position."""
    v = an.ps_lab.values[best]
    sd = an.lab
    same = np.flatnonzero((sd.y == sd.y[r]) & (np.arange(sd.n) != r))
    if an.site.dataset == 'UCIHAR':
        subj = same[sd.unit[same] == sd.unit[r]]
        subj = subj[sd.chain[subj] != sd.chain[r]]
        if len(subj) >= 3:
            same = subj
    if not len(same):
        return None
    vals = v[same]
    if not np.isfinite(vals).any():
        return None
    q = np.nanquantile(vals, 0.9 if (lvl == 'high') == (sign > 0) else 0.1)
    cand = np.argwhere((vals >= q) if (lvl == 'high') == (sign > 0) else (vals <= q))
    if not len(cand):
        return None
    k = cand[rng.integers(len(cand))]
    return int(same[k[0]]), int(k[1])


def _pre_of(an, runner, x, j):
    a = runner.acts(x)                                       # [n, n_pos, d]
    pre = an.sw.pre(a, [int(j)]).cpu().numpy().reshape(a.shape[0], a.shape[1])     # centring per sample inside
    return pre


def summarize_edits(an, tab, n_boot, rng):
    """Mean change real vs sham per condition, bootstrapped by unit; dose-response; verdict per latent."""
    import pandas as pd
    out = []
    for j, g in tab.groupby('latent'):
        res = dict(latent=j)

        def boot(dr, ds):
            units = np.unique(np.r_[dr.unit.values, ds.unit.values])
            vals = []
            for _ in range(n_boot):
                w = dict(zip(units, rng.multinomial(len(units), np.full(len(units), 1 / len(units)))))
                wr = np.array([w[u] for u in dr.unit])
                ws = np.array([w[u] for u in ds.unit])
                if wr.sum() == 0 or ws.sum() == 0:
                    continue
                vals.append(np.average(dr.delta_target, weights=wr) - np.average(ds.delta_target, weights=ws))
            return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)

        r_ = g[g.edit == 'remove']
        rs = g[g.edit == 'remove_sham']
        if len(r_) and len(rs):
            lo, hi = boot(r_, rs)
            res.update(removal_real=r_.delta_target.mean(), removal_sham=rs.delta_target.mean(), removal_lo=lo,
                       removal_hi=hi, removal_units=r_.unit.nunique(), removal_ok=bool(hi < 0))
        doses = []
        for k in an.settings.edit_strengths:
            ir, ish = g[g.edit == 'inject_{}'.format(k)], g[g.edit == 'inject_sham_{}'.format(k)]
            if len(ir) and len(ish):
                lo, hi = boot(ir, ish)
                res['inject_{}_real'.format(k)] = ir.delta_target.mean()
                res['inject_{}_sham'.format(k)] = ish.delta_target.mean()
                res['inject_{}_lo'.format(k)], res['inject_{}_hi'.format(k)] = lo, hi
                doses.append((k, ir.delta_target.mean(), lo))
        if doses:
            ks = [d[0] for d in doses]
            ms = [d[1] for d in doses]
            res['dose_monotone'] = bool(np.all(np.diff(ms) > 0)) if len(ms) > 1 else None
            res['injection_ok'] = bool(doses[-1][2] > 0 and (res['dose_monotone'] is not False))
        th, tl = g[g.edit == 'transplant_high'], g[g.edit == 'transplant_low']
        if len(th) and len(tl):
            res.update(transplant_high=th.delta_target.mean(), transplant_low=tl.delta_target.mean(),
                       transplant_ok=bool(th.delta_target.mean() > tl.delta_target.mean()))
        rem_ok, inj_ok = res.get('removal_ok'), res.get('injection_ok')
        if rem_ok and inj_ok:
            v = 'responds (removal lowers, injection raises beyond sham)'
        elif rem_ok or inj_ok:
            v = 'one direction only ({})'.format('removal' if rem_ok else 'injection')
        elif rem_ok is None and inj_ok is None:
            v = 'transplant only: {}'.format('high > low' if res.get('transplant_ok') else 'no difference')
        else:
            v = 'not specific (sham moves it as much)'
        res['verdict'] = v
        out.append(res)
    return pd.DataFrame(out)


# ======================================================================================================================
# Step 5 (optional): ablation
# ======================================================================================================================
def ablation_effect(an, runner, latents, n_samples=512):
    """Switch a latent off inside the model (activation - value x decoder row / act_scale at every time token) and
    record the change in logits on labeling samples. Enrichment is not importance: this is the importance test.
    The latent's value is computed from the centred activations when the SAE centres its input; only its decoder
    contribution is removed, the part centring set aside stays as it is. ``latents`` may hold lists of latent ids:
    each list is switched off together (a family of near-duplicates)."""
    import pandas as pd
    if runner.net is None:
        raise RuntimeError('ablation needs the real model (ModelRunner.from_kaggle)')
    rng = np.random.default_rng(an.settings.seed + 5)
    idx = np.sort(rng.choice(an.lab.samples, min(n_samples, an.lab.n), replace=False))
    x = an.site.x_raw[idx]
    y = an.site.y_true[idx]
    base = runner.logits(x)
    sw = an.sw
    cls = an.site.cls_position is not None and an.site.kind != 'channel'
    rows = []
    for j in latents:
        ids = [int(i) for i in j] if isinstance(j, (list, tuple, np.ndarray)) else [int(j)]
        jt = torch.tensor(ids, device=sw.device)

        def fn(a, jt=jt):
            body = a[:, 1:] if cls else a
            sh = body.shape
            xin = sw.center(body.float()) if body.dim() == 3 else body.float()   # what the SAE reads
            f = torch.relu((xin.reshape(-1, sh[-1]) * sw.scale) @ sw.W_enc[:, jt] + sw.b_enc[jt])   # [m, k]
            flat = body.reshape(-1, sh[-1]) - (f @ sw.W_dec[jt] / sw.scale).to(body.dtype)
            body = flat.reshape(sh)
            return torch.cat([a[:, :1], body], 1) if cls else body
        lo = runner.logits(x, replace_fn=fn)
        d = lo - base
        rows.append(dict(latent=j if len(ids) == 1 else tuple(ids), n_latents=len(ids),
                         mean_abs_dlogit=float(np.abs(d).mean()),
                         dlogit_true=float(d[np.arange(len(y)), y].mean()),
                         flips=int((lo.argmax(1) != base.argmax(1)).sum()),
                         acc_before=float((base.argmax(1) == y).mean()), acc_after=float((lo.argmax(1) == y).mean())))
    tab = pd.DataFrame(rows)
    if (tab.n_latents > 1).any():                                       # family ablation: its own file
        tab.to_csv(an.path('ablation_families.csv'), index=False)
        return tab
    tab.to_csv(an.path('ablation.csv'), index=False)
    if hasattr(an, 'labels'):
        for _, r in tab.iterrows():
            an.labels.loc[an.labels.latent == r.latent, 'ablation_effect'] = \
                'mean |dlogit| {:.3f}, true-class dlogit {:+.3f}, {} flips'.format(
                    r.mean_abs_dlogit, r.dlogit_true, r.flips)
    return tab
