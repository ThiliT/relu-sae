"""
sae_props: the data side of the signal-property analysis of ReLU-SAE latents (plan Steps 1-6).

    Settings              every threshold and rule of Step 3, saved as JSON and frozen after the pilot
    Site                  one model x dataset x layer x tower: reads the capture HDF5 file, confirms its checks
    find_sae_candidates   ReLU SAEs (sae_final.pt / sae_best.pt) trained on this site's array
    evaluate_sae          validation variance explained recomputed and compared with the training log
    SplitData             one split (labeling = MI-train, checking = MI-test): units, classes, recording chains
    encode_split          Step 4: ReLU outputs (sparse) + pre-activation statistics of every latent
    latent_summary        Step 5: firing rate, strength, units, class enrichment, position entropy, ICC, category
    PropSet               Step 6: token-level signal properties on x_raw (windows, channels, valid positions)

A token is one time step (the CLS token of vanilla is dropped), or one whole channel for the GTN channel tower.
All per-token arrays are 2-D [samples of the split, token positions]; position = time step or channel index.

ReLU SAE (sae.py): pre-activation = (x_c * act_scale) @ W_enc + b_enc, value = ReLU(pre-activation), where x_c is
the activation after the SAE's centring map (sae.Centering: the sample's mean over its tokens and / or the MI-train
mean of each token index removed; x_c = x for SAEs trained without centring). Centring needs whole samples
[n, n_pos, d], so every encoding below works on whole samples.
A latent is ON at a token when its value is above `on_frac_of_p99` x the 99th percentile of its non-zero values
on the labeling split (the plan's "on" rule, with ReLU instead of TopK).
"""
from __future__ import annotations

import glob
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

UCIHAR_SIGNALS = ['body_acc_x', 'body_acc_y', 'body_acc_z', 'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
                  'total_acc_x', 'total_acc_y', 'total_acc_z']
UCIHAR_ACTIVITIES = {1: 'WALKING', 2: 'UPSTAIRS', 3: 'DOWNSTAIRS', 4: 'SITTING', 5: 'STANDING', 6: 'LAYING'}
TWO_PI = 2 * np.pi


def log(*args):
    print(*args, flush=True)


def _attr(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray) and v.dtype.kind in 'OSU':
        return [x.decode() if isinstance(x, bytes) else str(x) for x in v.tolist()]
    if isinstance(v, np.generic):
        return v.item()
    return v


# ======================================================================================================================
# Step 3: settings (fixed before any result is seen; frozen after the pilot)
# ======================================================================================================================
SETTINGS_VERSION = '1.2'     # 1.1: signal-feature properties (amplitude, periodicity, seasonality, phase shift,
                             # PEMS-SF token-level frequency) + PEMS-SF whole-day frequency fix
                             # 1.2: UCI HAR seasonality (gait cycle folded per window: cycle_dev, cycle_strength)
                             # and phase shift (lag_vs_acc: gyro_norm vs acc_norm)


@dataclass
class Settings:
    version: str = SETTINGS_VERSION
    frozen: bool = False                 # set True by the pilot notebook after the one adjustment
    pilot_changes: List[str] = field(default_factory=list)   # what the pilot changed, and why
    seed: int = 0

    # on / off, categories (Step 3.7, Step 5)
    on_frac_of_p99: float = 0.05         # on = value > this x 99th percentile of the latent's non-zero values
    dense_rate: float = 0.20             # dense = on in more than this share of tokens
    icc_sample_level: float = 0.6        # sample-level = ICC of the pre-activation above this
    pos_entropy_flag: float = 0.70       # position-preferring = position entropy below this share of the maximum
    min_units_label: Dict[str, int] = field(default_factory=lambda: {'UCIHAR': 10, 'PEMS-SF': 30})
    min_units_check: Dict[str, int] = field(default_factory=lambda: {'UCIHAR': 5, 'PEMS-SF': 20})
    min_eligible_off: int = 5            # state latent: fewer eligible same-sample off-tokens than this ...
    state_sample_share: float = 0.5      # ... in more than this share of its on-samples -> cross-sample matching

    # scoring and nulls (Step 3.3-3.6, Step 7)
    centring: str = 'rank'               # 'rank': within-sample percentile ranks (+ position mean removed for
                                         # cross matching); 'mean': the plan's literal mean / double centring.
                                         # Mean centring leaves between-sample differences in spread, which
                                         # survive every null and inflate the bars (found on the test fixture).
    n_bins: int = 10                     # equal-count bins for MI
    n_null_runs: int = 200               # runs per pool
    n_boot: int = 1000                   # unit bootstrap resamples
    bar_quantile: float = 0.95
    fr_pool_bins: int = 5                # null pools: firing-rate bins x lag-1 autocorrelation bins
    ac_pool_bins: int = 2
    min_pool_size: int = 3
    top_k_detail: int = 5                # properties per latent that get intervals, Spearman, strength per bin
    random_off_mult: int = 10            # random off-tokens = this x on-tokens (secondary score)
    max_random_off: int = 200_000

    # confidence rules (Step 3.8)
    auroc_clear: float = 0.80            # matched AUROC >= this or <= 1 - this (or best-bin AUROC >= this)
    auroc_partial: float = 0.65
    spearman_clear: float = 0.30         # sample-level labels
    spearman_partial: float = 0.20
    mv_min_drop: float = 0.01            # multivariate check: held-out matched AUROC drop for a clear contribution
    unit_drop_tol: float = 0.25          # leave-one-unit-out: MI may fall by at most this share

    # first round (Step 5) and baselines
    first_round: int = 200               # 50-200 latents per site
    first_round_mix: Tuple[float, float, float] = (0.35, 0.35, 0.30)   # high-enrichment, frequent, random
    n_neurons: int = 32                  # comparison baselines (never part of a bar)
    n_random_dirs: int = 32

    # examples (Step 9)
    n_top: int = 20
    top_per_unit: int = 3
    top_per_chain: int = 1
    mid_per_decile: int = 3
    n_off_matched: int = 10
    n_off_random: int = 10

    # windows (Step 2): half-widths in steps, window = 2h + 1, centred on the token
    windows: Dict[str, Dict[str, int]] = field(default_factory=lambda: {
        'UCIHAR': {'short': 4, 'medium': 16, 'long': 32}, 'PEMS-SF': {'short': 3, 'medium': 9, 'long': 18}})
    past_windows: Tuple[int, int] = (8, 32)          # GTN step tower with mask=True: t-8..t and t-32..t
    fs: Dict[str, float] = field(default_factory=lambda: {'UCIHAR': 50.0, 'PEMS-SF': 1.0 / 600.0})
    # channels (Step 2.3): derived from x_raw, never averaged across units
    channels: Dict[str, List[str]] = field(default_factory=lambda: {
        'UCIHAR': ['acc_norm', 'gyro_norm', 'body_acc_x', 'body_gyro_x', 'grav_x'],
        'PEMS-SF': ['occ_mean', 'occ_spread', 'cluster_0', 'cluster_1', 'cluster_2', 'cluster_3']})
    n_pems_clusters: int = 4
    long_bands_hz: List[Tuple[float, float]] = field(default_factory=lambda: [(1.5, 3.0), (3.0, 8.0), (8.0, 20.0)])
    whole_bands_hz: List[Tuple[float, float]] = field(default_factory=lambda: [
        (0.0, 0.8), (0.8, 1.5), (1.5, 3.0), (3.0, 8.0), (8.0, 20.0)])
    pems_whole_bands_cps: List[Tuple[float, float]] = field(default_factory=lambda: [
        (1, 2), (3, 6), (7, 18), (19, 72)])          # PEMS-SF: cycles per day (one sample = one day)
    # signal features (Step 6, version 1.1)
    spec_half: Dict[str, int] = field(default_factory=lambda: {'PEMS-SF': 36})   # token-level spectral window
                                                     # 'spec' (73 steps ~ 12 h) where 'long' is too short for bands
    pems_token_bands_cpd: List[Tuple[float, float]] = field(default_factory=lambda: [(1, 8), (8, 18), (18, 72)])
    acf_min_lag: int = 2                             # periodicity: autocorrelation peaks at lags >= this (steps)
    shift_max_lag: int = 6                           # PEMS-SF token time_shift / lag_vs_mean: +-6 steps (1 h)
    day_shift_max_lag: int = 36                      # PEMS-SF whole-day day_shift: +-36 steps (6 h)
    # UCI HAR seasonality and phase shift (version 1.2). No shared reference cycle exists (windows start anywhere in
    # the gait cycle, and its period differs by person and activity), so each window is folded on its OWN period.
    cycle_min_acf: float = 0.2                       # cycle_dev only in windows whose autocorrelation peak >= this
    cycle_channels: List[str] = field(default_factory=lambda: [   # token-level cycle_dev: the gait channels only;
        'acc_norm', 'gyro_norm', 'body_acc_x', 'body_gyro_x'])     # grav_x (slow orientation) has almost no cycle
    uci_lag_max: int = 8                             # lag_vs_acc: +-8 steps (160 ms), under half a gait cycle
    # which property set Step 6 measures: 'classic' (the set above, version 1.2) or 'standard' (sae_standard: the
    # well-known time-series properties under their usual names, with plain-word labels)
    property_set: str = 'classic'

    # Step 12
    edit_strengths: Tuple[float, float, float] = (0.25, 0.5, 1.0)
    edit_min_units: int = 10
    edit_max_tokens: int = 40

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        s = cls(**known)
        for k in ('first_round_mix', 'past_windows', 'edit_strengths'):
            setattr(s, k, tuple(getattr(s, k)))
        s.long_bands_hz = [tuple(b) for b in s.long_bands_hz]
        s.whole_bands_hz = [tuple(b) for b in s.whole_bands_hz]
        s.pems_whole_bands_cps = [tuple(b) for b in s.pems_whole_bands_cps]
        s.pems_token_bands_cpd = [tuple(b) for b in s.pems_token_bands_cpd]
        return s

    @classmethod
    def find(cls, input_root='/kaggle/input', name='frozen_settings.json'):
        """The frozen settings written by the pilot notebook, if attached; else None."""
        hits = sorted(glob.glob(os.path.join(input_root, '**', name), recursive=True))
        if not hits:
            return None, None
        s = cls.load(hits[0])
        if s.version != SETTINGS_VERSION:
            log('WARNING: {} was frozen with settings version {}; the code is version {} (new Step 6 properties, '
                'their settings take the defaults). Re-run the pilot to freeze the current property set.'.format(
                    hits[0], s.version, SETTINGS_VERSION))
        return s, hits[0]

    def changed(self, **kw):
        """Apply pilot adjustments (name=value) and record them; refuses once frozen."""
        if self.frozen:
            raise RuntimeError('settings are frozen: change them only in the pilot')
        for k, v in kw.items():
            if k not in self.__dataclass_fields__:
                raise KeyError(k)
            setattr(self, k, v)
        return self


# ======================================================================================================================
# Step 1: the site and its HDF5 file
# ======================================================================================================================
def family(model):
    return 'tst' if model.startswith('tst') else model


def locate_h5(model, dataset, input_root):
    hits = sorted(glob.glob(os.path.join(input_root, '**', '{}_{}.h5'.format(model, dataset)), recursive=True))
    if not hits:
        raise FileNotFoundError('{}_{}.h5 not found under {}: attach the capture notebook output'.format(
            model, dataset, input_root))
    if len(hits) > 1:
        log('several copies of {}_{}.h5, using {}'.format(model, dataset, hits[0]))
    return hits[0]


def site_name(model, dataset, layer, tower=None):
    return '{}_{}_layer{}'.format(model, dataset, layer) + ('_' + tower if tower else '')


class Site:
    """One model x dataset x layer x tower. Holds x_raw, labels, splits, normalization and the model settings of the
    capture file. Activations are read on demand (load_acts)."""

    def __init__(self, model, dataset, layer, tower=None, input_root='/kaggle/input', h5_path=None):
        import h5py
        self.model, self.dataset, self.layer, self.tower = model, dataset, int(layer), tower
        self.fam = family(model)
        self.name = site_name(model, dataset, layer, tower)
        self.input_root = input_root
        self.h5_path = h5_path or locate_h5(model, dataset, input_root)
        with h5py.File(self.h5_path, 'r') as f:
            self.attrs = {k: _attr(v) for k, v in f.attrs.items()}
            keys = []
            f['acts'].visititems(lambda n, o: keys.append(n) if isinstance(o, h5py.Dataset) else None)
            blocks = {k: int(f['acts/' + k].attrs['block_number']) for k in keys}
            towers = sorted({k.split('/')[0] for k in keys if '/' in k})
            if towers and tower not in towers:
                raise ValueError('this model has towers {}: set TOWER to one of them'.format(towers))
            if not towers and tower is not None:
                raise ValueError('this model has one tower: set TOWER = None')
            cand = [k for k, b in blocks.items() if b == self.layer and (tower is None or k.startswith(tower + '/'))]
            if len(cand) != 1:
                raise ValueError('no array for block {}{}; captured: {}'.format(
                    layer, ' of the {} tower'.format(tower) if tower else '', blocks))
            self.acts_key = cand[0]
            ds = f['acts/' + self.acts_key]
            self.acts_attrs = {k: _attr(v) for k, v in ds.attrs.items()}
            self.acts_shape = tuple(ds.shape)
            self.captured_blocks = blocks
            g = f['data']
            self.x_raw = np.asarray(g['x_raw'][:], dtype=np.float32)
            self.y_true = np.asarray(g['y_true'][:], dtype=np.int64)
            self.label_raw = np.asarray(g['label_raw'][:], dtype=np.int64)
            self.split = np.asarray(g['split'][:], dtype=np.uint8)
            self.mi_split = np.asarray(g['mi_split'][:], dtype=np.uint8)
            self.sample_id = np.asarray(g['sample_id'][:], dtype=np.int64)
            self.subject_id = np.asarray(g['subject_id'][:], dtype=np.int64) if 'subject_id' in g else None
            names = g['y_true'].attrs.get('class_names', self.attrs.get('class_names'))
            self.class_names_file = _attr(names) if names is not None else None
            self.class_to_raw = list(np.asarray(g['y_true'].attrs.get('class_to_raw', self.attrs.get(
                'class_to_raw', np.arange(int(self.y_true.max()) + 1)))).tolist())
            self.y_pred = np.asarray(f['outputs/y_pred'][:], dtype=np.int64)
            self.logits = np.asarray(f['outputs/logits'][:], dtype=np.float32)
            self.gate = np.asarray(f['outputs/gate'][:], dtype=np.float32) if 'outputs/gate' in f else None
            self.norm = None
            if 'norm' in f:
                self.norm = dict(mean=np.asarray(f['norm/mean'][:]), std=np.asarray(f['norm/std'][:]),
                                 formula=_attr(f['norm'].attrs.get('formula', self.attrs.get('norm_formula'))))
        self.N, self.T, self.C = self.x_raw.shape
        self.d_in = int(self.acts_shape[-1])
        self.cls_position = self.attrs.get('cls_position')
        self.channel_names = list(self.attrs.get('channel_names') or ['ch{}'.format(i) for i in range(self.C)])
        if self.dataset == 'UCIHAR' and self.channel_names[:9] != UCIHAR_SIGNALS:
            raise ValueError('unexpected UCI HAR channel order {}'.format(self.channel_names))
        self.kind = ('channel' if tower == 'channel' else
                     'layer0' if (self.fam == 'tst' and self.layer == 0) else 'time')
        self.n_pos = self.C if self.kind == 'channel' else self.T
        expect_tok = self.T + (1 if self.cls_position is not None else 0) if self.kind != 'channel' else self.C
        if self.acts_shape[1] != expect_tok:
            raise ValueError('acts/{} has {} tokens per sample, expected {}'.format(
                self.acts_key, self.acts_shape[1], expect_tok))
        self.class_names = self._class_names()
        self.unit = self.subject_id.copy() if self.dataset == 'UCIHAR' else np.arange(self.N)
        self.unit_name = 'subject' if self.dataset == 'UCIHAR' else 'day'
        try:
            self.model_config = json.loads(self.attrs.get('model_config', '{}'))
        except (TypeError, ValueError):
            self.model_config = {}
        self.gtn_settings = None
        self.use_past = False
        if self.fam == 'gtn':
            mc = self.model_config
            self.gtn_settings = {k: mc.get(k) for k in ('NORMALIZE', 'mask', 'pe', 'VAL_FRACTION', 'd_model', 'N')}
            self.use_past = bool(mc.get('mask')) and self.kind == 'time'
        self._acts_cache = {}

    # -- descriptions --------------------------------------------------------------------------------------------
    def _class_names(self):
        K = int(self.attrs.get('K', self.y_true.max() + 1))
        names = self.class_names_file or [str(i) for i in range(K)]
        out = []
        for k in range(K):
            raw = self.class_to_raw[k] if k < len(self.class_to_raw) else k
            n = names[k] if k < len(names) else str(k)
            if self.dataset == 'UCIHAR' and str(n).strip().lstrip('-').isdigit():
                n = UCIHAR_ACTIVITIES.get(int(raw), n)
            elif self.dataset == 'PEMS-SF' and str(n).replace('.', '').isdigit():
                n = 'day{}'.format(int(float(raw)))
            out.append(str(n))
        return out

    def position_label(self, p):
        if self.kind == 'channel':
            return self.channel_names[p]
        if self.dataset == 'PEMS-SF':
            m = 10 * int(p)
            return '{:02d}:{:02d}'.format(m // 60, m % 60)
        return 't={}'.format(p)

    def scope(self):
        return dict(site=self.name, model=self.model, dataset=self.dataset, layer=self.layer, tower=self.tower,
                    kind=self.kind, acts_key=self.acts_key, acts_shape=list(self.acts_shape), hook=self.acts_attrs,
                    h5=self.h5_path, N=self.N, T=self.T, C=self.C, d_in=self.d_in, n_pos=self.n_pos,
                    cls_position=self.cls_position, cls_dropped=self.cls_position is not None,
                    class_names=self.class_names, norm_formula=self.attrs.get('norm_formula'),
                    gtn_settings=self.gtn_settings, past_windows=self.use_past,
                    captured_blocks=self.captured_blocks, unit=self.unit_name)

    # -- Step 1.4: capture checks ---------------------------------------------------------------------------------
    def capture_checks(self):
        """Checks 1-6 of the capture (from the file attributes and, if present, *_capture_report.json).
        Returns (table rows, all_passed)."""
        checks = {}
        try:
            checks.update(json.loads(self.attrs.get('checks', '{}')))
        except (TypeError, ValueError):
            pass
        rep_path = None
        base = os.path.splitext(os.path.basename(self.h5_path))[0]
        hits = sorted(glob.glob(os.path.join(self.input_root, '**', base + '_capture_report.json'), recursive=True))
        near = os.path.join(os.path.dirname(self.h5_path), base + '_capture_report.json')
        if os.path.isfile(near):
            hits = [near] + hits
        if hits:
            rep_path = hits[0]
            with open(rep_path) as f:
                rep = json.load(f)
            for k, v in rep.get('checks', {}).items():
                checks.setdefault(k, v)
        rows, ok = [], True
        need = ['1', '2a', '2b', '3a', '4', '5', '6'] if self.fam == 'gtn' else ['1', '2', '3a', '4', '5', '6']
        for n in need:
            k = [c for c in checks if c.split('_')[0] == n]
            passed = bool(k) and all(checks[c].get('passed', False) for c in k)
            ok = ok and passed
            rows.append(dict(check=k[0] if k else n + ' (missing)', passed=passed,
                             details={a: b for a, b in (checks[k[0]].items() if k else []) if a != 'passed'}))
        for c in checks:
            if c.startswith('3b'):
                rows.append(dict(check=c, passed=True, details={a: b for a, b in checks[c].items() if a != 'passed'}))
        return rows, ok, rep_path

    # -- activations ----------------------------------------------------------------------------------------------
    def load_acts(self, samples, cache_key=None):
        """float16 activations [len(samples), n_pos, d] (CLS dropped), samples sorted ascending."""
        import h5py
        if cache_key is not None and cache_key in self._acts_cache:
            return self._acts_cache[cache_key]
        samples = np.asarray(samples)
        out = np.empty((len(samples), self.n_pos, self.d_in), dtype=np.float16)
        keep = slice(None)
        if self.cls_position is not None and self.kind != 'channel':
            keep = np.ones(self.acts_shape[1], bool)
            keep[int(self.cls_position)] = False
        with h5py.File(self.h5_path, 'r') as f:
            ds = f['acts/' + self.acts_key]
            block = int(ds.chunks[0]) if ds.chunks else 256
            pos = 0
            groups = np.split(samples, np.flatnonzero(np.diff(samples // block)) + 1)
            for sel in groups:
                if len(sel) == 0:
                    continue
                lo = int(sel[0]) // block * block
                a = ds[lo:min(lo + block, self.N)][sel - lo]
                out[pos:pos + len(sel)] = a[:, keep]
                pos += len(sel)
        if cache_key is not None:
            self._acts_cache[cache_key] = out
        return out

    def model_input(self, x_raw):
        """The model's input from x_raw, as in mi_io.recompute_input (used by the edit tests)."""
        if self.fam == 'gtn':
            return np.nan_to_num(x_raw).astype(np.float32)
        if self.fam == 'vanilla':
            return ((x_raw - self.norm['mean']) / self.norm['std']).astype(np.float32)
        return ((x_raw.astype(np.float64) - self.norm['mean']) / (self.norm['std'] + np.finfo(float).eps)
                ).astype(np.float32)


# ======================================================================================================================
# Step 1.2 / 1.7: SAE candidates, choice, variance-explained check
# ======================================================================================================================
def _import_sae():
    import importlib
    return importlib.import_module('sae')


def find_sae_candidates(site, input_root=None, extra_paths=(), center=None):
    """ReLU SAE checkpoints whose saved config was trained on this site's array (acts_key + file name).
    center: keep only SAEs trained with this centring ('none' | 'window' | 'token' | 'both'); None = any."""
    input_root = input_root or site.input_root
    files = []
    for name in ('sae_final.pt', 'sae_best.pt', 'ckpt.pt'):
        files += glob.glob(os.path.join(input_root, '**', name), recursive=True)
    files += list(extra_paths)
    base = '{}_{}.h5'.format(site.model, site.dataset)
    out = []
    for p in sorted(set(files)):
        try:
            ck = torch.load(p, map_location='cpu', weights_only=False)
        except Exception as err:                                  # noqa: BLE001
            log('  cannot read {}: {}'.format(p, err))
            continue
        cfg = ck.get('config', {})
        if cfg.get('acts_key') != site.acts_key or os.path.basename(str(cfg.get('data_path', ''))) != base:
            continue
        if 'W_enc' not in ck.get('sae', {}):
            continue
        cen = (ck.get('centering') or {}).get('mode') or cfg.get('center') or 'none'
        if center is not None and cen != center:
            continue
        kind = os.path.basename(p).replace('.pt', '').replace('sae_', '')
        log_path = os.path.join(os.path.dirname(p), 'log.jsonl')
        out.append(dict(path=p, kind=kind, config=cfg, act_scale=float(ck['act_scale']),
                        d_sae=int(ck['sae']['W_enc'].shape[1]), step=ck.get('step'), best=ck.get('best'),
                        center=cen, pre_bias=bool(cfg.get('pre_bias', False)),
                        log_path=log_path if os.path.isfile(log_path) else None))
    finals = {os.path.dirname(c['path']) for c in out if c['kind'] == 'final'}
    out = [c for c in out if not (c['kind'] == 'ckpt' and os.path.dirname(c['path']) in finals)]
    return out


def sae_val_samples(site, cfg):
    """The validation samples of SAE training, rebuilt exactly as sae.ActivationData does (same seed, val_frac)."""
    sample_idx = np.arange(site.N)
    if cfg.get('mi_split') is not None:
        sample_idx = np.flatnonzero(site.mi_split == int(cfg['mi_split']))
    rng = np.random.default_rng(int(cfg.get('seed', 0)))
    perm = rng.permutation(sample_idx)
    n_val = min(len(perm) - 1, max(1, int(round(float(cfg.get('val_frac', 0.05)) * len(perm)))))
    return np.sort(perm[:n_val])


def logged_val_var_explained(cand):
    """Validation variance explained from the training log (final) or the checkpoint's 'best' record."""
    if cand['kind'] == 'best' and cand.get('best'):
        return float(cand['best']['val_var_explained'])
    if cand.get('log_path'):
        val = [json.loads(l) for l in open(cand['log_path']) if 'val_var_explained' in l]
        if val:
            return float(val[-1]['val_var_explained'])
    return None


@torch.no_grad()
def evaluate_sae(site, cand, device, batch=8192):
    """Variance explained, L0, dead share and near-duplicates on the SAE's own validation samples."""
    sae = _import_sae()
    model, scale = sae.load_sae(cand['path'], device=str(device))
    val = sae_val_samples(site, cand['config'])
    acts = site.load_acts(val)                                          # [n_val, n_pos, d]
    per = max(1, batch // max(site.n_pos, 1))                           # whole samples per batch (centring)
    cen = getattr(model, 'centering', None)
    sse = ss = ss_raw = 0.0
    sx = torch.zeros(site.d_in, dtype=torch.float64, device=device)
    sx_raw = torch.zeros(site.d_in, dtype=torch.float64, device=device)
    fired = torch.zeros(model.d_sae, dtype=torch.float64, device=device)
    l0 = 0.0
    for s in range(0, len(acts), per):
        raw = torch.from_numpy(acts[s:s + per].astype(np.float32)).to(device)
        x = (raw if cen is None else cen.apply(raw)).reshape(-1, site.d_in) * scale
        raw = raw.reshape(-1, site.d_in) * scale
        f, xh = model(x)
        sse += float((x - xh).double().pow(2).sum())
        ss += float(x.double().pow(2).sum())
        sx += x.double().sum(0)
        ss_raw += float(raw.double().pow(2).sum())
        sx_raw += raw.double().sum(0)
        fired += (f > 0).double().sum(0)
        l0 += float((f > 0).sum())
    n = len(acts) * site.n_pos
    ve = 1 - sse / max(ss - float(sx.pow(2).sum()) / n, 1e-12)          # of the SAE input (what training logs)
    ve_full = 1 - sse / max(ss_raw - float(sx_raw.pow(2).sum()) / n, 1e-12)   # of the uncentred activations
    alive = fired > 0
    dup = _near_dup(model, alive)
    logged = logged_val_var_explained(cand)
    return dict(kind=cand['kind'], path=cand['path'], d_sae=model.d_sae, act_scale=scale, val_samples=len(val),
                center=cen.mode if cen is not None else 'none', val_var_explained_full=ve_full,
                val_tokens=n, val_var_explained=ve, logged_val_var_explained=logged,
                ve_matches_log=(None if logged is None else abs(ve - logged) < 2e-3),
                val_l0=l0 / n, dead_frac=float((~alive).float().mean()), near_duplicates=dup,
                step=cand.get('step'))


def _near_dup(model, alive, thr=0.9):
    """Alive latents whose decoder direction has cosine > thr with another alive latent's."""
    W = torch.nn.functional.normalize(model.W_dec, dim=1)[alive]
    dup = 0
    for s in range(0, len(W), 2048):
        c = W[s:s + 2048] @ W.T
        c[torch.arange(len(c)), torch.arange(s, s + len(c))] = -1
        dup += int((c.max(1).values > thr).sum())
    return dup


def choose_sae(evals, choice='auto'):
    """Pick one SAE per site. 'final' / 'best' / a path force it; 'auto' takes the one with fewer dead and
    near-duplicate latents among those whose variance explained is within 0.01 of the highest (ties -> final)."""
    if not evals:
        raise FileNotFoundError('no ReLU SAE trained on this array was found: attach the training notebook output')
    if choice in ('final', 'best'):
        hit = [e for e in evals if e['kind'] == choice]
        if not hit:
            raise FileNotFoundError('no sae_{}.pt among {}'.format(choice, [e['path'] for e in evals]))
        if len(hit) > 1:
            raise ValueError('{} sae_{}.pt files fit this site ({}): set SAE_CENTER to keep one kind of SAE, or give '
                             'SAE_CHOICE as a path'.format(len(hit), choice, [e['path'] for e in hit]))
        return hit[0], 'forced: {}'.format(choice)
    if choice not in ('auto', None):
        hit = [e for e in evals if os.path.abspath(e['path']) == os.path.abspath(choice)]
        if not hit:
            raise FileNotFoundError(choice)
        return hit[0], 'forced: path'
    top = max(e['val_var_explained'] for e in evals)
    ok = [e for e in evals if e['val_var_explained'] >= top - 0.01] or evals
    ok.sort(key=lambda e: (e['dead_frac'] + e['near_duplicates'] / max(e['d_sae'], 1), e['kind'] != 'final'))
    e = ok[0]
    return e, ('auto: variance explained {:.4f} (best {:.4f}), dead {:.1%}, near-duplicates {}'.format(
        e['val_var_explained'], top, e['dead_frac'], e['near_duplicates']))


# ======================================================================================================================
# Step 4: splits, recording chains, token table
# ======================================================================================================================
def build_chains(x_raw):
    """UCI HAR recording chains: window B follows A when A's last 64 steps equal B's first 64 (all 9 channels).
    Returns (chain_id, place) for the windows of one split, in the order given."""
    n, T, _ = x_raw.shape
    half = T // 2
    first = {}
    for i in range(n):
        first.setdefault(x_raw[i, :half].tobytes(), []).append(i)
    nxt = -np.ones(n, np.int64)
    for i in range(n):
        c = [j for j in first.get(x_raw[i, T - half:].tobytes(), []) if j != i]
        if c:
            nxt[i] = min(c, key=lambda j: abs(j - i - 1))
    has_prev = np.zeros(n, bool)
    has_prev[nxt[nxt >= 0]] = True
    chain = -np.ones(n, np.int64)
    place = -np.ones(n, np.int64)
    cid = 0
    for start in np.flatnonzero(~has_prev):
        i, k = start, 0
        while i >= 0 and chain[i] < 0:
            chain[i], place[i] = cid, k
            i, k = nxt[i], k + 1
        cid += 1
    for i in np.flatnonzero(chain < 0):                         # cycles (not expected): own chain each
        chain[i], place[i] = cid, 0
        cid += 1
    return chain, place


class SplitData:
    """One split: 'label' (MI-train, labeling) or 'check' (MI-test, checking). Per-sample metadata."""

    def __init__(self, site, which):
        self.site, self.name = site, which
        code = 0 if which == 'label' else 1
        self.samples = np.flatnonzero(site.mi_split == code)
        self.n = len(self.samples)
        self.n_pos = site.n_pos
        s = self.samples
        self.unit = site.unit[s]
        self.y = site.y_true[s]
        self.y_pred = site.y_pred[s]
        self.correct = self.y == self.y_pred
        if site.dataset == 'UCIHAR':
            self.chain, self.chain_place = build_chains(site.x_raw[s])
        else:
            self.chain, self.chain_place = np.arange(self.n), np.zeros(self.n, np.int64)
        # cross-sample matching groups: same class (UCI HAR: and same subject)
        key = self.y * 100000 + (self.unit if site.dataset == 'UCIHAR' else 0)
        _, self.group = np.unique(key, return_inverse=True)
        _, self.unit_idx = np.unique(self.unit, return_inverse=True)
        self.n_units = int(self.unit_idx.max()) + 1
        self.x_raw = site.x_raw[s]

    def token_table(self, valid=None):
        import pandas as pd
        n, P = self.n, self.n_pos
        df = pd.DataFrame(dict(
            sample=np.repeat(self.samples, P), row=np.repeat(np.arange(n), P), pos=np.tile(np.arange(P), n),
            unit=np.repeat(self.unit, P), chain=np.repeat(self.chain, P), chain_place=np.repeat(self.chain_place, P),
            y_true=np.repeat(self.y, P), y_pred=np.repeat(self.y_pred, P), correct=np.repeat(self.correct, P),
            split=self.name))
        if self.site.kind == 'channel':
            df = df.rename(columns={'pos': 'channel'})
        else:
            df['timestep'] = df['pos']               # CLS already dropped: position p = time step p
        for w, m in (valid or {}).items():
            df['valid_' + w] = np.tile(m, n)
        return df


# ======================================================================================================================
# Step 4: encoding (ReLU outputs sparse; pre-activation statistics of every latent)
# ======================================================================================================================
def default_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class SAEWrap:
    """Loaded ReLU SAE + act_scale (+ its centring map); pre-activations of raw (unscaled) activations."""

    def __init__(self, path, device):
        sae = _import_sae()
        self.model, self.scale = sae.load_sae(path, device=str(device))
        self.centering = getattr(self.model, 'centering', None)
        self.center_mode = self.centering.mode if self.centering is not None else 'none'
        self.device = device
        self.d_sae, self.d_in = self.model.d_sae, self.model.d_in
        self.W_enc = self.model.W_enc.detach()
        self.b_enc = self.model.b_enc.detach()
        self.W_dec = self.model.W_dec.detach()
        self.path = path

    def center(self, a):
        """Whole samples [n, n_pos, d] (numpy or torch) -> the SAE's input (unchanged without centring)."""
        return a if self.centering is None else self.centering.apply(a)

    @torch.no_grad()
    def pre(self, x, latents=None):
        """x: raw activations of whole samples [n, n_pos, d_in] (numpy or torch) -> pre-activations
        [n * n_pos, n_latents] (torch, device). Rows [m, d_in] are accepted only for SAEs without centring."""
        x = torch.as_tensor(np.asarray(x, dtype=np.float32) if not torch.is_tensor(x) else x,
                            dtype=torch.float32, device=self.device)
        if x.ndim == 3:
            x = self.center(x).reshape(-1, x.shape[-1])
        elif self.centering is not None:
            raise ValueError('this SAE centres whole samples: pass activations as [n, n_pos, d], not rows')
        x = x * self.scale
        if latents is None:
            return x @ self.W_enc + self.b_enc
        li = torch.as_tensor(np.asarray(latents), device=self.device, dtype=torch.long)
        return x @ self.W_enc[:, li] + self.b_enc[li]


@torch.no_grad()
def encode_split(site, split, sw, batch_samples=None, stats=True):
    """Encode every token of the split. Returns dict:
        F       scipy CSR [n_tokens, d_sae] of the ReLU outputs (token = row * n_pos + pos)
        stats   (labeling) per-latent sums for ICC and lag-1 autocorrelation of the pre-activation"""
    import scipy.sparse as sp
    acts = site.load_acts(split.samples, cache_key=split.name)
    P, D = site.n_pos, sw.d_sae
    if batch_samples is None:
        batch_samples = max(1, int(2 ** 24 // max(P * D, 1)))
    rows, cols, vals = [], [], []
    dev = sw.device
    S1 = torch.zeros(D, dtype=torch.float64, device=dev)
    S2 = torch.zeros(D, dtype=torch.float64, device=dev)
    smean = np.zeros((split.n, D), np.float32) if stats else None
    L = {k: torch.zeros(D, dtype=torch.float64, device=dev) for k in ('xy', 'x', 'y', 'xx', 'yy')}
    t0 = time.time()
    for s in range(0, split.n, batch_samples):
        a = acts[s:s + batch_samples]
        b = len(a)
        pre = sw.pre(a)                                          # [b * P, D] (centring per sample inside)
        f = torch.relu(pre)
        nz = torch.nonzero(f > 0, as_tuple=True)
        rows.append((nz[0] + s * P).cpu().numpy().astype(np.int64))
        cols.append(nz[1].cpu().numpy().astype(np.int32))
        vals.append(f[nz].cpu().numpy().astype(np.float32))
        if stats:
            p3 = pre.view(b, P, D).double()
            S1 += p3.sum((0, 1))
            S2 += p3.pow(2).sum((0, 1))
            smean[s:s + b] = p3.mean(1).float().cpu().numpy()
            if P > 1:
                x, y = p3[:, :-1], p3[:, 1:]
                L['xy'] += (x * y).sum((0, 1))
                L['x'] += x.sum((0, 1))
                L['y'] += y.sum((0, 1))
                L['xx'] += x.pow(2).sum((0, 1))
                L['yy'] += y.pow(2).sum((0, 1))
    r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    F = sp.csr_matrix((v, (r, c)), shape=(split.n * P, D))
    out = dict(F=F, seconds=time.time() - t0, l0=F.nnz / max(F.shape[0], 1))
    if stats:
        n = split.n * P
        mean = (S1 / n).cpu().numpy()
        var = (S2 / n).cpu().numpy() - mean ** 2
        ac = np.full(D, np.nan)
        if P > 1:
            m = split.n * (P - 1)
            mx, my = (L['x'] / m).cpu().numpy(), (L['y'] / m).cpu().numpy()
            cov = (L['xy'] / m).cpu().numpy() - mx * my
            vx = (L['xx'] / m).cpu().numpy() - mx ** 2
            vy = (L['yy'] / m).cpu().numpy() - my ** 2
            ac = cov / np.sqrt(np.clip(vx * vy, 1e-30, None))
        between = smean.astype(np.float64).var(0)
        out['stats'] = dict(pre_mean=mean, pre_var=var, icc=between / np.clip(var, 1e-30, None), ac1=ac,
                            sample_mean=smean)
    return out


@torch.no_grad()
def pre_activations(site, split, sw, latents, batch_samples=256):
    """float16 pre-activations [n_s, n_pos, len(latents)] of chosen latents."""
    acts = site.load_acts(split.samples, cache_key=split.name)
    out = np.empty((split.n, site.n_pos, len(latents)), np.float16)
    for s in range(0, split.n, batch_samples):
        a = acts[s:s + batch_samples]
        out[s:s + len(a)] = sw.pre(a, latents).view(
            len(a), site.n_pos, -1).cpu().numpy().astype(np.float16)
    return out


@torch.no_grad()
def baseline_projections(site, split, n_neurons, n_random, seed, sw=None):
    """Comparison baselines: model neurons (activation dimensions) and random unit directions [n_s, n_pos, k].
    With an SAE that centres its input (sw), the baselines read the same centred activations, so the comparison
    stays like for like."""
    rng = np.random.default_rng(seed + 17)
    neurons = np.sort(rng.choice(site.d_in, min(n_neurons, site.d_in), replace=False))
    R = rng.standard_normal((site.d_in, n_random)).astype(np.float32)
    R /= np.linalg.norm(R, axis=0, keepdims=True)
    acts = site.load_acts(split.samples, cache_key=split.name)
    if sw is not None and sw.centering is not None:
        acts = sw.center(acts.astype(np.float32))
    a = acts.reshape(-1, site.d_in)
    out = np.empty((len(a), len(neurons) + n_random), np.float16)
    for s in range(0, len(a), 2 ** 16):
        x = a[s:s + 2 ** 16].astype(np.float32)
        out[s:s + len(x), :len(neurons)] = x[:, neurons]
        out[s:s + len(x), len(neurons):] = x @ R
    names = ['neuron_{}'.format(i) for i in neurons] + ['random_{}'.format(i) for i in range(n_random)]
    return out.reshape(split.n, site.n_pos, -1), names


# ======================================================================================================================
# Step 5: describe and sort latents
# ======================================================================================================================
def latent_summary(site, split, enc, settings):
    """One row per latent (all latents) on the labeling split, with its category."""
    import pandas as pd
    F = enc['F'].tocsc()
    P = site.n_pos
    D = F.shape[1]
    n_tok = F.shape[0]
    tok_row = np.arange(n_tok) // P
    tok_pos = np.arange(n_tok) % P
    tok_unit = split.unit_idx[tok_row]
    tok_y = split.y[tok_row]
    K = len(site.class_names)
    class_share = np.bincount(split.y, minlength=K) / split.n
    min_units = settings.min_units_label[site.dataset]
    st = enc['stats']
    rec = dict(latent=np.arange(D), p99=np.zeros(D), on_thr=np.zeros(D), n_nonzero=np.zeros(D, np.int64),
               n_on=np.zeros(D, np.int64), firing_rate=np.zeros(D), mean_on=np.full(D, np.nan),
               median_on=np.full(D, np.nan), n_units=np.zeros(D, np.int64), n_on_samples=np.zeros(D, np.int64),
               main_class=np.full(D, -1), class_enrich_max=np.full(D, np.nan), pos_entropy=np.full(D, np.nan),
               main_pos=np.full(D, -1))
    enrich = np.full((D, K), np.nan)
    pos_hist_top = {}
    for j in range(D):
        a, b = F.indptr[j], F.indptr[j + 1]
        if b == a:
            continue
        v = F.data[a:b]
        r = F.indices[a:b]
        p99 = float(np.percentile(v, 99))
        thr = settings.on_frac_of_p99 * p99
        on = v > thr
        rec['p99'][j], rec['on_thr'][j], rec['n_nonzero'][j] = p99, thr, b - a
        n_on = int(on.sum())
        rec['n_on'][j] = n_on
        if n_on == 0:
            continue
        ro, vo = r[on], v[on]
        rec['firing_rate'][j] = n_on / n_tok
        rec['mean_on'][j], rec['median_on'][j] = float(vo.mean()), float(np.median(vo))
        rec['n_units'][j] = len(np.unique(tok_unit[ro]))
        rec['n_on_samples'][j] = len(np.unique(tok_row[ro]))
        cs = np.bincount(tok_y[ro], minlength=K) / n_on
        e = cs / np.clip(class_share, 1e-12, None)
        enrich[j] = e
        rec['main_class'][j], rec['class_enrich_max'][j] = int(e.argmax()), float(e.max())
        ph = np.bincount(tok_pos[ro], minlength=P).astype(np.float64)
        q = ph / ph.sum()
        nzq = q[q > 0]
        rec['pos_entropy'][j] = float(-(nzq * np.log(nzq)).sum() / np.log(P)) if P > 1 else 1.0
        rec['main_pos'][j] = int(ph.argmax())
    df = pd.DataFrame(rec)
    df['icc'] = st['icc']
    df['ac1'] = st['ac1']
    df['pre_mean'] = st['pre_mean']
    df['pre_sd'] = np.sqrt(np.clip(st['pre_var'], 0, None))
    cat = np.full(D, 'token-level', dtype=object)
    cat[df.icc.values > settings.icc_sample_level] = 'sample-level'
    cat[df.firing_rate.values > settings.dense_rate] = 'dense'
    cat[df.n_units.values < min_units] = 'too rare'
    cat[df.n_on.values == 0] = 'dead'
    df['category'] = cat
    df['pos_flag'] = (df.pos_entropy < settings.pos_entropy_flag) & (df.n_on > 0)
    df['main_class_name'] = [site.class_names[k] if k >= 0 else '' for k in df.main_class]
    return df, enrich


def select_first_round(summary, settings, n=None, seed=None, must=()):
    """Step 5: first-round latents = high class enrichment + frequent + random, from the usable ones
    (token-level and sample-level; dead, too rare and dense are set aside)."""
    n = n or settings.first_round
    rng = np.random.default_rng(settings.seed if seed is None else seed)
    use = summary[summary.category.isin(['token-level', 'sample-level'])]
    n_e, n_f = int(round(settings.first_round_mix[0] * n)), int(round(settings.first_round_mix[1] * n))
    chosen, why = [], {}
    for j in must:
        if j not in why:
            chosen.append(int(j))
            why[int(j)] = 'requested'
    for j in use.sort_values('class_enrich_max', ascending=False).latent.values:
        if len([k for k in why.values() if k == 'high-enrichment']) >= n_e:
            break
        if j not in why:
            chosen.append(int(j))
            why[int(j)] = 'high-enrichment'
    for j in use.sort_values('firing_rate', ascending=False).latent.values:
        if len([k for k in why.values() if k == 'frequent']) >= n_f:
            break
        if j not in why:
            chosen.append(int(j))
            why[int(j)] = 'frequent'
    rest = [int(j) for j in use.latent.values if j not in why]
    for j in rng.permutation(rest)[:max(0, n - len(chosen))]:
        chosen.append(int(j))
        why[int(j)] = 'random'
    chosen = sorted(chosen)
    return chosen, why


# ======================================================================================================================
# Step 2 / Step 6: channels, windows, properties
# ======================================================================================================================
def pems_clusters(x_lab, k, seed):
    """Fixed sensor clusters chosen on MI-train: k-means on each sensor's mean daily profile (z-scored)."""
    from sklearn.cluster import KMeans
    prof = x_lab.mean(0).T                                        # [C, T]
    prof = (prof - prof.mean(1, keepdims=True)) / (prof.std(1, keepdims=True) + 1e-9)
    lev = x_lab.mean((0, 1))[:, None]
    feat = np.concatenate([prof, 3 * (lev - lev.mean()) / (lev.std() + 1e-9)], axis=1)
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(feat)


def derived_channels(dataset, x, names, clusters=None):
    """Channel series [n, T] (float64) from x_raw [n, T, C]. UCI HAR: acc_norm / gyro_norm (physical units),
    gravity = total_acc - body_acc, raw channels by name. PEMS-SF: occupancy summaries over sensors."""
    out = {}
    if dataset == 'UCIHAR':
        x = x.astype(np.float64)
        idx = {n: i for i, n in enumerate(UCIHAR_SIGNALS)}
        for n in names:
            if n == 'acc_norm':
                out[n] = np.sqrt((x[:, :, 0:3] ** 2).sum(-1))
            elif n == 'gyro_norm':
                out[n] = np.sqrt((x[:, :, 3:6] ** 2).sum(-1))
            elif n.startswith('grav_'):
                a = 'xyz'.index(n[-1])
                out[n] = x[:, :, 6 + a] - x[:, :, a]
            elif n in idx:
                out[n] = x[:, :, idx[n]]
            else:
                raise KeyError('unknown UCI HAR channel {}'.format(n))
    else:
        for n in names:
            if n == 'occ_mean':
                out[n] = x.mean(-1, dtype=np.float64)
            elif n == 'occ_spread':
                out[n] = x.std(-1, dtype=np.float64)
            elif n.startswith('cluster_'):
                k = int(n.split('_')[1])
                out[n] = x[:, :, clusters == k].mean(-1, dtype=np.float64)
            elif n.startswith('sensor_'):
                out[n] = x[:, :, int(n.split('_')[1]) - 1].astype(np.float64)
            else:
                raise KeyError('unknown PEMS-SF channel {}'.format(n))
    return out


def _sw(y, W):
    return np.lib.stride_tricks.sliding_window_view(y, W, axis=1)


def _place(vals, T, lo):
    out = np.full((vals.shape[0], T), np.nan, np.float32)
    out[:, lo:lo + vals.shape[1]] = vals
    return out


def _detrend_hann(seg):
    """seg [..., W] -> linear trend removed, Hann taper applied."""
    W = seg.shape[-1]
    t = np.arange(W) - (W - 1) / 2
    m = seg.mean(-1, keepdims=True)
    b = (seg * t).sum(-1, keepdims=True) / (t ** 2).sum()
    return (seg - m - b * t) * np.hanning(W)


def spectral_props(seg, fs, bands, min_cycles=2):
    """Band power shares, dominant frequency (>= min_cycles full cycles) and spectral entropy of segments [..., W]."""
    W = seg.shape[-1]
    p = np.abs(np.fft.rfft(_detrend_hann(seg), axis=-1)) ** 2
    f = np.arange(p.shape[-1]) * fs / W
    p = p[..., 1:]
    f = f[1:]
    tot = p.sum(-1)
    flat = tot < 1e-20
    tot = np.where(flat, 1.0, tot)
    out = {}
    for lo, hi in bands:
        sel = (f >= lo) & (f < hi)
        v = p[..., sel].sum(-1) / tot
        out[(lo, hi)] = np.where(flat, np.nan, v)
    ok = np.arange(1, p.shape[-1] + 1) >= min_cycles
    k = np.argmax(np.where(ok, p, -1), axis=-1)
    out['dom_freq'] = np.where(flat, np.nan, f[k])
    q = p / tot[..., None]
    ent = -(q * np.log(q + 1e-12)).sum(-1) / np.log(p.shape[-1])
    out['spec_entropy'] = np.where(flat, np.nan, ent)
    return out


def _window_basic(y, h, which):
    """Centred window properties of y [n, T] with half-width h. Returns dict prop -> [n, T-2h] (valid part)."""
    W = 2 * h + 1
    v = _sw(y, W)
    t = np.arange(W) - h
    lev = v.mean(-1)
    sd = v.std(-1)
    flat = sd < 1e-9
    sdn = np.where(flat, np.nan, sd)
    out = {}
    if 'level' in which:
        out['level'] = lev
    if 'spread' in which:
        out['spread'] = sd
    if 'p2p' in which:
        out['p2p'] = v.max(-1) - v.min(-1)
    if 'roughness' in which:
        d = np.diff(y, axis=1)
        out['roughness'] = _sw(d, W - 1).std(-1)
    if 'slope' in which or 'line_r2' in which:
        slope = (v * t).sum(-1) / (t ** 2).sum()
        if 'slope' in which:
            out['slope'] = slope
        if 'line_r2' in which:
            out['line_r2'] = np.clip(slope ** 2 * (t ** 2).sum() / (W * sdn ** 2), 0, 1)
    if 'curvature' in which:
        p2 = t ** 2 - (t ** 2).mean()
        out['curvature'] = (v * p2).sum(-1) / (p2 ** 2).sum()
    if 'step' in which:
        out['step'] = (v[..., t > 0].mean(-1) - v[..., t < 0].mean(-1)) / sdn
    if 'spike' in which:
        med = np.median(v, axis=-1)
        out['spike'] = np.abs(v - med[..., None]).max(-1) / sdn
    if 'peak_pos' in which:
        am = v.argmax(-1)
        out['peak_pos'] = np.where(flat, np.nan, np.minimum(am * 3 // W, 2)).astype(np.float64)
    return out


def _past_basic(y, L, which):
    """Past-only window t-L..t: properties at positions L..T-1. Returns dict prop -> [n, T-L]."""
    W = L + 1
    v = _sw(y, W)
    t = np.arange(W) - L / 2
    sd = v.std(-1)
    flat = sd < 1e-9
    sdn = np.where(flat, np.nan, sd)
    out = {'level': v.mean(-1), 'spread': sd}
    d = np.diff(y, axis=1)
    out['roughness'] = _sw(d, L).std(-1)
    slope = (v * t).sum(-1) / (t ** 2).sum()
    out['slope'] = slope
    out['line_r2'] = np.clip(slope ** 2 * (t ** 2).sum() / (W * sdn ** 2), 0, 1)
    med = np.median(v, axis=-1)
    out['spike'] = np.abs(v - med[..., None]).max(-1) / sdn
    if 'curvature' in which:
        p2 = t ** 2 - (t ** 2).mean()
        out['curvature'] = (v * p2).sum(-1) / (p2 ** 2).sum()
        out['step'] = (v[..., t > 0].mean(-1) - v[..., t < 0].mean(-1)) / sdn
    return {k: v for k, v in out.items() if k in which}


def acf_peak(seg, min_lag=2):
    """Periodicity of segments [..., W]: height of the highest LOCAL maximum of the autocorrelation (mean removed,
    normalised by the lag-0 energy) at lags min_lag..W//2, and that lag (the period, in steps). A local maximum is
    required so the slow decay of a smooth signal at short lags does not count as periodic. Height 0 / lag NaN when
    there is no local maximum; both NaN for a flat segment."""
    W = seg.shape[-1]
    L = W // 2
    v = seg - seg.mean(-1, keepdims=True)
    den = (v ** 2).sum(-1)
    flat = np.sqrt(den / W) < 1e-9
    den = np.where(flat, 1.0, den)
    if L + 1 >= W or min_lag < 2 or min_lag > L:
        nan = np.full(seg.shape[:-1], np.nan)
        return nan, nan.copy()
    a = np.stack([(v[..., :W - l] * v[..., l:]).sum(-1) for l in range(1, L + 2)], -1) / den[..., None]
    mid = a[..., min_lag - 1:L]                              # lags min_lag..L
    prev = a[..., min_lag - 2:L - 1]                         # lags min_lag-1..L-1
    nxt = a[..., min_lag:L + 1]                              # lags min_lag+1..L+1
    h = np.where((mid > prev) & (mid >= nxt), mid, -np.inf)
    k = h.argmax(-1)
    best = h.max(-1)
    found = np.isfinite(best)
    height = np.where(found, np.maximum(best, 0.0), 0.0)
    lag = np.where(found, k + min_lag, np.nan).astype(np.float64)
    return np.where(flat, np.nan, height), np.where(flat, np.nan, lag)


def _ordered_lags(L):
    """0, 1, -1, 2, -2, ...: argmax then prefers the smallest shift among equal correlations."""
    return [0] + [s * l for l in range(1, L + 1) for s in (1, -1)]


def _rowcorr(a, b):
    """Pearson correlation along the last axis (NaN where either side is flat)."""
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.sqrt((a ** 2).sum(-1) * (b ** 2).sum(-1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 1e-18, (a * b).sum(-1) / np.where(den > 1e-18, den, 1.0), np.nan)


def window_lag(a, b, h, L):
    """Phase shift, token level: the lag l in -L..L (steps) that best aligns the centred window a[t+l-h .. t+l+h]
    with b[t-h .. t+h] (Pearson). Positive = the pattern in a comes l steps LATER than in b. a [n, T], b [n, T] or
    [1, T]. Returns [n, T-2(h+L)] for positions h+L .. T-1-h-L (NaN where every lag is flat)."""
    T = a.shape[1]
    W = 2 * h + 1
    S = T - W - 2 * L + 1
    if S <= 0:
        return np.full((a.shape[0], 0), np.nan)
    Aw, Bw = _sw(a, W), _sw(b, W)
    B0 = Bw[:, L:L + S]
    lags = _ordered_lags(L)
    c = np.stack([_rowcorr(Aw[:, L + l:L + l + S], B0) for l in lags], -1)       # [n, S, n_lags]
    allnan = np.isnan(c).all(-1)
    k = np.nanargmax(np.where(allnan[..., None], 0.0, c), axis=-1)
    return np.where(allnan, np.nan, np.asarray(lags, np.float64)[k])


def series_lag(y, ref, L):
    """Phase shift, whole series: the lag l in -L..L that maximises corr(y[t+l], ref[t]) over the overlap.
    Positive = the series runs l steps LATER than ref. y [n, T], ref [T] (one reference) or [n, T] (one per row).
    Returns [n]."""
    T = y.shape[1]
    ref = np.atleast_2d(ref)
    lags = _ordered_lags(min(L, T // 2))
    cols = []
    for l in lags:
        if l >= 0:
            cols.append(_rowcorr(y[:, l:], ref[:, :T - l]))
        else:
            cols.append(_rowcorr(y[:, :T + l], ref[:, -l:]))
    c = np.stack(cols, -1)
    allnan = np.isnan(c).all(-1)
    k = np.nanargmax(np.where(allnan[:, None], 0.0, c), axis=-1)
    return np.where(allnan, np.nan, np.asarray(lags, np.float64)[k])


def cycle_fold(y, min_lag=2):
    """Seasonal decomposition of each series y [n, T] on its OWN period (UCI HAR: the gait cycle of that window).
    The linear trend is removed; the period P is the lag of the highest autocorrelation peak of the detrended series
    (min_lag <= P <= T // 2, so at least 2 cycles); the seasonal part is the series' typical cycle, s[t] = mean of the
    detrended series over the steps with the same t mod P. Returns
        strength [n]   share of the detrended variance the typical cycle explains, adjusted for the P - 1 values it
                       fits, so long periods are not favoured (white noise still scores ~0.1: its period is the
                       best of many lags; a clean gait cycle ~0.95): max(0, 1 -
                       (SS_resid / (T - P - 1)) / (SS_detrended / (T - 2))); 0 where there is no peak, NaN if flat
        resid [n, T]   detrended - seasonal: where the series departs from its typical cycle (NaN where no peak)
        period [n]     P in steps (NaN where no peak)
        height [n]     the autocorrelation peak (0 where no peak, NaN if flat)"""
    n, T = y.shape
    t = np.arange(T) - (T - 1) / 2
    d = y - y.mean(1, keepdims=True)
    d = d - ((d * t).sum(1) / (t ** 2).sum())[:, None] * t
    height, period = acf_peak(d, min_lag)
    strength = np.where(np.isnan(height), np.nan, 0.0)
    resid = np.full((n, T), np.nan)
    for P in np.unique(period[np.isfinite(period)]).astype(int):
        r = np.flatnonzero(period == P)
        ph = np.arange(T) % P
        onehot = (ph[:, None] == np.arange(P)[None, :]).astype(np.float64)          # [T, P]
        tmpl = (d[r] @ onehot) / onehot.sum(0)                                      # typical cycle [len(r), P]
        res = d[r] - tmpl[:, ph]
        ss_d = (d[r] ** 2).sum(1)
        ss_r = (res ** 2).sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            strength[r] = np.clip(1 - (ss_r / max(T - P - 1, 1)) / (ss_d / (T - 2)), 0, 1)
        resid[r] = res
    return strength, resid, period, height


def dominant_amplitude(y, min_cycles=2):
    """Amplitude of the dominant oscillation of each series [n, T] (detrended, Hann taper; >= min_cycles cycles):
    2 |X_k| / sum(window), i.e. the sine amplitude in the signal's units."""
    T = y.shape[-1]
    X = np.fft.rfft(_detrend_hann(y), axis=-1)
    p = np.abs(X) ** 2
    p[..., :min_cycles] = -1
    k = p.argmax(-1)
    amp = 2 * np.abs(np.take_along_axis(X, k[..., None], -1)[..., 0]) / np.hanning(T).sum()
    return np.where(y.std(-1) < 1e-9, np.nan, amp)


def series_props(y, fs, bands, prefix='', min_lag=2, name_fs=None):
    """Whole-series properties of y [n, T] (one value per series). fs = samples per frequency unit (UCI HAR: 50, Hz;
    PEMS-SF: T, so frequencies are in cycles per day). name_fs = the dataset's settings.fs, for the band names."""
    n, T = y.shape
    t = np.arange(T) - (T - 1) / 2
    sd = y.std(1)
    sdn = np.where(sd < 1e-9, np.nan, sd)
    slope = (y * t).sum(1) / (t ** 2).sum()
    out = {'level': y.mean(1), 'spread': sd, 'p2p': y.max(1) - y.min(1), 'dom_amp': dominant_amplitude(y),
           'slope': slope, 'line_r2': np.clip(slope ** 2 * (t ** 2).sum() / (T * sdn ** 2), 0, 1),
           'roughness': np.diff(y, axis=1).std(1)}
    sp = spectral_props(y, fs, bands)
    for b in bands:
        out[band_name(b, fs if name_fs is None else name_fs)] = sp[b]
    out['dom_freq'] = sp['dom_freq']
    out['spec_entropy'] = sp['spec_entropy']
    # periodicity strength only: the period (lag of the peak) is NaN wherever there is no peak (82% of the fixture's
    # series), and MI on the few rows left is biased upwards enough to set the whole sample-level bar alone.
    # The period itself is measured by dom_freq.
    out['acf_peak'] = acf_peak(y, min_lag)[0]
    return out


def band_name(b, fs):
    lo, hi = b
    if fs < 1:                                              # PEMS-SF (settings.fs = 1/600 Hz): cycles per day
        return 'band_{}-{}cpd'.format(int(lo), int(hi))
    if lo == 0:
        return 'band_drift<{:g}Hz'.format(hi)
    return 'band_{:g}-{:g}Hz'.format(lo, hi)


def per_timestep_phase(y, fs=1.0):
    """Instantaneous phase of the dominant oscillation of each whole series [n, T] (detrended, Hann taper):
    phi(t) = 2 pi k t / T + phase_k. Returns (phase [n, T], dominant bin k [n])."""
    n, T = y.shape
    X = np.fft.rfft(_detrend_hann(y), axis=1)
    p = np.abs(X) ** 2
    p[:, 0] = 0
    k = p.argmax(1)
    ph = np.angle(X[np.arange(n), k])
    t = np.arange(T)[None, :]
    return np.mod(TWO_PI * k[:, None] * t / T + ph[:, None], TWO_PI), k


WINDOW_PROPS = {
    'short': ['level', 'spread', 'roughness', 'spike'],
    'medium': ['level', 'spread', 'p2p', 'roughness', 'slope', 'line_r2', 'curvature', 'step', 'spike', 'peak_pos'],
    'long': ['level', 'spread', 'p2p', 'roughness', 'slope', 'line_r2'],
}
PAST_PROPS = {0: ['level', 'spread', 'roughness', 'slope', 'spike'],
              1: ['level', 'spread', 'roughness', 'slope', 'line_r2', 'curvature', 'step']}
EDIT_FAMILY = {'value': 'level', 'deriv': 'slope', 'level': 'level', 'spread': 'spread', 'roughness': 'roughness',
               'slope': 'slope', 'line_r2': 'slope', 'curvature': 'curvature', 'step': 'step', 'spike': 'spike',
               'p2p': 'spread', 'seasonal_dev': 'level', 'cycle_dev': 'level'}

# The signal feature each property measures (the 'feature' column of the property list and of the label table).
FEATURE = {
    'value': 'level', 'level': 'level', 'rel_level': 'level',
    'spread': 'amplitude', 'p2p': 'amplitude', 'dom_amp': 'amplitude',
    'slope': 'trend', 'line_r2': 'trend', 'curvature': 'trend',
    'step': 'sharp transition', 'spike': 'sharp transition', 'deriv': 'sharp transition',
    'roughness': 'roughness', 'peak_pos': 'shape',
    'dom_freq': 'frequency',
    'spec_entropy': 'periodicity', 'acf_peak': 'periodicity',
    'phase': 'phase',
    'time_shift': 'phase shift', 'day_shift': 'phase shift', 'lag_vs_mean': 'phase shift', 'lag_vs_acc': 'phase shift',
    'seasonal_dev': 'seasonality', 'seasonal_strength': 'seasonality', 'seasonal_amp': 'seasonality',
    'cycle_dev': 'seasonality', 'cycle_strength': 'seasonality',
    'grav_pitch': 'orientation', 'grav_roll': 'orientation', 'dom_axis': 'orientation',
    'axis_corr_xy': 'axis coupling', 'axis_corr_xz': 'axis coupling', 'axis_corr_yz': 'axis coupling',
}


def feature_of(prop):
    prop = str(prop)
    if prop in FEATURE:                                       # classic ids first: classic runs stay unchanged
        return FEATURE[prop]
    try:
        import sae_standard
    except ImportError:                                       # classic notebooks may not copy sae_standard.py
        sae_standard = None
    if sae_standard is not None and sae_standard.is_standard(prop):
        return sae_standard.CATALOGUE[sae_standard.base_id(prop)][1]
    if prop.startswith('band_'):
        return 'frequency'
    return FEATURE.get(prop, 'other')


def window_half(settings, dataset, w):
    """Half-width (steps) of a centred window by name, or None (point, past, whole, series)."""
    if w in settings.windows.get(dataset, {}):
        return settings.windows[dataset][w]
    if w == 'spec':
        return (getattr(settings, 'spec_half', None) or {}).get(dataset)
    return None


def prop_name(prop, channel, window):
    return '{}[{},{}]'.format(prop, channel, window)


class PropSet:
    """Token-level properties of one split: values[name] = float32 [n_s, n_pos] (NaN = invalid), and meta
    (one row per property: prop, channel, window, kind, role, match, half, lo, hi, family, band)."""

    def __init__(self):
        self.values = {}
        self.meta_rows = []
        self.sample_values = {}                                 # whole-series, one value per sample
        self.sample_meta_rows = []
        self.channels = {}                                      # derived channel series [n, T] (float32)
        self.reference = None                                   # PEMS-SF: average day per channel [T] (label split)

    @property
    def meta(self):
        import pandas as pd
        return pd.DataFrame(self.meta_rows).set_index('name', drop=False)

    @property
    def sample_meta(self):
        import pandas as pd
        return pd.DataFrame(self.sample_meta_rows).set_index('name', drop=False)

    def add(self, name, arr, **meta):
        self.values[name] = np.asarray(arr, dtype=np.float32)
        meta.setdefault('family', EDIT_FAMILY.get(meta.get('prop'), 'none'))
        meta.setdefault('band', None)
        meta.setdefault('added', False)
        meta.setdefault('feature', feature_of(meta.get('prop')))
        self.meta_rows = [m for m in self.meta_rows if m['name'] != name] + [dict(name=name, **meta)]

    def add_sample(self, name, arr, **meta):
        self.sample_values[name] = np.asarray(arr, dtype=np.float64)
        meta.setdefault('added', False)
        meta.setdefault('feature', feature_of(meta.get('prop')))
        self.sample_meta_rows = [m for m in self.sample_meta_rows if m['name'] != name] + [dict(name=name, **meta)]

    def valid(self, name):
        return np.isfinite(self.values[name])


def window_table(site, settings):
    """Step 2: the windows of this site (length, duration, valid positions, use)."""
    import pandas as pd
    fs = settings.fs[site.dataset]
    rows = []
    T = site.T
    if site.kind == 'channel':
        use = 'one token = one whole channel: whole-series properties only'
        if getattr(settings, 'property_set', 'classic') == 'standard':
            import sae_standard as st
            use += ': ' + ', '.join(st.CATALOGUE[i][0] for i in st.WHOLE)
        return pd.DataFrame([dict(window='series', steps=T, valid='all channel tokens', use=use)])
    if site.kind == 'layer0':
        return pd.DataFrame([dict(window='point', steps=1, valid='all',
                                  use='block input sees only its own time step: value at the token + position')])
    use = {'short': 'value, derivative, spikes, edges; no frequency', 'medium': 'slope, steps, bumps, roughness',
           'long': 'token-level frequency (UCI HAR), long slopes' if site.dataset == 'UCIHAR' else 'long slopes'}
    for w, h in settings.windows[site.dataset].items():
        W = 2 * h + 1
        dur = '{:.2f} s'.format(W / fs) if fs >= 1 else '~{:.1f} h'.format(W / fs / 3600)
        rows.append(dict(window=w, steps=W, duration=dur, valid='{}-{}'.format(h, T - 1 - h),
                         n_valid=T - 2 * h, lowest_freq=('{:.2f} Hz'.format(2 * fs / W) if fs >= 1 else ''),
                         use=use[w]))
    hs = window_half(settings, site.dataset, 'spec')
    if hs and 2 * hs + 1 <= T:
        W = 2 * hs + 1
        rows.append(dict(window='spec', steps=W, duration='~{:.1f} h'.format(W / fs / 3600) if fs < 1 else
                         '{:.2f} s'.format(W / fs), valid='{}-{}'.format(hs, T - 1 - hs), n_valid=T - 2 * hs,
                         lowest_freq='{:.1f} cycles/day'.format(T / W) if fs < 1 else '',
                         use='token-level frequency bands, dominant frequency, spectral entropy'))
    if site.use_past:
        for L in settings.past_windows:
            rows.append(dict(window='past{}'.format(L), steps=L + 1, duration='', valid='{}-{}'.format(L, T - 1),
                             n_valid=T - L, lowest_freq='', use='GTN step tower (mask=True): past-only stretch'))
    rows.append(dict(window='whole', steps=T, duration='', valid='all', n_valid=T, lowest_freq=(
        '{:.2f} Hz'.format(2 * fs / T) if fs >= 1 else ''), use='sample-level properties only'))
    out = pd.DataFrame(rows)
    if getattr(settings, 'property_set', 'classic') == 'standard':
        import sae_standard as st
        names = lambda ids: ', '.join(st.CATALOGUE[i][0] for i in ids)          # noqa: E731
        spec = 'long' if site.dataset == 'UCIHAR' else 'spec'
        use = {'short': names(st.SHORT), 'medium': names(st.MEDIUM),
               'long': names(st.LONG + ([p for p in st.SPECTRAL if p not in st.LONG] if spec == 'long' else [])),
               'spec': names(st.SPECTRAL), 'whole': names(st.WHOLE) + ' (sample-level path)'}
        out['use'] = [use.get(w, names(st.PAST[0 if w == 'past{}'.format(settings.past_windows[0]) else 1])
                              if str(w).startswith('past') else u) for w, u in zip(out.window, out.use)]
        point = dict(window='point', steps=1, duration='', valid='all', n_valid=T, lowest_freq='',
                     use=names(st.POINT) + ', Phase of the dominant oscillation')
        out = pd.concat([pd.DataFrame([point]), out], ignore_index=True)
    return out


def average_day(ch):
    """PEMS-SF seasonal reference: the average day of every channel [T] (computed on the labeling split and reused
    for the checking split, like the sensor clusters)."""
    return {c: y.mean(0) for c, y in ch.items()}


def compute_properties(site, split, settings, clusters=None, chunk=2048, reference=None):
    """Step 6: all token-level and whole-series properties of one split, measured on x_raw only.
    reference: PEMS-SF average day per channel from the labeling split (None = compute it from this split)."""
    if getattr(settings, 'property_set', 'classic') == 'standard':
        import sae_standard
        return sae_standard.compute_standard(site, split, settings, clusters=clusters, reference=reference)
    ps = PropSet()
    ds = site.dataset
    fs = settings.fs[ds]
    x = split.x_raw
    n, T, C = x.shape
    if site.kind == 'channel':
        return _channel_tower_props(site, split, settings)
    names = settings.channels[ds]
    ch = derived_channels(ds, x, names, clusters)
    ps.channels = {k: v.astype(np.float32) for k, v in ch.items()}
    if ds == 'PEMS-SF':
        ps.reference = {c: np.asarray(r, np.float64) for c, r in (reference or average_day(ch)).items()}
    within_ok = ds == 'UCIHAR' and site.kind == 'time'
    wins = settings.windows[ds]
    min_lag = getattr(settings, 'acf_min_lag', 2)

    def add(prop, c, w, arr, kind='cont', role='rank', match=None, half=0, lo=0, hi=T - 1, **kw):
        if match is None:
            match = 'within' if within_ok and w in ('point', 'short', 'medium', 'past{}'.format(
                settings.past_windows[0]), 'past{}'.format(settings.past_windows[1])) else 'cross'
        ps.add(prop_name(prop, c, w), arr, prop=prop, channel=c, window=w, kind=kind, role=role, match=match,
               half=int(half), lo=int(lo), hi=int(hi), **kw)

    if site.kind == 'layer0':                                     # value at the token only
        for c, y in ch.items():
            add('value', c, 'point', y, match='cross', half=0)
        _sample_level(ps, ch, site, split, settings)
        return ps

    for c, y in ch.items():
        whole_mean = y.mean(1, keepdims=True)
        # point: value and derivative at the token
        add('value', c, 'point', y, half=1)
        d = np.full_like(y, np.nan)
        d[:, 1:-1] = (y[:, 2:] - y[:, :-2]) / 2
        add('deriv', c, 'point', d, half=1, lo=1, hi=T - 2)
        for w, h in wins.items():
            W = 2 * h + 1
            props = list(WINDOW_PROPS[w])
            res = {k: [] for k in props}
            for s in range(0, n, chunk):
                r = _window_basic(y[s:s + chunk], h, props)
                for k in props:
                    res[k].append(r[k])
            for k in props:
                arr = _place(np.concatenate(res[k]), T, h)
                add(k, c, w, arr, kind='cat' if k == 'peak_pos' else 'cont', half=math.ceil(W / 2), lo=h,
                    hi=T - 1 - h)
            lev = ps.values[prop_name('level', c, w)]
            add('rel_level', c, w, lev - whole_mean, role='aux', half=math.ceil(W / 2), lo=h, hi=T - 1 - h)
            if w == 'long' and ds == 'UCIHAR':
                acc = {b: [] for b in settings.long_bands_hz}
                acc['dom_freq'], acc['spec_entropy'] = [], []
                for s in range(0, n, chunk):
                    sp = spectral_props(_sw(y[s:s + chunk], W), fs, settings.long_bands_hz)
                    for k in acc:
                        acc[k].append(sp[k])
                for b in settings.long_bands_hz:
                    add(band_name(b, fs), c, w, _place(np.concatenate(acc[b]), T, h), half=math.ceil(W / 2), lo=h,
                        hi=T - 1 - h, family='band', band=list(b))
                for k in ('dom_freq', 'spec_entropy'):
                    add(k, c, w, _place(np.concatenate(acc[k]), T, h), half=math.ceil(W / 2), lo=h, hi=T - 1 - h)
            if w == 'long':                                   # periodicity: autocorrelation peak in the window
                pk = [acf_peak(_sw(y[s:s + chunk], W), min_lag)[0] for s in range(0, n, chunk)]
                add('acf_peak', c, w, _place(np.concatenate(pk), T, h), half=math.ceil(W / 2), lo=h, hi=T - 1 - h)
        # PEMS-SF token-level frequency: the 'spec' window (~12 h); the long window (~6 h) is too short for bands
        hs = window_half(settings, ds, 'spec')
        if ds == 'PEMS-SF' and hs and 2 * hs + 1 <= T:
            Ws = 2 * hs + 1
            bands = list(getattr(settings, 'pems_token_bands_cpd', []))
            sp = spectral_props(_sw(y, Ws), float(T), bands)                # fs = T steps per day -> cycles/day
            kw = dict(half=math.ceil(Ws / 2), lo=hs, hi=T - 1 - hs)
            for b in bands:                                   # no band edit for PEMS-SF (Step 12: transplant only)
                add(band_name(b, fs), c, 'spec', _place(sp[b], T, hs), family='none', band=list(b), **kw)
            for k in ('dom_freq', 'spec_entropy'):
                add(k, c, 'spec', _place(sp[k], T, hs), **kw)
        # PEMS-SF seasonality and phase shift against the average day (reference from the labeling split)
        if ds == 'PEMS-SF' and ps.reference is not None and c in ps.reference:
            ref = ps.reference[c][None, :]
            dev = y - ref
            add('seasonal_dev', c, 'point', dev, half=1)
            hm = wins['medium']
            add('seasonal_dev', c, 'medium', _place(_window_basic(dev, hm, ['level'])['level'], T, hm),
                half=math.ceil((2 * hm + 1) / 2), lo=hm, hi=T - 1 - hm)
            hl, L = wins['long'], int(getattr(settings, 'shift_max_lag', 6))
            if 2 * (hl + L) + 1 <= T:
                add('time_shift', c, 'long', _place(window_lag(y, ref, hl, L), T, hl + L),
                    half=math.ceil((2 * hl + 1) / 2) + L, lo=hl + L, hi=T - 1 - hl - L, family='none')
        if site.use_past:
            for i, L in enumerate(settings.past_windows):
                props = PAST_PROPS[i]
                r = _past_basic(y, L, props)
                for k in props:
                    add(k, c, 'past{}'.format(L), _place(r[k], T, L), half=math.ceil((L + 1) / 2), lo=L, hi=T - 1)
        # phase of the dominant oscillation (cross-sample matching only, k >= 2, never centred)
        ph, k = per_timestep_phase(y, fs)
        ph = ph.astype(np.float32)
        ph[k < 2] = np.nan
        add('phase', c, 'point', ph, kind='angle', match='cross', half=0, family='none')
        ps.channels[c + '_phase_k'] = np.repeat(k[:, None], T, 1).astype(np.float32)
        # UCI HAR seasonality: departure from the window's own typical gait cycle (only where there is a clear cycle;
        # without one the "typical cycle" is noise and the deviation would just repeat value[point])
        if ds == 'UCIHAR' and c in getattr(settings, 'cycle_channels', ()):
            _, resid, _, height = cycle_fold(y, min_lag)
            ok = height >= float(getattr(settings, 'cycle_min_acf', 0.2))
            add('cycle_dev', c, 'point', np.where(ok[:, None], resid, np.nan), half=1)
    if ds == 'UCIHAR':
        _cross_channel(ps, x, settings, add)
        # UCI HAR phase shift: does the rotation pattern (gyro_norm) come before or after the acceleration (acc_norm)?
        # Cross-sample matching: the lag is a small integer that is nearly constant within a walking window, so
        # within-sample ranks are mostly ties + noise (they raised the within bar ~60% on the fixture); what varies
        # is the lag between windows (people, activities).
        hm, L = wins['medium'], int(getattr(settings, 'uci_lag_max', 8))
        if 'acc_norm' in ch and 'gyro_norm' in ch and 2 * (hm + L) + 1 <= T:
            add('lag_vs_acc', 'gyro_norm', 'medium', _place(window_lag(ch['gyro_norm'], ch['acc_norm'], hm, L), T, hm + L),
                match='cross', half=math.ceil((2 * hm + 1) / 2) + L, lo=hm + L, hi=T - 1 - hm - L, family='none')
    if ds == 'PEMS-SF' and 'occ_mean' in ch:                  # phase shift between a sensor cluster and the network
        hl, L = wins['long'], int(getattr(settings, 'shift_max_lag', 6))
        if 2 * (hl + L) + 1 <= T:
            for c in [c for c in ch if c.startswith('cluster_')]:
                add('lag_vs_mean', c, 'long', _place(window_lag(ch[c], ch['occ_mean'], hl, L), T, hl + L),
                    half=math.ceil((2 * hl + 1) / 2) + L, lo=hl + L, hi=T - 1 - hl - L, family='none')
    _sample_level(ps, ch, site, split, settings)
    return ps


def _cross_channel(ps, x, settings, add):
    """UCI HAR cross-channel summaries on medium and long windows: gravity direction, dominant axis, axis corr."""
    x = x.astype(np.float64)
    T = x.shape[1]
    g = x[:, :, 6:9] - x[:, :, 0:3]
    pitch = np.arctan2(g[..., 0], np.sqrt(g[..., 1] ** 2 + g[..., 2] ** 2))
    roll = np.arctan2(g[..., 1], g[..., 2])
    b = x[:, :, 0:3]
    for w in ('medium', 'long'):
        h = settings.windows['UCIHAR'][w]
        W = 2 * h + 1
        kw = dict(half=math.ceil(W / 2), lo=h, hi=T - 1 - h, family='none')
        add('grav_pitch', 'gravity', w, _place(_sw(pitch, W).mean(-1), T, h), **kw)
        add('grav_roll', 'gravity', w, _place(_sw(roll, W).mean(-1), T, h), **kw)
        var = np.stack([_sw(b[..., a], W).var(-1) for a in range(3)], -1)
        add('dom_axis', 'body_acc', w, _place(var.argmax(-1).astype(np.float64), T, h), kind='cat', **kw)
        for (i, j), nm in (((0, 1), 'xy'), ((0, 2), 'xz'), ((1, 2), 'yz')):
            vi, vj = _sw(b[..., i], W), _sw(b[..., j], W)
            cov = ((vi - vi.mean(-1, keepdims=True)) * (vj - vj.mean(-1, keepdims=True))).mean(-1)
            den = np.sqrt(var[..., i] * var[..., j])
            add('axis_corr_' + nm, 'body_acc', w, _place(np.where(den > 1e-18, cov / np.maximum(den, 1e-30), np.nan),
                                                          T, h), **kw)


def _sample_level(ps, ch, site, split, settings):
    ds = site.dataset
    fs = settings.fs[ds]
    bands = settings.whole_bands_hz if ds == 'UCIHAR' else settings.pems_whole_bands_cps
    # PEMS-SF: one sample = one day of T steps, so fs = T samples per day gives frequencies in cycles per day
    # (before version 1.1 this was 1 / T, which put every band share at 0 and dom_freq at k / T)
    fs_b = fs if ds == 'UCIHAR' else float(site.T)
    min_lag = getattr(settings, 'acf_min_lag', 2)
    for c, y in ch.items():
        for k, v in series_props(y, fs_b, bands, min_lag=min_lag, name_fs=fs).items():
            note = 'under 2 cycles' if 'drift' in k else ''
            ps.add_sample(prop_name(k, c, 'whole'), v, prop=k, channel=c, window='whole', note=note)
        if ds == 'UCIHAR':
            ps.add_sample(prop_name('cycle_strength', c, 'whole'), cycle_fold(y, min_lag)[0], prop='cycle_strength',
                          channel=c, window='whole', note="share explained by the window's own typical cycle")
        if ds == 'PEMS-SF' and ps.reference is not None and c in ps.reference:
            ref = ps.reference[c]
            rc = ref - ref.mean()
            yc = y - y.mean(1, keepdims=True)
            ps.add_sample(prop_name('seasonal_strength', c, 'whole'), _rowcorr(y, ref[None, :]),
                          prop='seasonal_strength', channel=c, window='whole', note='corr with the average day')
            ps.add_sample(prop_name('seasonal_amp', c, 'whole'), (yc * rc).sum(1) / max(float((rc ** 2).sum()), 1e-18),
                          prop='seasonal_amp', channel=c, window='whole', note='daily cycle size vs the average day')
            ps.add_sample(prop_name('day_shift', c, 'whole'),
                          series_lag(y, ref, int(getattr(settings, 'day_shift_max_lag', 36))),
                          prop='day_shift', channel=c, window='whole', note='steps later than the average day')
    if ds == 'UCIHAR':
        if 'acc_norm' in ch and 'gyro_norm' in ch:
            ps.add_sample(prop_name('lag_vs_acc', 'gyro_norm', 'whole'),
                          series_lag(ch['gyro_norm'], ch['acc_norm'], int(getattr(settings, 'uci_lag_max', 8))),
                          prop='lag_vs_acc', channel='gyro_norm', window='whole', note='steps later than acc_norm')
        x = split.x_raw.astype(np.float64)
        g = x[:, :, 6:9] - x[:, :, 0:3]
        ps.add_sample(prop_name('grav_pitch', 'gravity', 'whole'),
                      np.arctan2(g[..., 0], np.sqrt(g[..., 1] ** 2 + g[..., 2] ** 2)).mean(1),
                      prop='grav_pitch', channel='gravity', window='whole', note='')
        ps.add_sample(prop_name('grav_roll', 'gravity', 'whole'), np.arctan2(g[..., 1], g[..., 2]).mean(1),
                      prop='grav_roll', channel='gravity', window='whole', note='')
        b = x[:, :, 0:3]
        var = b.var(1)
        ps.add_sample(prop_name('dom_axis', 'body_acc', 'whole'), var.argmax(1).astype(np.float64),
                      prop='dom_axis', channel='body_acc', window='whole', note='category')
        for (i, j), nm in (((0, 1), 'xy'), ((0, 2), 'xz'), ((1, 2), 'yz')):
            cov = ((b[..., i] - b[..., i].mean(1, keepdims=True)) * (b[..., j] - b[..., j].mean(1, keepdims=True))
                   ).mean(1)
            ps.add_sample(prop_name('axis_corr_' + nm, 'body_acc', 'whole'),
                          cov / np.sqrt(np.clip(var[:, i] * var[:, j], 1e-30, None)),
                          prop='axis_corr_' + nm, channel='body_acc', window='whole', note='')


def _channel_tower_props(site, split, settings):
    """GTN channel tower: token = one raw channel; properties = that channel's whole-series properties."""
    ps = PropSet()
    ds = site.dataset
    fs = settings.fs[ds]
    x = split.x_raw.astype(np.float64)
    n, T, C = x.shape
    y = x.transpose(0, 2, 1).reshape(n * C, T)                 # [n*C, T]
    bands = settings.whole_bands_hz if ds == 'UCIHAR' else settings.pems_whole_bands_cps
    fs_b = fs if ds == 'UCIHAR' else float(T)                # PEMS-SF: cycles per day (was 1 / T before 1.1)
    sp = series_props(y, fs_b, bands, min_lag=getattr(settings, 'acf_min_lag', 2), name_fs=fs)
    if ds == 'UCIHAR':                                         # seasonality of each raw channel series (gait cycle)
        sp['cycle_strength'] = cycle_fold(y, getattr(settings, 'acf_min_lag', 2))[0]
    for k, v in sp.items():
        arr = v.reshape(n, C)
        ps.add(prop_name(k, 'channel', 'series'), arr, prop=k, channel='channel', window='series', kind='cont',
               role='rank', match='cross', half=0, lo=0, hi=C - 1,
               family=(('band' if ds == 'UCIHAR' else 'none') if k.startswith('band_')   # PEMS-SF bands are in
                       else EDIT_FAMILY.get(k, 'none')),                                 # cycles/day: no band edit
               band=None)
    for k, v in sp.items():                                    # sample-level path rows are channel tokens too
        ps.add_sample(prop_name(k, 'channel', 'series'), v.reshape(n, C), prop=k, channel='channel', window='series',
                      note='per channel token')
    ps.channels = {}
    return ps
