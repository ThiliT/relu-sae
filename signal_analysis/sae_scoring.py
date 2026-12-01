"""
sae_scoring: scoring latents against signal properties (plan Steps 7, 10, 11).

Every score that ranks or decides is computed within matched groups:
    within-sample matching  (UCI HAR point / short / medium / past windows): centre pre-activation and property on the
                            sample's mean over the window's valid positions; off-tokens = other valid positions of the
                            same samples at least half a window from any on-token; null = circular shift
    cross-sample matching   (PEMS-SF, UCI HAR long window and phase, position-preferring and state latents, channel
                            tower): double centring (sample mean and position mean removed, overall mean added back);
                            off-tokens = same position in other samples of the same class (UCI HAR: same subject);
                            null = between-sample swap inside those groups

The bar for the best property is the 95th percentile of the run maxima over all properties (max-over-properties
rule); other properties pass via a Westfall-Young step-down on the same runs. Runs are pooled by firing rate x lag-1
autocorrelation of the pre-activation; one latent of the pool is drawn per run.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from sae_props import TWO_PI, log, window_half

LN2 = math.log(2.0)


# ======================================================================================================================
# basics
# ======================================================================================================================
def eq_bins(v, valid, K):
    """Equal-count bins 0..K-1 of v over the valid entries; K = excluded. uint8."""
    out = np.full(v.shape, K, np.uint8)
    x = v[valid]
    if x.size == 0:
        return out
    q = np.quantile(x, np.linspace(0, 1, K + 1)[1:-1])
    out[valid] = np.minimum(np.searchsorted(q, x, side='right'), K - 1)
    return out


def cat_bins(v, valid, K):
    out = np.full(v.shape, K, np.uint8)
    out[valid] = np.clip(v[valid], 0, K - 1).astype(np.uint8)
    return out


def angle_bins(v, valid, K):
    out = np.full(v.shape, K, np.uint8)
    out[valid] = (np.floor(np.mod(v[valid], TWO_PI) / TWO_PI * K).astype(np.int64) % K).astype(np.uint8)
    return out


def row_ranks(v, valid):
    """Within-row (within-sample) percentile ranks in (0, 1) over the valid entries, ties averaged; NaN elsewhere."""
    x = np.where(valid, v, np.inf).astype(np.float64)
    n, P = x.shape
    o = np.argsort(x, axis=1, kind='stable')
    xs = np.take_along_axis(x, o, 1)
    new = np.ones(xs.shape, bool)
    new[:, 1:] = xs[:, 1:] != xs[:, :-1]                     # a new run of equal values starts (row starts: True)
    run = np.cumsum(new.ravel()) - 1
    pos = np.tile(np.arange(1, P + 1, dtype=np.float64), n)
    avg = (np.bincount(run, weights=pos) / np.bincount(run))[run].reshape(n, P)
    r = np.empty_like(avg)
    np.put_along_axis(r, o, avg, 1)
    nv = valid.sum(1, keepdims=True)
    out = (r - 0.5) / np.maximum(nv, 1)
    return np.where(valid, out, np.nan)


def center(v, valid, mode, how='rank'):
    """Remove the sample (and, for cross-sample matching, the position) effect.
    how='rank' (default): within-sample percentile ranks (removes each sample's level AND spread), then for cross
        matching the position mean of those ranks is subtracted (rank double centring).
    how='mean' (the plan's literal rule): within = subtract the sample mean over valid entries; cross = double
        centring (sample mean and position mean removed, overall mean added back). Between-sample differences in
        spread survive mean centring and inflate MI under every null (see settings.centring)."""
    if how == 'rank':
        r = row_ranks(v, valid)
        if mode == 'within':
            return r - 0.5
        with np.errstate(invalid='ignore'), _quiet():
            cm = np.nanmean(r, axis=0, keepdims=True)
        return np.where(valid, r - cm, np.nan)
    vv = np.where(valid, v, np.nan).astype(np.float64)
    with np.errstate(invalid='ignore'), _quiet():
        rm = np.nanmean(vv, axis=1, keepdims=True)
        if mode == 'within':
            out = vv - rm
        else:
            cm = np.nanmean(vv, axis=0, keepdims=True)
            gm = np.nanmean(vv)
            out = vv - rm - cm + gm
    return np.where(valid, out, np.nan)


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter('ignore', RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def mi_np(t):
    """Mutual information (bits) of a 2-D count table."""
    t = np.asarray(t, dtype=np.float64)
    n = t.sum()
    if n <= 0:
        return np.nan
    p = t / n
    e = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / e[nz])).sum())


def mi_torch(c):
    """MI (bits) of count tables [..., K, K] (torch) -> [...]."""
    c = c.double()
    n = c.sum((-1, -2), keepdim=True).clamp_min(1e-12)
    p = c / n
    e = p.sum(-1, keepdim=True) * p.sum(-2, keepdim=True)
    t = torch.where(p > 0, p * torch.log(p / e.clamp_min(1e-300)), torch.zeros_like(p))
    return t.sum((-1, -2)) / LN2


def mi_batch_np(tables):
    """tables [B, K, K] -> [B] MI bits."""
    t = np.asarray(tables, dtype=np.float64)
    n = t.sum((1, 2), keepdims=True)
    p = t / np.clip(n, 1e-12, None)
    e = p.sum(2, keepdims=True) * p.sum(1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(p > 0, p * np.log2(p / np.clip(e, 1e-300, None)), 0.0)
    return r.sum((1, 2))


def rank_avg(x):
    from scipy.stats import rankdata
    return rankdata(x)


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    ra, rb = rank_avg(a[ok]), rank_avg(b[ok])
    ra -= ra.mean()
    rb -= rb.mean()
    d = math.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else np.nan


def dilate(on, half):
    """True where a position is within half-1 steps of an on-token of the same sample (not eligible as off)."""
    if half <= 1:
        return on.copy()
    from scipy.ndimage import maximum_filter1d
    return maximum_filter1d(on.astype(np.uint8), size=2 * half - 1, axis=1, mode='constant') > 0


def derangement_within(groups, rng, avoid=None):
    """A permutation of 0..n-1 that maps each item to another item of the same group (no fixed points where the
    group has >= 2 members). avoid: optional [n] chain ids + places -> never map to the neighbouring window."""
    n = len(groups)
    perm = np.arange(n)
    order = np.argsort(groups, kind='stable')
    g_sorted = groups[order]
    starts = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1]])
    ends = np.r_[starts[1:], n]
    for a, b in zip(starts, ends):
        idx = order[a:b]
        m = len(idx)
        if m < 2:
            continue
        for _ in range(20):
            sh = rng.permutation(m)
            # rotate a random permutation by one: a cyclic shift of a shuffled list has no fixed points
            tgt = np.empty(m, np.int64)
            tgt[sh] = sh[np.r_[1:m, 0]]
            cand = idx[tgt]
            if avoid is None:
                break
            chain, place = avoid
            bad = (chain[idx] == chain[cand]) & (np.abs(place[idx] - place[cand]) <= 1)
            if not bad.any() or m < 4:
                break
        perm[idx] = cand
    return perm


# ======================================================================================================================
# prepared properties (latent-independent work done once per split)
# ======================================================================================================================
class Prepared:
    """Centred bins and sort orders of every property, for both matching modes."""

    def __init__(self, ps, split, settings, names=None, modes=('within', 'cross'), with_orders=True):
        self.ps, self.split, self.settings = ps, split, settings
        self.meta = ps.meta
        self.K = settings.n_bins
        self.n, self.P = split.n, split.n_pos
        names = list(self.meta.index) if names is None else list(names)
        self.names = names
        self.rank_names = [n for n in names if self.meta.loc[n, 'role'] == 'rank']
        self.valid, self.bins, self.order, self.raw_bins = {}, {m: {} for m in modes}, {m: {} for m in modes}, {}
        self.modes = modes
        self.how = getattr(settings, 'centring', 'rank')
        g = split.group
        sizes = np.bincount(g)
        starts = np.cumsum(sizes) - sizes
        self.gs_slot = np.repeat(starts, sizes)
        self.ge_slot = np.repeat(starts + sizes, sizes)
        self.idx_dtype = np.int16 if max(self.n, self.P) < 32000 else np.int32
        t0 = time.time()
        for nm in names:
            self._prepare(nm, with_orders)
        self.seconds = time.time() - t0

    def _prepare(self, nm, with_orders=True):
        m = self.meta.loc[nm]
        v = self.ps.values[nm]
        ok = np.isfinite(v)
        self.valid[nm] = ok
        K = self.K
        if m['kind'] == 'cat':
            self.raw_bins[nm] = cat_bins(v, ok, K)
        elif m['kind'] == 'angle':
            self.raw_bins[nm] = angle_bins(v, ok, K)
        else:
            self.raw_bins[nm] = eq_bins(v, ok, K)
        for mode in self.modes:
            if mode == 'within' and m['match'] != 'within':
                continue
            if m['kind'] != 'cont':
                self.bins[mode][nm] = self.raw_bins[nm]
                continue
            c = center(v, ok, mode, self.how)
            self.bins[mode][nm] = eq_bins(c, ok, K)
            if not with_orders:
                continue
            vals = np.where(ok, c, np.inf)
            if mode == 'within':
                self.order[mode][nm] = np.argsort(vals, axis=1, kind='stable').astype(self.idx_dtype)
            else:
                o = np.argsort(vals, axis=0, kind='stable')
                go = np.argsort(self.split.group[o], axis=0, kind='stable')
                self.order[mode][nm] = np.take_along_axis(o, go, 0).T.astype(self.idx_dtype)   # [P, n]

    def add_property(self, nm):
        """Prepare a property added after the first pass (Step 10 'added')."""
        self.meta = self.ps.meta
        if nm not in self.names:
            self.names.append(nm)
            if self.meta.loc[nm, 'role'] == 'rank':
                self.rank_names.append(nm)
        self._prepare(nm)

    def centred(self, nm, mode):
        v = self.ps.values[nm]
        ok = self.valid[nm]
        if self.meta.loc[nm, 'kind'] != 'cont':
            return v
        return center(v, ok, mode, self.how)

    def window_mask(self, nm):
        m = self.meta.loc[nm]
        pm = np.zeros(self.P, bool)
        pm[int(m['lo']):int(m['hi']) + 1] = True
        return pm


def eff_match(meta_row, latent_mode):
    return 'cross' if latent_mode == 'cross' else meta_row['match']


# ======================================================================================================================
# one latent on one split
# ======================================================================================================================
class LatentData:
    """pre-activation [n, P] (float32), on-mask, ReLU value of one latent (or baseline direction) on one split."""

    def __init__(self, pre, thr=None, on=None, name=''):
        self.pre = np.asarray(pre, dtype=np.float32)
        self.value = np.maximum(self.pre, 0)
        self.on = (self.pre > thr) if on is None else on
        self.thr = thr
        self.name = name
        self._pre_bins = {}
        self._elig = {}

    def pre_bins(self, prep, lo, hi, mode, rows=None):
        key = (lo, hi, mode, None if rows is None else id(rows))
        if key not in self._pre_bins:
            valid = np.zeros(self.pre.shape, bool)
            valid[:, lo:hi + 1] = True
            if rows is not None:
                valid &= rows[:, None]
            c = center(self.pre, valid, mode, prep.how)
            self._pre_bins[key] = eq_bins(c, valid, prep.K)
        return self._pre_bins[key]

    def eligible_off(self, half, mode, valid):
        """Matched off-tokens. within: same samples, valid, >= half a window from any on-token; cross: valid & off."""
        if mode == 'cross':
            return valid & ~self.on
        key = half
        if key not in self._elig:
            self._elig[key] = ~dilate(self.on, half)
        return valid & self._elig[key]

    def is_state(self, half, settings):
        """State latent: in most on-samples fewer than min_eligible_off same-sample eligible off-tokens."""
        rows = self.on.any(1)
        if not rows.any():
            return False
        far = ~dilate(self.on, half)
        n_el = far[rows].sum(1)
        return float((n_el < settings.min_eligible_off).mean()) > settings.state_sample_share


# ======================================================================================================================
# MI over all properties for one latent, real and null (torch)
# ======================================================================================================================
class NullEngine:
    """Stacks property bins by (window range, matching) on the device; computes the MI of one latent with every
    property for the real data and for null runs (circular shift / between-sample swap), sharing offsets and partners
    across properties within a run."""

    def __init__(self, prep, settings, device, latent_mode):
        self.prep, self.settings, self.device = prep, settings, device
        self.mode = latent_mode
        self.K, self.B = prep.K, prep.K + 1
        meta = prep.meta
        self.names = [n for n in prep.rank_names if self._has(n)]
        self.groups = {}                                     # (lo, hi, match) -> list of names
        for nm in self.names:
            m = meta.loc[nm]
            key = (int(m['lo']), int(m['hi']), eff_match(m, latent_mode))
            self.groups.setdefault(key, []).append(nm)
        self.col = {nm: i for i, nm in enumerate(self.names)}
        self.stack = {}
        for key, nms in self.groups.items():
            mode = key[2]
            self.stack[key] = torch.from_numpy(np.stack([prep.bins[mode][nm] for nm in nms])).to(device)
        within = [k for k in self.groups if k[2] == 'within']
        if within:
            hmax = max(int(meta.loc[nm, 'half']) for k in within for nm in self.groups[k])
            lmin = min(k[1] - k[0] + 1 for k in within)
            self.off_lo, self.off_hi = hmax, max(hmax, lmin - hmax)
        else:
            self.off_lo = self.off_hi = 0
        self.rows = torch.arange(prep.n, device=device)

    def _has(self, nm):
        m = self.prep.meta.loc[nm]
        return nm in self.prep.bins[eff_match(m, self.mode)]

    def _mi_group(self, key, preb, offsets=None, perm=None, rows_mask=None):
        lo, hi, match = key
        Bt = self.stack[key]                                  # [p, n, P] uint8
        B = self.B
        if match == 'within' and offsets is not None:
            L = hi - lo + 1
            ar = torch.arange(L, device=self.device)
            idx = lo + (ar[None, :] + offsets[:, None]) % L
            sh = Bt[:, self.rows[:, None], idx]               # [p, n, L]
            pre = preb[:, lo:hi + 1]
        elif match == 'cross' and perm is not None:
            sh = Bt[:, perm]
            pre = preb
        else:
            sh = Bt if match == 'cross' else Bt[:, :, lo:hi + 1]
            pre = preb if match == 'cross' else preb[:, lo:hi + 1]
        if rows_mask is not None:
            sh = sh[:, rows_mask]
            pre = pre[rows_mask]
        p = sh.shape[0]
        code = pre.long().unsqueeze(0) * B + sh.long()
        code = code + (torch.arange(p, device=self.device) * B * B).view(p, *([1] * (code.dim() - 1)))
        cnt = torch.bincount(code.reshape(-1), minlength=p * B * B).view(p, B, B)[:, :self.K, :self.K]
        return mi_torch(cnt)

    def pre_tensors(self, ld, rows=None):
        out = {}
        for key in self.groups:
            lo, hi, match = key
            out[key] = torch.from_numpy(ld.pre_bins(self.prep, lo, hi, match, rows)).to(self.device)
        return out

    @torch.no_grad()
    def mi_real(self, ld, pre_t=None, rows_mask=None):
        pre_t = pre_t or self.pre_tensors(ld)
        out = np.zeros(len(self.names))
        rm = None if rows_mask is None else torch.from_numpy(rows_mask).to(self.device)
        for key, nms in self.groups.items():
            v = self._mi_group(key, pre_t[key], rows_mask=rm).cpu().numpy()
            for nm, x in zip(nms, v):
                out[self.col[nm]] = x
        return out

    def _draw(self, rng):
        off = torch.from_numpy(rng.integers(self.off_lo, self.off_hi + 1, size=self.prep.n)).to(self.device)
        perm = torch.from_numpy(derangement_within(self.prep.split.group, rng)).to(self.device)
        return off, perm

    @torch.no_grad()
    def mi_null(self, ld, n_runs, rng, pre_t=None):
        """[n_runs, n_props] null MI. Offsets: one per sample per run in [hmax, Lmin - hmax], shared by all
        shift-null properties; partners: one within-group derangement per run, shared by all swap-null ones."""
        pre_t = pre_t or self.pre_tensors(ld)
        M = np.zeros((n_runs, len(self.names)))
        for r in range(n_runs):
            off, perm = self._draw(rng)
            for key, nms in self.groups.items():
                v = self._mi_group(key, pre_t[key], offsets=off, perm=perm).cpu().numpy()
                for nm, x in zip(nms, v):
                    M[r, self.col[nm]] = x
        return M

    @torch.no_grad()
    def mi_null_single(self, ld, nm, n_runs, rng, pre_t=None, rows_mask=None, pos_mask=None):
        """Null MI of one property only (single-property bar: checking split, Step 11 rescoring)."""
        pre_t = pre_t or self.pre_tensors(ld)
        key = [k for k, v in self.groups.items() if nm in v][0]
        full = self.stack[key]
        i = self.groups[key].index(nm)
        self.stack[key] = full[i:i + 1]
        pre_k = pre_t[key]
        if pos_mask is not None:                      # score only these positions (pre-activation side excluded)
            pre_k = torch.where(torch.from_numpy(pos_mask).to(self.device)[None, :], pre_k,
                                torch.full_like(pre_k, self.K))
        rm = None if rows_mask is None else torch.from_numpy(rows_mask).to(self.device)
        try:
            real = float(self._mi_group(key, pre_k, rows_mask=rm)[0])
            out = np.zeros(n_runs)
            for r in range(n_runs):
                off, perm = self._draw(rng)
                out[r] = float(self._mi_group(key, pre_k, offsets=off, perm=perm, rows_mask=rm)[0])
        finally:
            self.stack[key] = full
        return real, out


# ======================================================================================================================
# matched AUROC, best-bin AUROC, per-sample tables (numpy)
# ======================================================================================================================
def matched_auroc(prep, ld, nm, mode, latent_mode=None):
    """Matched AUROC P(on-token's centred property > matched off-token's), with per-sample U and pair counts
    (for unit bootstraps). Ties are not split (continuous properties)."""
    m = prep.meta.loc[nm]
    if m['kind'] != 'cont' or nm not in prep.order[mode]:
        return np.nan, None, None
    ok = prep.valid[nm]
    on = ld.on & ok
    el = ld.eligible_off(int(m['half']), mode, ok)
    o = prep.order[mode][nm].astype(np.int64)
    if mode == 'within':
        on_s = np.take_along_axis(on, o, 1)
        el_s = np.take_along_axis(el, o, 1).astype(np.int64)
        cs = np.cumsum(el_s, 1)
        U = ((cs - el_s) * on_s).sum(1).astype(np.float64)
        Pp = on_s.sum(1).astype(np.float64) * el_s.sum(1)
    else:
        onT, elT = on.T, el.T
        on_s = np.take_along_axis(onT, o, 1)
        el_s = np.take_along_axis(elT, o, 1).astype(np.int64)
        cs = np.cumsum(el_s, 1)
        before = cs - el_s
        gs, ge = prep.gs_slot, prep.ge_slot
        u_slot = (before - before[:, gs]) * on_s
        tot = cs[:, ge - 1] - before[:, gs]
        p_slot = tot * on_s
        U = np.bincount(o.ravel(), weights=u_slot.ravel(), minlength=prep.n)
        Pp = np.bincount(o.ravel(), weights=p_slot.ravel(), minlength=prep.n)
    tp = Pp.sum()
    return (float(U.sum() / tp) if tp > 0 else np.nan), U, Pp


def per_sample_tables(prep, ld, nm, mode, pos_mask=None):
    """Per-sample joint count tables [n, K, K] of (centred pre bin, centred property bin)."""
    m = prep.meta.loc[nm]
    K, B = prep.K, prep.K + 1
    pb = ld.pre_bins(prep, int(m['lo']), int(m['hi']), mode)
    qb = prep.bins[mode][nm]
    if pos_mask is not None:
        pb = np.where(pos_mask[None, :], pb, K)
    code = (np.arange(prep.n)[:, None] * B * B + pb.astype(np.int64) * B + qb.astype(np.int64)).ravel()
    t = np.bincount(code, minlength=prep.n * B * B).reshape(prep.n, B, B)[:, :K, :K]
    return t


def best_bin_auroc(prep, ld, nm, mode):
    m = prep.meta.loc[nm]
    ok = prep.valid[nm]
    qb = prep.bins[mode][nm]
    on = ld.on & ok
    el = ld.eligible_off(int(m['half']), mode, ok)
    K = prep.K
    a = np.bincount(qb[on], minlength=K + 1)[:K].astype(float)
    b = np.bincount(qb[el], minlength=K + 1)[:K].astype(float)
    if a.sum() == 0 or b.sum() == 0:
        return np.nan, -1, a, b
    auc = 0.5 + 0.5 * (a / a.sum() - b / b.sum())
    j = int(np.argmax(auc))
    return float(auc[j]), j, a, b


def strength_per_bin(prep, ld, nm, mode):
    """Firing rate and mean on-value per property bin (all valid tokens); Spearman of strength vs bin."""
    ok = prep.valid[nm]
    qb = prep.bins[mode][nm]
    K = prep.K
    tok = np.bincount(qb[ok], minlength=K + 1)[:K].astype(float)
    onm = ld.on & ok
    n_on = np.bincount(qb[onm], minlength=K + 1)[:K].astype(float)
    s_on = np.bincount(qb[onm], weights=ld.value[onm], minlength=K + 1)[:K]
    fr = np.where(tok > 0, n_on / np.maximum(tok, 1), np.nan)
    st = np.where(n_on > 0, s_on / np.maximum(n_on, 1), np.nan)
    good = n_on >= 5
    rho = np.nan
    if good.sum() >= 3:
        from scipy.stats import spearmanr
        rho = float(spearmanr(np.arange(K)[good], st[good]).correlation)
    return fr, st, rho, n_on


def bin_edges(prep, nm, mode):
    """Property values at the bin edges (centred units) for labels."""
    m = prep.meta.loc[nm]
    if m['kind'] == 'cat':
        return None
    if m['kind'] == 'angle':
        return np.linspace(0, TWO_PI, prep.K + 1)
    c = prep.centred(nm, mode)
    x = c[np.isfinite(c)]
    return np.quantile(x, np.linspace(0, 1, prep.K + 1)) if x.size else None


def all_token_mi(prep, ld, nm):
    """MI without matching or centring (raw pre bins x raw property bins over the window's valid tokens)."""
    m = prep.meta.loc[nm]
    K, B = prep.K, prep.K + 1
    key = ('raw', int(m['lo']), int(m['hi']))
    if key not in ld._pre_bins:
        valid = np.zeros(ld.pre.shape, bool)
        valid[:, int(m['lo']):int(m['hi']) + 1] = True
        ld._pre_bins[key] = eq_bins(ld.pre, valid, K)
    pb = ld._pre_bins[key]
    code = pb.astype(np.int64).ravel() * B + prep.raw_bins[nm].astype(np.int64).ravel()
    return mi_np(np.bincount(code, minlength=B * B).reshape(B, B)[:K, :K])


def random_off_auroc(prep, ld, nm, settings, rng):
    m = prep.meta.loc[nm]
    if m['kind'] != 'cont':
        return np.nan
    v = prep.ps.values[nm]
    ok = prep.valid[nm]
    a = v[ld.on & ok]
    pool = np.flatnonzero((ok & ~ld.on).ravel())
    if a.size == 0 or pool.size == 0:
        return np.nan
    k = min(settings.max_random_off, settings.random_off_mult * a.size, pool.size)
    b = np.sort(v.ravel()[rng.choice(pool, k, replace=False)])
    less = np.searchsorted(b, a, side='left')
    eq = np.searchsorted(b, a, side='right') - less
    return float((less + 0.5 * eq).sum() / (a.size * b.size))


def unit_bootstrap(split, n_boot, rng):
    """[n_boot, n_samples] sample weights from resampling whole units."""
    W = rng.multinomial(split.n_units, np.full(split.n_units, 1.0 / split.n_units), size=n_boot).astype(np.float64)
    return W[:, split.unit_idx]


def boot_ci(prep, ld, nm, mode, w, tables=None, U=None, Pp=None):
    if tables is None:
        tables = per_sample_tables(prep, ld, nm, mode)
    tf = tables.reshape(prep.n, -1).astype(np.float64)
    T = (w @ tf).reshape(len(w), prep.K, prep.K)
    mi = mi_batch_np(T)
    out = dict(mi_lo=float(np.percentile(mi, 2.5)), mi_hi=float(np.percentile(mi, 97.5)))
    if U is not None and Pp is not None:
        with np.errstate(invalid='ignore', divide='ignore'):
            a = (w @ U) / (w @ Pp)
        a = a[np.isfinite(a)]
        if a.size:
            out.update(auroc_lo=float(np.percentile(a, 2.5)), auroc_hi=float(np.percentile(a, 97.5)))
    return out, mi


# ======================================================================================================================
# Step 7 driver for a set of latents
# ======================================================================================================================
def latent_mode(site, summary_row, ld, settings, med_half):
    """within (UCI HAR time tokens) unless position-preferring or a state latent; cross otherwise."""
    if site.dataset != 'UCIHAR' or site.kind != 'time':
        return 'cross', 'dataset/site uses cross-sample matching'
    if bool(summary_row['pos_flag']):
        return 'cross', 'position-preferring'
    if ld.is_state(med_half, settings):
        return 'cross', 'state latent (< {} eligible off-tokens per sample)'.format(settings.min_eligible_off)
    return 'within', ''


def assign_pools(df, settings, rng):
    """Pools: per matching mode, firing-rate quantile bins x lag-1 autocorrelation bins; small pools merged."""
    pools = {}
    pool_of = {}
    for mode, g in df.groupby('mode'):
        fr = g.firing_rate.values
        ac = np.nan_to_num(g.ac1.values)
        nf = min(settings.fr_pool_bins, max(1, len(g) // max(settings.min_pool_size, 1)))
        fe = np.quantile(fr, np.linspace(0, 1, nf + 1)[1:-1]) if nf > 1 else []
        fb = np.searchsorted(fe, fr, side='right')
        na = settings.ac_pool_bins
        ab = np.zeros(len(g), int)
        for b in range(nf):
            sel = fb == b
            if na > 1 and sel.sum() >= na * settings.min_pool_size:
                e = np.quantile(ac[sel], np.linspace(0, 1, na + 1)[1:-1])
                ab[sel] = np.searchsorted(e, ac[sel], side='right')
        for lat, b1, b2 in zip(g.latent.values, fb, ab):
            pools.setdefault((mode, int(b1), int(b2)), []).append(int(lat))
    for key, mem in pools.items():
        for j in mem:
            pool_of[j] = key
    return pools, pool_of


def step_down(real, M, names_rank, q):
    """Westfall-Young step-down: property ranked j passes if its MI beats the q-quantile of the run maxima over the
    properties ranked j and below, and every higher one passed. Returns (thresholds, passed) in ranking order."""
    order = np.argsort(-real)
    Mo = M[:, order]
    succ = np.maximum.accumulate(Mo[:, ::-1], axis=1)[:, ::-1]        # max over properties ranked j and below
    thr = np.quantile(succ, q, axis=0)
    ok = real[order] > thr
    passed = np.cumprod(ok).astype(bool)
    return order, thr, passed


def direction_text(m, auroc, best_bin, edges, site=None, settings=None):
    """Human direction of a token label: rising / falling for slopes, high / low otherwise, or the preferred bin."""
    prop = m['prop']
    if m['kind'] == 'cat':
        names = {'peak_pos': ['start', 'middle', 'end'], 'dom_axis': ['x', 'y', 'z']}.get(prop)
        if best_bin is not None and best_bin >= 0 and names and best_bin < len(names):
            return '{} = {}'.format(prop, names[best_bin])
        return 'category {}'.format(best_bin)
    if m['kind'] == 'angle':
        if best_bin is None or best_bin < 0:
            return 'phase'
        return 'phase {:.0f}-{:.0f} deg'.format(360 * best_bin / 10, 360 * (best_bin + 1) / 10)
    if auroc is not None and np.isfinite(auroc) and abs(auroc - 0.5) >= 0.15:
        hi = auroc > 0.5
        if prop in ('slope', 'deriv', 'step'):
            return 'rising' if hi else 'falling'
        if prop == 'time_shift':
            return 'later than the average day' if hi else 'earlier than the average day'
        if prop == 'lag_vs_mean':
            return 'later than occ_mean' if hi else 'earlier than occ_mean'
        if prop == 'seasonal_dev':
            return 'above the average day' if hi else 'below the average day'
        if prop == 'lag_vs_acc':
            return 'gyro_norm later than acc_norm' if hi else 'gyro_norm earlier than acc_norm'
        if prop == 'cycle_dev':
            return 'above its typical gait cycle' if hi else 'below its typical gait cycle'
        if prop == 'curvature':
            return 'convex (valley)' if hi else 'concave (peak)'
        return 'high' if hi else 'low'
    if best_bin is not None and best_bin >= 0 and edges is not None and len(edges) > best_bin + 1:
        return 'in range [{:.3g}, {:.3g}] (bin {} of 10, centred)'.format(edges[best_bin], edges[best_bin + 1],
                                                                         best_bin + 1)
    return 'non-monotone'


def window_text(site, settings, w):
    fs = settings.fs[site.dataset]
    h = window_half(settings, site.dataset, w)
    if h is not None:
        W = 2 * h + 1
        dur = '{:.2f} s'.format(W / fs) if fs >= 1 else '~{:.0f} h'.format(W * 10 / 60)
        return 'over {} steps ({})'.format(W, dur)
    if w.startswith('past'):
        return 'over the past {} steps'.format(int(w[4:]) + 1)
    if w == 'point':
        return 'at the token'
    if w in ('whole', 'series'):
        return 'over the whole series'
    return w


def label_text(site, settings, m, direction):
    prop = m['prop'].replace('_', ' ')
    return '{} of {} {}, {}'.format(prop, m['channel'], window_text(site, settings, m['window']), direction)


# ======================================================================================================================
# sample-level path
# ======================================================================================================================
def within_group_ranks(y, groups):
    """Percentile ranks (0-1) of y inside each group (ties averaged); NaN stays NaN."""
    from scipy.stats import rankdata
    out = np.full(len(y), np.nan)
    for g in np.unique(groups):
        sel = (groups == g) & np.isfinite(y)
        k = sel.sum()
        if k >= 2:
            out[sel] = (rankdata(y[sel]) - 0.5) / k
        elif k == 1:
            out[sel] = 0.5
    return out


def _corr_cols(a, B):
    """Pearson of vector a with each column of B (NaN-aware: rows with NaN in a column ignored)."""
    out = np.full(B.shape[1], np.nan)
    for j in range(B.shape[1]):
        ok = np.isfinite(a) & np.isfinite(B[:, j])
        if ok.sum() < 5:
            continue
        x, y = a[ok] - a[ok].mean(), B[ok, j] - B[ok, j].mean()
        d = math.sqrt((x ** 2).sum() * (y ** 2).sum())
        out[j] = (x * y).sum() / d if d > 0 else np.nan
    return out


def _mi_rank_cols(a, B, K):
    out = np.full(B.shape[1], np.nan)
    ab = np.minimum((a * K).astype(np.int64), K - 1)
    for j in range(B.shape[1]):
        ok = np.isfinite(a) & np.isfinite(B[:, j])
        if ok.sum() < 5:
            continue
        bb = np.minimum((B[ok, j] * K).astype(np.int64), K - 1)
        out[j] = mi_np(np.bincount(ab[ok] * K + bb, minlength=K * K).reshape(K, K))
    return out


class SampleLevel:
    """Rows = samples (time tokens) or channel tokens (channel tower). Latent summary per row (mean pre-activation,
    on-fraction) vs whole-series properties, after ranking within class (and channel)."""

    def __init__(self, site, split, ps, settings):
        self.site, self.split, self.ps, self.settings = site, split, ps, settings
        sm = ps.sample_meta
        self.names = list(sm.index)
        n = split.n
        if site.kind == 'channel':
            C = site.C
            self.rows_sample = np.repeat(np.arange(n), C)
            self.rows_pos = np.tile(np.arange(C), n)
            self.groups = split.y[self.rows_sample] * 100000 + self.rows_pos
        else:
            self.rows_sample = np.arange(n)
            self.rows_pos = np.zeros(n, np.int64)
            self.groups = split.y.copy()
        X = np.stack([np.asarray(ps.sample_values[nm], dtype=np.float64).reshape(-1) for nm in self.names], 1)
        self.X_raw = X
        self.Xr = np.stack([within_group_ranks(X[:, j], self.groups) for j in range(X.shape[1])], 1)
        self.shuffle_groups = (split.y * 100000 + (split.unit if site.dataset == 'UCIHAR' else 0))
        self.avoid = (split.chain, split.chain_place) if site.dataset == 'UCIHAR' else None

    def latent_rows(self, ld):
        if self.site.kind == 'channel':
            return ld.pre.reshape(-1).astype(np.float64), ld.on.reshape(-1).astype(np.float64)
        return ld.pre.mean(1).astype(np.float64), ld.on.mean(1).astype(np.float64)

    def scores(self, ld, Xr=None):
        Xr = self.Xr if Xr is None else Xr
        y1, y2 = self.latent_rows(ld)
        r1, r2 = within_group_ranks(y1, self.groups), within_group_ranks(y2, self.groups)
        K = self.settings.n_bins
        return dict(spearman_pre=_corr_cols(r1, Xr), spearman_on=_corr_cols(r2, Xr), mi_pre=_mi_rank_cols(r1, Xr, K),
                    r1=r1, r2=r2)

    def shuffled(self, rng):
        perm = derangement_within(self.shuffle_groups, rng, self.avoid)
        if self.site.kind == 'channel':
            C = self.site.C
            idx = (perm[:, None] * C + np.arange(C)[None, :]).reshape(-1)
            return self.Xr[idx]
        return self.Xr[perm]

    def null(self, ld, n_runs, rng):
        Ms, Mi = np.zeros((n_runs, len(self.names))), np.zeros((n_runs, len(self.names)))
        y1, _ = self.latent_rows(ld)
        r1 = within_group_ranks(y1, self.groups)
        K = self.settings.n_bins
        for r in range(n_runs):
            Xs = self.shuffled(rng)
            Ms[r] = np.abs(_corr_cols(r1, Xs))
            Mi[r] = _mi_rank_cols(r1, Xs, K)
        return Ms, Mi

    def boot_spearman(self, ld, j, w_units, rng, n_boot):
        y1, _ = self.latent_rows(ld)
        r1 = within_group_ranks(y1, self.groups)
        x = self.Xr[:, j]
        units = self.split.unit_idx[self.rows_sample]
        ok = np.isfinite(r1) & np.isfinite(x)
        out = []
        for _ in range(n_boot):
            W = rng.multinomial(self.split.n_units, np.full(self.split.n_units, 1.0 / self.split.n_units))
            w = W[units].astype(float) * ok
            if w.sum() < 5:
                continue
            xm, ym = np.average(x[ok], weights=w[ok]), np.average(r1[ok], weights=w[ok])
            c = np.average((x[ok] - xm) * (r1[ok] - ym), weights=w[ok])
            d = math.sqrt(np.average((x[ok] - xm) ** 2, weights=w[ok]) * np.average((r1[ok] - ym) ** 2, weights=w[ok]))
            out.append(c / d if d > 0 else np.nan)
        out = np.asarray(out)
        out = out[np.isfinite(out)]
        return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out.size else (np.nan, np.nan)


def confidence_sample(row, s):
    sp = abs(row.get('spearman', np.nan))
    above = bool(row.get('above_bar', False))
    chk = row.get('check_ok')
    plots = row.get('plots_agree')
    if not above or not np.isfinite(sp) or sp < s.spearman_partial or row.get('tied', False):
        return 'unclear'
    weak = 0
    if sp < s.spearman_clear:
        weak += 1
    if chk is False:
        weak += 2
    if plots is False:
        weak += 1
    if weak == 0 and chk is True:
        return 'clear' if plots is True else 'clear (pending plots)'
    if weak <= 1:
        return 'partial' if plots is not None else 'partial (pending plots)'
    return 'unclear'


# ======================================================================================================================
# TST-PEMS layer 0: exact decomposition
# ======================================================================================================================
def layer0_decomposition(site, split, sw, latents, weights=None):
    """The block input is affine in the input: act(t) = W_p x_t + c_t (c_t = b_p + PE_t). With ReLU SAE
    pre_i(t) = s (W_p x_t + c_t) . w_i + b_enc_i = x_t . v_i + p_i(t), v_i = s W_p^T w_i.
    weights = dict(W_p [d, F], c [T, d]) from the checkpoint; otherwise fitted by least squares on the labeling
    split (within-position demeaned). Returns dict with v [L, F], p [L, T], var split and reproduction check.
    With a centring SAE the map stays affine: C(W_p x + c) = W_p x' + c', with x' = x minus its mean over the
    sample's time steps when the sample mean is removed (else x' = x) and c' = C applied to c, so the same split
    holds with x -> x' and c -> c'."""
    x = site.model_input(split.x_raw).astype(np.float64)               # standardized [n, T, F]
    acts = site.load_acts(split.samples, cache_key=split.name).astype(np.float64)   # [n, T, d]
    n, T, F = x.shape
    d = acts.shape[-1]
    source = 'checkpoint'
    if weights is None:
        source = 'least squares on the labeling split'
        xm, am = x.mean(0), acts.mean(0)
        Xc = (x - xm).reshape(-1, F)
        Ac = (acts - am).reshape(-1, d)
        W = np.linalg.lstsq(Xc, Ac, rcond=None)[0].T                   # [d, F]
        c = am - xm @ W.T                                             # [T, d]
    else:
        W, c = np.asarray(weights['W_p'], np.float64), np.asarray(weights['c'], np.float64)
    rec = x @ W.T + c[None]
    rel = float(np.sqrt(((rec - acts) ** 2).mean() / max((acts ** 2).mean(), 1e-30)))
    cen = getattr(sw, 'centering', None)
    if cen is not None:
        if cen.window:
            x = x - x.mean(1, keepdims=True)
        c = cen.apply(c[None].astype(np.float32)).astype(np.float64)[0] if not cen.window else \
            (c - c.mean(0, keepdims=True) - (cen.offset(c) if cen.token else 0))
        acts = cen.apply(acts.astype(np.float32)).astype(np.float64)
    w = sw.W_enc[:, torch.as_tensor(latents, device=sw.device)].double().cpu().numpy()   # [d, L]
    b = sw.b_enc[torch.as_tensor(latents, device=sw.device)].double().cpu().numpy()
    s = sw.scale
    v = s * (W.T @ w).T                                               # [L, F]
    p = s * (c @ w).T + b[:, None]                                     # [L, T]
    sens = np.einsum('ntf,lf->lnt', x, v)                             # [L, n, T]
    pre_dec = sens + p[:, None, :]
    pre_true = s * np.einsum('ntd,dl->lnt', acts, w) + b[:, None, None]
    err = float(np.abs(pre_dec - pre_true).max())
    scale_ = float(np.abs(pre_true).max())
    var_s = sens.reshape(len(latents), -1).var(1)
    pos = np.broadcast_to(p[:, None, :], sens.shape).reshape(len(latents), -1)
    var_p = pos.var(1)
    cov = ((sens.reshape(len(latents), -1) - sens.reshape(len(latents), -1).mean(1, keepdims=True)) *
           (pos - pos.mean(1, keepdims=True))).mean(1)
    return dict(source=source, v=v, p=p, var_sensor=var_s, var_pos=var_p, cov2=2 * cov, act_rel_err=rel,
                pre_max_abs_err=err, pre_max_abs=scale_, latents=list(latents))


# ======================================================================================================================
# Step 11: multivariate check (conditional logistic regression, Breslow, 5-fold by unit)
# ======================================================================================================================
def _clogit_fit(X, y, strata, l2=1e-2, iters=60):
    Xt = torch.from_numpy(X).double()
    yt = torch.from_numpy(y.astype(np.float64))
    st = torch.from_numpy(strata.astype(np.int64))
    S = int(strata.max()) + 1
    n_case = torch.bincount(st, weights=yt, minlength=S)
    beta = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([beta], max_iter=iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        eta = Xt @ beta
        mx = torch.zeros(S, dtype=torch.float64).scatter_reduce(0, st, eta.detach(), 'amax', include_self=False)
        lse = torch.log(torch.zeros(S, dtype=torch.float64).index_add(0, st, torch.exp(eta - mx[st]))) + mx
        ll = (yt * eta).sum() - (n_case * lse).sum()
        loss = -ll / max(float(yt.sum()), 1.0) + l2 * beta.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return beta.detach().numpy()


def _strat_auc(score, y, strata):
    """Held-out matched AUROC: pairs (on, off) inside the same stratum."""
    order = np.lexsort((score, strata))
    s, yy, st = score[order], y[order], strata[order]
    U = P = 0.0
    starts = np.flatnonzero(np.r_[True, st[1:] != st[:-1]])
    ends = np.r_[starts[1:], len(st)]
    for a, b in zip(starts, ends):
        yb = yy[a:b]
        n1 = yb.sum()
        n0 = len(yb) - n1
        if n1 == 0 or n0 == 0:
            continue
        from scipy.stats import rankdata
        r = rankdata(s[a:b])
        U += r[yb == 1].sum() - n1 * (n1 + 1) / 2
        P += n1 * n0
    return U / P if P > 0 else np.nan


def multivariate_check(prep, ld, best, latent_mode, split, settings, rng, extra=None, max_rows=60000):
    """Unique contribution of the best property (and its whole-series version, runner-up and family group) =
    drop in held-out matched AUROC when it is removed. Returns (table of contributions, full AUROC)."""
    import pandas as pd
    meta = prep.meta
    mb = meta.loc[best]
    mode = eff_match(mb, latent_mode)
    ch, w = mb['channel'], mb['window']
    feats = [best] + [n for n in prep.rank_names if meta.loc[n, 'channel'] == ch and meta.loc[n, 'window'] == w
                      and meta.loc[n, 'kind'] == 'cont' and n != best]
    feats += [n for n in prep.rank_names if meta.loc[n, 'prop'] == mb['prop'] and meta.loc[n, 'channel'] == ch
              and n not in feats]
    for e in (extra or []):
        if e in prep.names and e not in feats:
            feats.append(e)
    ok = prep.valid[best]
    on = ld.on & ok
    el = ld.eligible_off(int(mb['half']), mode, ok)
    rows_on = np.argwhere(on)
    rows_off = np.argwhere(el)
    rows_on = rows_on[rng.permutation(len(rows_on))[:max_rows // 3]]
    k_off = min(len(rows_off), max(5 * len(rows_on), 1000), max_rows - len(rows_on))
    rows_off = rows_off[rng.choice(len(rows_off), k_off, replace=False)] if len(rows_off) else rows_off
    if len(rows_on) < 10 or len(rows_off) < 10:
        return pd.DataFrame(), np.nan
    R = np.concatenate([rows_on, rows_off])
    y = np.r_[np.ones(len(rows_on)), np.zeros(len(rows_off))]
    cols, names, groups = [], [], {}

    def add(name, values, kind):
        idx = []
        if kind == 'angle':
            for f, tag in ((np.cos, 'cos'), (np.sin, 'sin')):
                cols.append(f(values))
                names.append('{}:{}'.format(name, tag))
                idx.append(len(cols) - 1)
        elif kind == 'cat':
            v = np.nan_to_num(values, nan=-1).astype(int)
            for c in np.unique(v[v >= 0])[1:]:
                cols.append((v == c).astype(np.float64))
                names.append('{}=={}'.format(name, c))
                idx.append(len(cols) - 1)
        else:
            cols.append(values.astype(np.float64))
            names.append(name)
            idx.append(len(cols) - 1)
        groups[name] = idx

    for f in feats:
        add(f, prep.ps.values[f][R[:, 0], R[:, 1]].astype(np.float64), meta.loc[f, 'kind'])
    sm = prep.ps.sample_meta if prep.ps.sample_meta_rows else None
    if sm is not None:
        for nm in sm.index:
            if sm.loc[nm, 'channel'] == ch and sm.loc[nm, 'prop'] in (mb['prop'], 'level', 'spread', 'slope',
                                                                       'amplitude', 'trend_slope'):
                sv = np.asarray(prep.ps.sample_values[nm])
                add(nm, sv[R[:, 0]] if sv.ndim == 1 else sv[R[:, 0], R[:, 1]], 'cont')
    if mode == 'within':
        P = prep.P
        for c in np.linspace(0, P - 1, 6):
            add('pos_spline_{:.0f}'.format(c), np.exp(-0.5 * ((R[:, 1] - c) / (P / 6)) ** 2), 'cont')
        strata = R[:, 0]
    else:
        strata = R[:, 1] * (int(split.group.max()) + 1) + split.group[R[:, 0]]
    X = np.stack(cols, 1)
    with _quiet():
        mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    X = np.nan_to_num((X - mu) / np.where(sd > 0, sd, 1))
    _, strata = np.unique(strata, return_inverse=True)
    units = split.unit_idx[R[:, 0]]
    uu = np.unique(units)
    folds = rng.permutation(len(uu)) % 5
    fold_of = dict(zip(uu, folds))
    fold = np.array([fold_of[u] for u in units])

    def cv_auc(keep):
        sc_ = np.zeros(len(y))
        for f in range(5):
            tr, te = fold != f, fold == f
            if y[tr].sum() < 5 or y[te].sum() < 1:
                continue
            b = _clogit_fit(X[tr][:, keep], y[tr], np.unique(strata[tr], return_inverse=True)[1])
            sc_[te] = X[te][:, keep] @ b
        return _strat_auc(sc_, y, strata)

    allk = np.arange(X.shape[1])
    full = cv_auc(allk)
    tests = {best: groups[best]}
    fam = {'variability': ('spread', 'roughness', 'spike', 'amplitude', 'peak_to_peak', 'max_abs_slope'),
           'trend': ('slope', 'line_r2', 'step', 'curvature', 'trend_slope', 'trend_strength', 'level_shift'),
           'level': ('level', 'value', 'local_extremum'),
           'frequency': ('dominant_frequency', 'spectral_centroid', 'zero_crossing_rate', 'spectral_entropy')}
    for gname, members in fam.items():
        if mb['prop'] in members:
            idx = sum([groups[n] for n in groups if n in meta.index and meta.loc[n, 'prop'] in members
                       and meta.loc[n, 'window'] == w], [])
            if len(idx) > 1:
                tests['group: local {} ({})'.format(gname, w)] = idx
    for n in groups:
        if n.endswith(',whole]') and n.startswith(mb['prop'] + '['):
            tests[n] = groups[n]
    for e in (extra or []):
        if e in groups and e != best:
            tests[e] = groups[e]
    rows = []
    for t, idx in tests.items():
        keep = np.array([i for i in allk if i not in idx])
        a_ = cv_auc(keep) if len(keep) else 0.5
        rows.append(dict(removed=t, auroc_full=full, auroc_without=a_, auroc_drop=full - a_))
    return pd.DataFrame(rows), full


# ======================================================================================================================
# confidence rules (Step 3.8)
# ======================================================================================================================
def confidence_token(r, s):
    """Token-level confidence from the label-table row r (dict). plots_agree None = not yet looked at."""
    if not r.get('above_bar', False) or r.get('tied_unresolved', False):
        return 'unclear'
    a = r.get('auroc', np.nan)
    bb = r.get('best_bin_auroc', np.nan)
    strong = (np.isfinite(a) and (a >= s.auroc_clear or a <= 1 - s.auroc_clear)) or (
        np.isfinite(bb) and bb >= s.auroc_clear)
    medium = (np.isfinite(a) and (a >= s.auroc_partial or a <= 1 - s.auroc_partial)) or (
        np.isfinite(bb) and bb >= s.auroc_partial)
    weak = 0
    if not strong:
        if not medium:
            return 'unclear'
        weak += 1
    for k in ('strength_ok', 'mv_ok', 'check_ok'):
        if r.get(k) is False:
            weak += 1
    plots = r.get('plots_agree')
    if plots is False:
        return 'unclear'
    if plots == 'mostly':
        weak += 1
    pending = [k for k in ('check_ok', 'mv_ok') if r.get(k) is None]
    if weak == 0:
        if plots is True and not pending:
            return 'clear'
        return 'clear (pending {})'.format(', '.join((['plots'] if plots is None else []) + pending))
    if weak == 1:
        return 'partial' if (plots is not None and not pending) else 'partial (pending {})'.format(
            ', '.join((['plots'] if plots is None else []) + pending))
    return 'unclear'
