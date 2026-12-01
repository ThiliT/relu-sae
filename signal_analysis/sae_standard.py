"""
sae_standard: the STANDARD time-series property set (Settings.property_set = 'standard') and readable labels.

The classic property set of sae_props grew around the first analyses and has names that only make sense inside this
project (p2p, line_r2, rel_level, acf_peak, grav_roll, ...). This module measures the well-known properties of a time
series instead, under their usual names, and builds labels from them in plain words, e.g.

    "Rising trend - Trend (slope) of acc_norm, medium window (33 steps = 0.66 s)"
    "Strong 3-8 Hz oscillation - Band power 3-8 Hz of body_acc_x, long window (65 steps = 1.30 s)"
    "Sharp upward transition - Level shift of occ_mean, medium window (19 steps = ~3.2 h)"

Every property is measured on x_raw (the derived channels of sae_props.derived_channels) in a window centred on the
token, so a token's value describes the signal around that moment; the same property can be measured in several
windows, and the label says which one won. The scoring of Steps 7-11 is unchanged: these are ordinary properties for
it (same metadata: window, valid positions, matching, edit family).

    CATALOGUE                 every property: name, category, definition, the label phrase for high / low values,
                              the windows it is measured in, the Step 12 edit family
    catalogue_table(an)       the catalogue as a table, with the window lengths of this site
    segment_features(v, ...)  the measurements on segments [..., W] (one window per row)
    compute_standard(...)     Step 6 for property_set = 'standard' (called by sae_props.compute_properties)
    standard_label(...)       the label of a property (direction from the matched AUROC, Spearman sign or best bin)
    annotate_scores(an, res7) Step 7 table + label / property / category / window columns

Categories: level, amplitude, trend, frequency, phase, phase shift, seasonality / periodicity, sharp transition,
noise / smoothness, distribution shape, complexity, coupling.
"""
from __future__ import annotations

import math

import numpy as np

# ======================================================================================================================
# the catalogue
# ======================================================================================================================
# id: (name, category, high phrase, low phrase, definition, edit family)
CATALOGUE = {
    # level
    'value': ('Value', 'level', 'High value at this moment', 'Low value at this moment',
              'the signal value at the token', 'level'),
    'level': ('Level (mean)', 'level', 'High level', 'Low level', 'mean of the window', 'level'),
    'local_extremum': ('Local peak / trough', 'level', 'Local peak (above its surroundings)',
                       'Local trough (below its surroundings)',
                       'z-score of the token inside its window: (x_t - window mean) / window std', 'none'),
    # amplitude
    'amplitude': ('Amplitude (standard deviation)', 'amplitude', 'High amplitude', 'Low amplitude',
                  'standard deviation of the window', 'spread'),
    'peak_to_peak': ('Peak-to-peak amplitude', 'amplitude', 'Large peak-to-peak swing', 'Small peak-to-peak swing',
                     'max - min of the window', 'spread'),
    'envelope': ('Amplitude envelope', 'amplitude', 'High instantaneous amplitude', 'Low instantaneous amplitude',
                 '|Hilbert transform| of the signal after removing its medium-window moving average', 'none'),
    # trend
    'rate_of_change': ('Rate of change (derivative)', 'trend', 'Rising at this moment', 'Falling at this moment',
                       'central difference (x_t+1 - x_t-1) / 2', 'slope'),
    'trend_slope': ('Trend (slope)', 'trend', 'Rising trend', 'Falling trend',
                    'least-squares slope of a line through the window', 'slope'),
    'trend_strength': ('Trend strength (R^2 of a line)', 'trend', 'Strong linear trend', 'No linear trend',
                       'share of the window variance a straight line explains', 'slope'),
    'curvature': ('Curvature', 'trend', 'Convex bend (U-shape, valley)', 'Concave bend (hump)',
                  'quadratic coefficient of a parabola fitted to the window', 'curvature'),
    # sharp transitions
    'level_shift': ('Level shift (step change)', 'sharp transition', 'Sharp upward transition (step up)',
                    'Sharp downward transition (step down)',
                    '(mean of the second half - mean of the first half) / window std', 'step'),
    'max_abs_slope': ('Steepest change', 'sharp transition', 'Abrupt change', 'Only gradual change',
                      'largest |x_t+1 - x_t| in the window', 'none'),
    'spike': ('Spike / outlier', 'sharp transition', 'Spike (outlier)', 'No spike',
              'largest |x - window median| / window std', 'spike'),
    'volatility_change': ('Variance change', 'sharp transition', 'Variance increases (onset of activity)',
                          'Variance decreases (settling down)',
                          'log(std of the second half / std of the first half)', 'none'),
    # frequency
    'dominant_frequency': ('Dominant frequency', 'frequency', 'High dominant frequency', 'Low dominant frequency',
                           'frequency of the largest spectral peak (detrended, Hann window, >= 2 cycles)', 'none'),
    'spectral_centroid': ('Spectral centroid (mean frequency)', 'frequency', 'Energy at high frequencies',
                          'Energy at low frequencies', 'power-weighted mean frequency', 'none'),
    'band_power': ('Band power', 'frequency', 'Strong {band} oscillation', 'Weak {band} oscillation',
                   'share of the power in the band', 'band'),
    'zero_crossing_rate': ('Zero-crossing rate', 'frequency', 'Fast oscillation (many mean crossings)',
                           'Slow variation (few mean crossings)', 'mean crossings per {unit}', 'none'),
    'spectral_entropy': ('Spectral entropy', 'frequency', 'Irregular, broadband (noise-like)',
                         'Regular, narrowband (tone-like)', 'normalised entropy of the power spectrum', 'none'),
    # phase
    'phase': ('Phase of the dominant oscillation', 'phase', '', '',
              'phase angle of the series\' dominant oscillation at the token (0 deg = its peak)', 'none'),
    'phase_shift': ('Phase shift (lag)', 'phase shift', 'Lags behind {ref}', 'Leads {ref}',
                    'lag (steps) that best aligns the window with {ref} (cross-correlation)', 'none'),
    # seasonality / periodicity
    'periodicity': ('Periodicity strength', 'seasonality / periodicity', 'Strongly periodic', 'Not periodic',
                    'height of the highest autocorrelation peak (lag >= 2 steps)', 'none'),
    'seasonal_strength': ('Seasonality strength', 'seasonality / periodicity', 'Strong seasonality',
                          'Weak seasonality', '{season}', 'none'),
    'seasonal_amplitude': ('Seasonal amplitude', 'seasonality / periodicity', 'Large daily cycle',
                           'Small daily cycle', 'size of the daily cycle relative to the average day', 'none'),
    'seasonal_deviation': ('Deviation from the seasonal pattern', 'seasonality / periodicity',
                           'Above its seasonal pattern', 'Below its seasonal pattern', '{season_dev}', 'level'),
    # noise / smoothness
    'roughness': ('Roughness (noise)', 'noise / smoothness', 'Noisy, rough', 'Smooth',
                  'standard deviation of the first differences', 'roughness'),
    'autocorr_lag1': ('Lag-1 autocorrelation', 'noise / smoothness', 'Smooth, persistent', 'Choppy, jittery',
                      'correlation of the window with itself shifted by one step', 'none'),
    # distribution shape
    'skewness': ('Skewness', 'distribution shape', 'Right-skewed (upward excursions)',
                 'Left-skewed (downward excursions)', 'third standardised moment of the window', 'none'),
    'kurtosis': ('Kurtosis', 'distribution shape', 'Peaky, heavy-tailed (bursts)', 'Flat, evenly spread',
                 'excess fourth standardised moment of the window', 'none'),
    # complexity
    'permutation_entropy': ('Permutation entropy (complexity)', 'complexity', 'Complex, unpredictable',
                            'Simple, predictable pattern', 'entropy of the order-3 ordinal patterns / log 6', 'none'),
    # coupling between channels
    'axis_correlation': ('Cross-axis correlation', 'coupling', 'Axes {pair} move together',
                         'Axes {pair} move in opposition', 'Pearson correlation of body_acc axes {pair}', 'none'),
}

CATEGORIES = ['level', 'amplitude', 'trend', 'sharp transition', 'frequency', 'phase', 'phase shift',
              'seasonality / periodicity', 'noise / smoothness', 'distribution shape', 'complexity', 'coupling']

# which properties each window measures (token level); frequency properties need the long / spec window
POINT = ['value', 'rate_of_change', 'envelope']                      # + phase (angle, cross-sample)
SHORT = ['level', 'amplitude', 'roughness', 'spike', 'max_abs_slope', 'local_extremum']
MEDIUM = ['level', 'amplitude', 'peak_to_peak', 'trend_slope', 'trend_strength', 'curvature', 'level_shift',
          'volatility_change', 'spike', 'max_abs_slope', 'roughness', 'autocorr_lag1', 'skewness', 'kurtosis',
          'zero_crossing_rate', 'local_extremum', 'permutation_entropy']
LONG = ['amplitude', 'trend_slope', 'trend_strength', 'zero_crossing_rate', 'autocorr_lag1', 'periodicity',
        'permutation_entropy']
SPECTRAL = ['dominant_frequency', 'spectral_centroid', 'band_power', 'spectral_entropy', 'periodicity']
PAST = {0: ['level', 'amplitude', 'roughness', 'trend_slope', 'spike'],
        1: ['level', 'amplitude', 'roughness', 'trend_slope', 'trend_strength', 'curvature', 'level_shift']}
WHOLE = ['level', 'amplitude', 'peak_to_peak', 'trend_slope', 'trend_strength', 'curvature', 'level_shift',
         'volatility_change', 'spike', 'max_abs_slope', 'roughness', 'autocorr_lag1', 'skewness', 'kurtosis',
         'zero_crossing_rate', 'permutation_entropy', 'dominant_frequency', 'spectral_centroid', 'band_power',
         'spectral_entropy', 'periodicity']


def base_id(prop):
    """Catalogue id of a property id (band_power_3-8Hz -> band_power, axis_correlation_xy -> axis_correlation)."""
    prop = str(prop)
    if prop.startswith('band_power_'):
        return 'band_power'
    if prop.startswith('axis_correlation_'):
        return 'axis_correlation'
    return prop


def is_standard(prop):
    """The id is in the catalogue (some classic ids share a name: use is_std_row for property rows)."""
    return base_id(prop) in CATALOGUE


def is_std_row(m):
    """A property row measured by the standard set (its metadata has standard=True)."""
    v = _get(m, 'standard')
    return bool(v) and is_standard(m['prop'])


def band_id(b, fs):
    lo, hi = b
    unit = 'cpd' if fs < 1 else 'Hz'
    if lo == 0:
        return 'band_power_below{:g}{}'.format(hi, unit)
    return 'band_power_{:g}-{:g}{}'.format(lo, hi, unit)


def band_text(prop):
    s = str(prop)[len('band_power_'):]
    if s.startswith('below'):
        s = '< ' + s[5:]
    return s.replace('cpd', ' cycles/day').replace('Hz', ' Hz')


def _rate_unit(settings, dataset):
    """Multiply a per-step rate by this to get it per second (UCI HAR) or per hour (PEMS-SF)."""
    fs = settings.fs[dataset]
    return (fs, 'second') if fs >= 1 else (fs * 3600.0, 'hour')


def display_name(m):
    """Readable name of a property row (meta dict / Series)."""
    b = base_id(m['prop'])
    name = CATALOGUE[b][0]
    if b == 'band_power':
        return 'Band power {}'.format(band_text(m['prop']))
    if b == 'axis_correlation':
        return 'Cross-axis correlation {}'.format(str(m['prop']).split('_')[-1])
    return name


def definition(m, settings=None, dataset=None):
    b = base_id(m['prop'])
    d = CATALOGUE[b][4]
    unit = _rate_unit(settings, dataset)[1] if settings is not None and dataset else 'step'
    season = ('share of the variance explained by the window\'s own typical cycle (gait cycle)'
              if dataset == 'UCIHAR' else 'correlation with the average day of the labeling split')
    season_dev = ('departure from the window\'s own typical cycle' if dataset == 'UCIHAR'
                  else 'value minus the average day at the same time of day')
    return d.format(unit=unit, ref=_get(m, 'ref') or 'the reference', season=season, season_dev=season_dev,
                    pair=str(m['prop']).split('_')[-1], band='')


def _get(m, k):
    try:
        v = m[k]
    except (KeyError, IndexError):
        return None
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v


# ======================================================================================================================
# measurements
# ======================================================================================================================
def segment_features(v, which, fs=1.0, bands=(), min_lag=2, rate=1.0):
    """Standard properties of segments v [..., W] (one window per segment; the centre is the token).
    fs: samples per frequency unit (UCI HAR: 50 -> Hz; PEMS-SF: T -> cycles per day); rate: multiplies per-step
    rates (zero-crossing rate per second / hour). Returns {id: [...]} (band powers as band_id(b, fs_name))."""
    from sae_props import acf_peak, _detrend_hann
    v = np.asarray(v, np.float64)
    W = v.shape[-1]
    need = set(which)
    t = np.arange(W) - (W - 1) / 2
    m = v.mean(-1)
    vc = v - m[..., None]
    sd = np.sqrt((vc ** 2).mean(-1))
    flat = sd < 1e-9
    sdn = np.where(flat, np.nan, sd)
    out = {}
    with np.errstate(invalid='ignore', divide='ignore'):
        if 'level' in need:
            out['level'] = m
        if 'amplitude' in need:
            out['amplitude'] = sd
        if 'peak_to_peak' in need:
            out['peak_to_peak'] = v.max(-1) - v.min(-1)
        if need & {'trend_slope', 'trend_strength'}:
            slope = (vc * t).sum(-1) / (t ** 2).sum()
            out['trend_slope'] = slope
            out['trend_strength'] = np.clip(slope ** 2 * (t ** 2).sum() / (W * sdn ** 2), 0, 1)
        if 'curvature' in need:
            p2 = t ** 2 - (t ** 2).mean()
            out['curvature'] = (v * p2).sum(-1) / (p2 ** 2).sum()
        if need & {'level_shift', 'volatility_change'}:
            h = W // 2
            a, b = v[..., :h], v[..., W - h:]
            out['level_shift'] = (b.mean(-1) - a.mean(-1)) / sdn
            sa, sb = a.std(-1), b.std(-1)
            out['volatility_change'] = np.where((sa < 1e-9) | (sb < 1e-9), np.nan,
                                                np.log(np.maximum(sb, 1e-12) / np.maximum(sa, 1e-12)))
        if 'spike' in need:
            out['spike'] = np.abs(v - np.median(v, axis=-1)[..., None]).max(-1) / sdn
        if need & {'roughness', 'max_abs_slope'}:
            d = np.diff(v, axis=-1)
            out['roughness'] = d.std(-1)
            out['max_abs_slope'] = np.abs(d).max(-1)
        if 'autocorr_lag1' in need:
            out['autocorr_lag1'] = (vc[..., :-1] * vc[..., 1:]).sum(-1) / np.where(flat, np.nan, (vc ** 2).sum(-1))
        if 'skewness' in need:
            out['skewness'] = (vc ** 3).mean(-1) / sdn ** 3
        if 'kurtosis' in need:
            out['kurtosis'] = (vc ** 4).mean(-1) / sdn ** 4 - 3
        if 'zero_crossing_rate' in need:
            s = vc > 0
            out['zero_crossing_rate'] = np.where(flat, np.nan, (s[..., 1:] != s[..., :-1]).sum(-1) / (W - 1) * rate)
        if 'local_extremum' in need:
            out['local_extremum'] = vc[..., W // 2] / sdn
        if 'permutation_entropy' in need and W >= 4:
            a, b, c = v[..., :-2], v[..., 1:-1], v[..., 2:]
            code = (a < b).astype(np.int8) + 2 * (b < c) + 4 * (a < c)
            cnt = np.stack([(code == k).sum(-1) for k in range(8)], -1).astype(np.float64)
            p = cnt / cnt.sum(-1, keepdims=True)
            out['permutation_entropy'] = np.where(flat, np.nan, -(p * np.log(p + 1e-12)).sum(-1) / np.log(6))
        if need & {'dominant_frequency', 'spectral_centroid', 'band_power', 'spectral_entropy'}:
            P = np.abs(np.fft.rfft(_detrend_hann(v), axis=-1)) ** 2
            f = (np.arange(P.shape[-1]) * fs / W)[1:]
            P = P[..., 1:]
            tot = P.sum(-1)
            pf = tot < 1e-20
            tot = np.where(pf, 1.0, tot)
            ok = np.arange(1, P.shape[-1] + 1) >= 2                   # at least 2 full cycles in the window
            k = np.argmax(np.where(ok, P, -1), axis=-1)
            out['dominant_frequency'] = np.where(pf, np.nan, f[k])
            out['spectral_centroid'] = np.where(pf, np.nan, (P * f).sum(-1) / tot)
            q = P / tot[..., None]
            out['spectral_entropy'] = np.where(pf, np.nan, -(q * np.log(q + 1e-12)).sum(-1) / np.log(P.shape[-1]))
            for lo, hi in bands:
                sel = (f >= lo) & (f < hi)
                out[('band', (lo, hi))] = np.where(pf, np.nan, P[..., sel].sum(-1) / tot)
        if 'periodicity' in need:
            out['periodicity'] = acf_peak(v, min_lag)[0]
    return {k: v_ for k, v_ in out.items() if (k in need or isinstance(k, tuple))}


def _chunked(y, W, which, chunk=512, **kw):
    """segment_features over every centred window of y [n, T] -> {id: [n, T - W + 1]}."""
    from sae_props import _sw
    parts = {}
    for s in range(0, len(y), chunk):
        r = segment_features(_sw(y[s:s + chunk], W), which, **kw)
        for k, v in r.items():
            parts.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in parts.items()}


def compute_standard(site, split, settings, clusters=None, reference=None):
    """Step 6 with the standard property set (see the module docstring). Same PropSet layout as the classic set."""
    import sae_props as sp
    ps = sp.PropSet()
    ds = site.dataset
    fs = settings.fs[ds]
    rate, _ = _rate_unit(settings, ds)
    x = split.x_raw
    n, T, C = x.shape
    min_lag = getattr(settings, 'acf_min_lag', 2)
    if site.kind == 'channel':
        return _channel_tower(site, split, settings)
    ch = sp.derived_channels(ds, x, settings.channels[ds], clusters)
    ps.channels = {k: v.astype(np.float32) for k, v in ch.items()}
    if ds == 'PEMS-SF':
        ps.reference = {c: np.asarray(r, np.float64) for c, r in (reference or sp.average_day(ch)).items()}
    within_ok = ds == 'UCIHAR' and site.kind == 'time'
    within_w = ('point', 'short', 'medium') + tuple('past{}'.format(L) for L in settings.past_windows)
    wins = settings.windows[ds]

    def add(prop, c, w, arr, kind='cont', match=None, half=0, lo=0, hi=T - 1, **kw):
        if match is None:
            match = 'within' if within_ok and w in within_w else 'cross'
        b = base_id(prop)
        kw.setdefault('family', CATALOGUE[b][5])
        if kw['family'] == 'band' and (ds != 'UCIHAR' or kw.get('band') is None):
            kw['family'] = 'none'                              # PEMS-SF bands (cycles/day): no band edit
        ps.add(sp.prop_name(prop, c, w), arr, prop=prop, channel=c, window=w, kind=kind, role='rank', match=match,
               half=int(half), lo=int(lo), hi=int(hi), feature=CATALOGUE[b][1], standard=True, **kw)

    def add_window(c, y, w, h, which, spec_fs=None, bands=()):
        W = 2 * h + 1
        if W > T:
            return
        r = _chunked(y, W, which, fs=spec_fs or fs, bands=bands, min_lag=min_lag, rate=rate)
        kw = dict(half=math.ceil(W / 2), lo=h, hi=T - 1 - h)
        for k, v in r.items():
            if isinstance(k, tuple):
                add(band_id(k[1], fs), c, w, sp._place(v, T, h), band=list(k[1]), **kw)
            else:
                add(k, c, w, sp._place(v, T, h), **kw)

    if site.kind == 'layer0':                                  # the block input sees only its own time step
        for c, y in ch.items():
            add('value', c, 'point', y, match='cross')
        _sample_level(ps, ch, site, split, settings)
        return ps

    from scipy.ndimage import uniform_filter1d
    from scipy.signal import hilbert
    for c, y in ch.items():
        y = y.astype(np.float64)
        # point: value, rate of change, amplitude envelope, phase of the dominant oscillation
        add('value', c, 'point', y, half=1)
        d = np.full_like(y, np.nan)
        d[:, 1:-1] = (y[:, 2:] - y[:, :-2]) / 2
        add('rate_of_change', c, 'point', d, half=1, lo=1, hi=T - 2)
        hm = wins['medium']
        detr = y - uniform_filter1d(y, 2 * hm + 1, axis=1, mode='nearest')
        add('envelope', c, 'point', np.abs(hilbert(detr, axis=1)), half=1)
        ph, kk = sp.per_timestep_phase(y, fs)
        ph = ph.astype(np.float32)
        ph[kk < 2] = np.nan
        add('phase', c, 'point', ph, kind='angle', match='cross')
        ps.channels[c + '_phase_k'] = np.repeat(kk[:, None], T, 1).astype(np.float32)
        # centred windows
        add_window(c, y, 'short', wins['short'], SHORT)
        add_window(c, y, 'medium', wins['medium'], MEDIUM)
        long_which = list(LONG)
        if ds == 'UCIHAR':                                    # 65 steps = 1.3 s: frequencies down to 1.5 Hz
            long_which += [p for p in SPECTRAL if p not in long_which]
            add_window(c, y, 'long', wins['long'], long_which, bands=settings.long_bands_hz)
        else:
            add_window(c, y, 'long', wins['long'], long_which)
            hs = sp.window_half(settings, ds, 'spec')        # PEMS-SF: ~12 h window for frequencies (cycles/day)
            if hs and 2 * hs + 1 <= T:
                add_window(c, y, 'spec', hs, SPECTRAL, spec_fs=float(T),
                           bands=list(getattr(settings, 'pems_token_bands_cpd', [])))
        # seasonality
        if ds == 'PEMS-SF' and c in ps.reference:
            ref = ps.reference[c][None, :]
            dev = y - ref
            add('seasonal_deviation', c, 'point', dev, half=1)
            r = _chunked(dev, 2 * hm + 1, ['level'])['level']
            add('seasonal_deviation', c, 'medium', sp._place(r, T, hm), half=math.ceil((2 * hm + 1) / 2), lo=hm,
                hi=T - 1 - hm)
            hl, L = wins['long'], int(getattr(settings, 'shift_max_lag', 6))
            if 2 * (hl + L) + 1 <= T:
                add('phase_shift', c, 'long', sp._place(sp.window_lag(y, ref, hl, L), T, hl + L),
                    half=math.ceil((2 * hl + 1) / 2) + L, lo=hl + L, hi=T - 1 - hl - L, ref='its average day')
        if ds == 'UCIHAR' and c in getattr(settings, 'cycle_channels', ()):
            _, resid, _, height = sp.cycle_fold(y, min_lag)
            ok = height >= float(getattr(settings, 'cycle_min_acf', 0.2))
            add('seasonal_deviation', c, 'point', np.where(ok[:, None], resid, np.nan), half=1)
        # past-only windows (GTN step tower trained with mask=True)
        if site.use_past:
            for i, L in enumerate(settings.past_windows):
                r = _chunked(y, L + 1, PAST[i], fs=fs, min_lag=min_lag, rate=rate)
                for k, v in r.items():
                    add(k, c, 'past{}'.format(L), sp._place(v, T, L), half=math.ceil((L + 1) / 2), lo=L, hi=T - 1)
    # phase shift and coupling between channels
    if ds == 'UCIHAR':
        hm, L = wins['medium'], int(getattr(settings, 'uci_lag_max', 8))
        if 'acc_norm' in ch and 'gyro_norm' in ch and 2 * (hm + L) + 1 <= T:
            add('phase_shift', 'gyro_norm', 'medium',
                sp._place(sp.window_lag(ch['gyro_norm'], ch['acc_norm'], hm, L), T, hm + L), match='cross',
                half=math.ceil((2 * hm + 1) / 2) + L, lo=hm + L, hi=T - 1 - hm - L, ref='acc_norm')
        b = x[:, :, 0:3].astype(np.float64)
        for w in ('medium', 'long'):
            h = wins[w]
            W = 2 * h + 1
            for (i, j), nm in (((0, 1), 'xy'), ((0, 2), 'xz'), ((1, 2), 'yz')):
                vi, vj = sp._sw(b[..., i], W), sp._sw(b[..., j], W)
                vi = vi - vi.mean(-1, keepdims=True)
                vj = vj - vj.mean(-1, keepdims=True)
                den = np.sqrt((vi ** 2).sum(-1) * (vj ** 2).sum(-1))
                with np.errstate(invalid='ignore', divide='ignore'):
                    r = np.where(den > 1e-18, (vi * vj).sum(-1) / np.where(den > 1e-18, den, 1), np.nan)
                add('axis_correlation_' + nm, 'body_acc', w, sp._place(r, T, h), half=math.ceil(W / 2), lo=h,
                    hi=T - 1 - h)
    if ds == 'PEMS-SF' and 'occ_mean' in ch:
        hl, L = wins['long'], int(getattr(settings, 'shift_max_lag', 6))
        if 2 * (hl + L) + 1 <= T:
            for c in [c for c in ch if c.startswith('cluster_')]:
                add('phase_shift', c, 'long', sp._place(sp.window_lag(ch[c], ch['occ_mean'], hl, L), T, hl + L),
                    half=math.ceil((2 * hl + 1) / 2) + L, lo=hl + L, hi=T - 1 - hl - L, ref='occ_mean')
    _sample_level(ps, ch, site, split, settings)
    return ps


def _whole_bands(settings, ds):
    return settings.whole_bands_hz if ds == 'UCIHAR' else settings.pems_whole_bands_cps


def _sample_level(ps, ch, site, split, settings):
    """Whole-series standard properties (the sample-level path), one value per sample."""
    import sae_props as sp
    ds = site.dataset
    fs = settings.fs[ds]
    fs_b = fs if ds == 'UCIHAR' else float(site.T)             # PEMS-SF: cycles per day
    rate, _ = _rate_unit(settings, ds)
    min_lag = getattr(settings, 'acf_min_lag', 2)

    def add(prop, c, arr, **kw):
        b = base_id(prop)
        ps.add_sample(sp.prop_name(prop, c, 'whole'), arr, prop=prop, channel=c, window='whole',
                      feature=CATALOGUE[b][1], standard=True, note=kw.pop('note', ''), **kw)

    for c, y in ch.items():
        y = y.astype(np.float64)
        for k, v in segment_features(y, WHOLE, fs=fs_b, bands=_whole_bands(settings, ds), min_lag=min_lag,
                                     rate=rate).items():
            if isinstance(k, tuple):
                add(band_id(k[1], fs), c, v)
            else:
                add(k, c, v)
        if ds == 'UCIHAR':
            add('seasonal_strength', c, sp.cycle_fold(y, min_lag)[0])
        if ds == 'PEMS-SF' and ps.reference is not None and c in ps.reference:
            ref = ps.reference[c]
            rc = ref - ref.mean()
            yc = y - y.mean(1, keepdims=True)
            add('seasonal_strength', c, sp._rowcorr(y, ref[None, :]))
            add('seasonal_amplitude', c, (yc * rc).sum(1) / max(float((rc ** 2).sum()), 1e-18))
            add('phase_shift', c, sp.series_lag(y, ref, int(getattr(settings, 'day_shift_max_lag', 36))),
                ref='its average day')
    if ds == 'UCIHAR':
        if 'acc_norm' in ch and 'gyro_norm' in ch:
            add('phase_shift', 'gyro_norm', sp.series_lag(ch['gyro_norm'], ch['acc_norm'],
                                                          int(getattr(settings, 'uci_lag_max', 8))), ref='acc_norm')
        b = split.x_raw[:, :, 0:3].astype(np.float64)
        for (i, j), nm in (((0, 1), 'xy'), ((0, 2), 'xz'), ((1, 2), 'yz')):
            add('axis_correlation_' + nm, 'body_acc', sp._rowcorr(b[..., i], b[..., j]))


def _channel_tower(site, split, settings):
    """GTN channel tower: token = one raw channel; its standard whole-series properties."""
    import sae_props as sp
    ps = sp.PropSet()
    ds = site.dataset
    fs = settings.fs[ds]
    x = split.x_raw.astype(np.float64)
    n, T, C = x.shape
    y = x.transpose(0, 2, 1).reshape(n * C, T)
    fs_b = fs if ds == 'UCIHAR' else float(T)
    rate, _ = _rate_unit(settings, ds)
    min_lag = getattr(settings, 'acf_min_lag', 2)
    feats = {}
    for s in range(0, len(y), 4096):
        for k, v in segment_features(y[s:s + 4096], WHOLE, fs=fs_b, bands=_whole_bands(settings, ds),
                                     min_lag=min_lag, rate=rate).items():
            feats.setdefault(band_id(k[1], fs) if isinstance(k, tuple) else k, []).append(v)
    feats = {k: np.concatenate(v) for k, v in feats.items()}
    if ds == 'UCIHAR':
        feats['seasonal_strength'] = sp.cycle_fold(y, min_lag)[0]
    for k, v in feats.items():
        b = base_id(k)
        fam = CATALOGUE[b][5]
        band = None
        if b == 'band_power':
            fam = 'band' if ds == 'UCIHAR' else 'none'
            band = [float(t) for t in band_text(k).replace('< ', '0-').split(' ')[0].split('-')]
        ps.add(sp.prop_name(k, 'channel', 'series'), v.reshape(n, C), prop=k, channel='channel', window='series',
               kind='cont', role='rank', match='cross', half=0, lo=0, hi=C - 1, family=fam, band=band,
               feature=CATALOGUE[b][1], standard=True)
        ps.add_sample(sp.prop_name(k, 'channel', 'series'), v.reshape(n, C), prop=k, channel='channel',
                      window='series', note='per channel token', feature=CATALOGUE[b][1], standard=True)
    ps.channels = {}
    return ps


# ======================================================================================================================
# labels
# ======================================================================================================================
def window_span(site, settings, w):
    """'33 steps = 0.66 s' / 'at the token' / 'whole series' for a window name."""
    import sae_props as sp
    fs = settings.fs[site.dataset]
    h = sp.window_half(settings, site.dataset, w)
    dur = (lambda W: '{:.2f} s'.format(W / fs) if fs >= 1 else '~{:.1f} h'.format(W / fs / 3600))
    if h is not None:
        W = 2 * h + 1
        return '{} steps = {}'.format(W, dur(W))
    if str(w).startswith('past'):
        W = int(w[4:]) + 1
        return 'past {} steps = {}'.format(W, dur(W))
    if w == 'point':
        return 'at the token'
    if w in ('whole', 'series'):
        return 'whole series ({} steps = {})'.format(site.T, dur(site.T))
    return str(w)


def _where(site, settings, w):
    if w == 'point':
        return 'at the token'
    if w in ('whole', 'series'):
        return 'over the whole series'
    if str(w).startswith('past'):
        return 'past-only window ({})'.format(window_span(site, settings, w))
    return '{} window ({})'.format(w, window_span(site, settings, w))


def _phase_phrase(best_bin, n_bins=10):
    c = 360 * (best_bin + 0.5) / n_bins
    lo, hi = 360 * best_bin / n_bins, 360 * (best_bin + 1) / n_bins
    part = ('at the peak' if c < 45 or c >= 315 else 'falling through the mean' if c < 135 else
            'at the trough' if c < 225 else 'rising through the mean')
    return 'Oscillation {} (phase {:.0f}-{:.0f} deg)'.format(part, lo, hi)


def direction_of(auroc=None, sign=None, min_gap=0.15):
    """+1 high / -1 low / 0 undecided, from the matched AUROC (token path) or a Spearman sign (sample path)."""
    if sign is not None and np.isfinite(sign) and sign != 0:
        return 1 if sign > 0 else -1
    if auroc is not None and np.isfinite(auroc) and abs(auroc - 0.5) >= min_gap:
        return 1 if auroc > 0.5 else -1
    return 0


def phrase(m, direction, best_bin=None, edges=None):
    """The label phrase of a property for a direction (+1 / -1), or the preferred bin when there is no direction."""
    b = base_id(m['prop'])
    name = display_name(m)
    if _get(m, 'kind') == 'angle':
        return _phase_phrase(best_bin) if best_bin is not None and best_bin >= 0 else name
    hi, lo = CATALOGUE[b][2], CATALOGUE[b][3]
    fmt = dict(band=band_text(m['prop']) if b == 'band_power' else '', ref=_get(m, 'ref') or 'the reference',
               pair=str(m['prop']).split('_')[-1])
    if direction > 0:
        return hi.format(**fmt)
    if direction < 0:
        return lo.format(**fmt)
    if best_bin is not None and best_bin >= 0 and edges is not None and len(edges) > best_bin + 1:
        return '{}: mid-range values (bin {} of 10, {:.3g} to {:.3g})'.format(name, best_bin + 1, edges[best_bin],
                                                                            edges[best_bin + 1])
    return '{} (no single direction)'.format(name)


def standard_label(site, settings, m, auroc=None, best_bin=None, edges=None, sign=None):
    """'<phrase> - <property> of <channel>, <window>' for a property row m (token or sample meta)."""
    d = direction_of(auroc, sign)
    ch = m['channel']
    if ch == 'channel':
        ch = 'the channel'
    return '{} - {} of {}, {}'.format(phrase(m, d, best_bin, edges), display_name(m), ch,
                                      _where(site, settings, m['window']))


def label_parts(site, settings, m):
    """The columns that go with a label: property, category, window, window_span."""
    return dict(property=display_name(m), category=CATALOGUE[base_id(m['prop'])][1], window=m['window'],
                window_span=window_span(site, settings, m['window']))


def annotate_scores(an, res):
    """The Step 7 table with label, property, category, window and window_span columns in front. 'label' is the
    label of the best property when it clears the bar, else 'unclear (closest: ...)' with the top property."""
    import pandas as pd
    site, s = an.site, an.settings
    meta = an.prep_lab.meta
    smeta = an.ps_lab.sample_meta if an.ps_lab.sample_meta_rows else None
    rows = []
    for _, r in res.iterrows():
        j = int(r.latent)
        best, top = r.get('best'), r.get('top')
        prop = best if isinstance(best, str) else top if isinstance(top, str) else None
        out = dict(label='unclear', property=None, category=None, window=None, window_span=None)
        if prop is None:
            rows.append(out)
            continue
        if r.get('path') == 'sample' or (prop not in meta.index and smeta is not None and prop in smeta.index):
            m = smeta.loc[prop]
            sr = getattr(an, 'sample_results', {}).get(j, {})
            text = standard_label(site, s, m, sign=sr.get('spearman')) if is_std_row(m) else prop
        else:
            m = meta.loc[prop]
            det = an.results.get(j, {}).get('details', {}).get(prop, {})
            text = (standard_label(site, s, m, det.get('auroc'), det.get('best_bin'), det.get('edges'))
                    if is_std_row(m) else prop)
        if is_std_row(m):
            out.update(label_parts(site, s, m))
        above = bool(r.get('above_bar')) and isinstance(best, str)
        out['label'] = text if above else 'unclear (closest: {})'.format(text)
        rows.append(out)
    lab = pd.DataFrame(rows, index=res.index)
    rest = res.drop(columns=[c for c in lab.columns if c in res.columns])
    return pd.concat([rest[['latent']], lab, rest.drop(columns=['latent'])], axis=1)


def catalogue_table(an):
    """The standard properties measured at this site: name, category, definition, windows (with lengths), label
    phrases. Built from the property list of Step 6, so it shows exactly what is measured."""
    import pandas as pd
    site, s = an.site, an.settings
    rows = {}
    frames = [an.ps_lab.meta]
    if an.ps_lab.sample_meta_rows:
        frames.append(an.ps_lab.sample_meta)
    for M in frames:
        for _, m in M.iterrows():
            if not is_std_row(m):
                continue
            key = display_name(m)
            r = rows.setdefault(key, dict(property=key, category=CATALOGUE[base_id(m['prop'])][1],
                                          definition=definition(m, s, site.dataset), windows=[], channels=set(),
                                          high=phrase(m, 1), low=phrase(m, -1)))
            span = '{} ({})'.format(m['window'], window_span(site, s, m['window']))
            if span not in r['windows']:
                r['windows'].append(span)
            r['channels'].add(m['channel'])
    out = pd.DataFrame(list(rows.values()))
    if not len(out):
        return out
    out['windows'] = out.windows.map(lambda w: '; '.join(w))
    out['channels'] = out.channels.map(lambda c: ', '.join(sorted(c)))
    out['order'] = out.category.map({c: i for i, c in enumerate(CATEGORIES)})
    return out.sort_values(['order', 'property']).drop(columns='order').reset_index(drop=True)
