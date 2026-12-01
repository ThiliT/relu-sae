"""
Checks of the standard property set (sae_standard, Settings.property_set = 'standard').

    python tests/test_standard.py --fx <fixture folder>      (written by make_fixture.py --small)

  * the measurements on signals with known answers: a 5 Hz sine (dominant frequency, zero-crossing rate, band power,
    periodicity, phase), a ramp (trend), a step (level shift), a spike, white noise (entropies), skew / kurtosis
  * the vanilla UCI HAR fixture (its exact SAE, planted latents): every property row is standard, the Step 7 table
    and the label table carry plain labels with the window; planted latent 2 (gyro spikes) is labelled on gyro_norm
    in a short / point window as a sharp transition / local peak; planted latent 0 (rising acc_norm) has an acc_norm
    trend / level-shift / rate-of-change property among its top properties
  * the GTN PEMS-SF step tower (past-only and spec windows) and the GTN UCI HAR channel tower run through Step 7 and
    get labels
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path[:0] = [PKG, os.path.dirname(PKG), HERE]

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import sae_props as sp  # noqa: E402
import sae_analysis as sa  # noqa: E402
import sae_standard as st  # noqa: E402

FAILED = []


def check(name, ok, detail=''):
    print('[{}] {} {}'.format('PASS' if ok else 'FAIL', name, detail), flush=True)
    if not ok:
        FAILED.append(name)


def known_signals():
    fs, W = 50.0, 129
    t = np.arange(W) / fs
    rng = np.random.default_rng(0)
    sig = {'sine': np.sin(2 * np.pi * 5 * t), 'ramp': 0.1 * np.arange(W) + 0.01 * rng.standard_normal(W),
           'step': np.r_[np.zeros(W // 2), np.ones(W - W // 2)] + 0.01 * rng.standard_normal(W),
           'spike': 0.01 * rng.standard_normal(W), 'noise': rng.standard_normal(W),
           'skew': rng.exponential(1.0, W)}
    sig['spike'][W // 2] = 5.0
    v = np.stack(list(sig.values()))
    f = st.segment_features(v, st.WHOLE + ['local_extremum'], fs=fs, bands=[(3.0, 8.0), (8.0, 20.0)], rate=fs)
    k = {n: i for i, n in enumerate(sig)}
    g = lambda p, n: float(f[p][k[n]])                         # noqa: E731
    check('sine: dominant frequency 5 Hz', abs(g('dominant_frequency', 'sine') - 5.0) < 0.5,
          '{:.2f}'.format(g('dominant_frequency', 'sine')))
    check('sine: ~10 mean crossings per second', abs(g('zero_crossing_rate', 'sine') - 10) < 1,
          '{:.2f}'.format(g('zero_crossing_rate', 'sine')))
    check('sine: power in 3-8 Hz', float(f[('band', (3.0, 8.0))][k['sine']]) > 0.8)
    check('sine: strongly periodic, narrowband', g('periodicity', 'sine') > 0.8 and
          g('spectral_entropy', 'sine') < g('spectral_entropy', 'noise'))
    check('ramp: trend strength ~1, slope 0.1 per step', g('trend_strength', 'ramp') > 0.99 and
          abs(g('trend_slope', 'ramp') - 0.1) < 0.005)
    check('step: level shift up, the largest', g('level_shift', 'step') > 1.5 and
          g('level_shift', 'step') == max(f['level_shift']))
    check('spike: spike and kurtosis the largest', g('spike', 'spike') == max(f['spike']) and
          g('kurtosis', 'spike') == max(f['kurtosis']) and g('local_extremum', 'spike') > 5)
    check('noise: permutation entropy ~1, low lag-1 autocorrelation', g('permutation_entropy', 'noise') > 0.95 and
          abs(g('autocorr_lag1', 'noise')) < 0.3 and g('autocorr_lag1', 'ramp') > 0.9)
    check('exponential: right-skewed', g('skewness', 'skew') > 1)
    import sae_props
    ph, kk = sae_props.per_timestep_phase(np.cos(2 * np.pi * 4 * np.arange(128) / 128)[None, :])
    check('phase 0 deg at the peak of a cosine', kk[0] == 4 and min(ph[0, 0], 2 * np.pi - ph[0, 0]) < 0.1)
    check('phase words', 'peak' in st._phase_phrase(0) and 'trough' in st._phase_phrase(5))


def run_site(fx, model, ds, layer, tower, n_first=6, must=()):
    s = sp.Settings()
    s.n_null_runs, s.n_boot = 20, 50
    s.property_set = 'standard'
    an = sa.Analysis(model, ds, layer, tower, input_root=os.path.join(fx, 'input'),
                     out_dir=os.path.join(fx, 'test_standard_out'), settings=s)
    an.step1_scope(sae_choice='final', center='none')
    an.step4_encode()
    an.step5_latents(n_first=n_first, must=list(must))
    an.step6_properties()
    res = st.annotate_scores(an, an.step7_score(verbose=False))
    lab = an.step10_labels()
    return an, res, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fx', required=True)
    fx = ap.parse_args().fx
    known_signals()

    an, res, lab = run_site(fx, 'vanilla', 'UCIHAR', 2, None, n_first=8, must=range(8))
    m = an.ps_lab.meta
    check('every token property is standard', bool(m.standard.fillna(False).astype(bool).all()), str(len(m)))
    cats = st.catalogue_table(an)
    check('catalogue covers the categories', cats.category.nunique() >= 11, str(sorted(cats.category.unique())))
    check('Step 7 table has label / property / category / window_span', all(c in res for c in (
        'label', 'property', 'category', 'window_span')) and res.label.notna().all())
    good = lab[lab.label.notna() & ~lab.label.str.startswith('unclear')]
    check('labels name the window', len(good) > 0 and good.label.str.contains(
        'window|at the token|whole series').all(), str(good.label.head(3).tolist()))
    r2 = lab.set_index('latent').loc[2]
    check('planted latent 2 (gyro spikes): gyro_norm, short / point, sharp transition or local peak',
          r2.channel == 'gyro_norm' and r2.window in ('short', 'point') and
          r2.category in ('sharp transition', 'level', 'amplitude'), str(r2.label))
    R0 = an.results[0]
    top = [R0['names'][i] for i in np.argsort(-R0['real'])[:8]]
    check('planted latent 0 (rising acc_norm): an acc_norm trend / shift / rate property in its top 8',
          any(p.split('[')[0] in ('trend_slope', 'level_shift', 'rate_of_change') and '[acc_norm,' in p for p in top),
          str(top))
    print('labels (vanilla UCI HAR fixture):')
    print(lab[['latent', 'path', 'label', 'confidence']].to_string())

    if os.path.isfile(os.path.join(fx, 'input', 'capture', 'gtn_PEMS-SF.h5')):
        an2, res2, lab2 = run_site(fx, 'gtn', 'PEMS-SF', 4, 'step', n_first=3, must=(0, 1, 2))
        ws = set(an2.ps_lab.meta.window)
        check('GTN PEMS-SF step tower: past-only and spec windows measured', {'past8', 'past32', 'spec'} <= ws,
              str(sorted(ws)))
        check('GTN PEMS-SF step tower: labels', res2.label.notna().all(), str(res2.label.head(3).tolist()))
        an3, res3, lab3 = run_site(fx, 'gtn', 'UCIHAR', 4, 'channel', n_first=3, must=(0, 1))
        check('GTN UCI HAR channel tower: labels over the whole channel series', lab3.label.notna().all(),
              str(lab3.label.head(3).tolist()))
    print('\n{} failed: {}'.format(len(FAILED), FAILED) if FAILED else '\nall checks passed')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
