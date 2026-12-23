"""Step D tests: real-data check of every named latent (section 9) and the naming check (section 13).

* planted answers: synthetic activations / latents / token properties whose verdicts are known, run through the real
  generated cells (RDC, NC_CELL): named correctly, removed by centring, not in model, lost by SAE, missed by naming,
  not specific, not checkable; per-sample statuses confirmed / wrong direction / not confirmed / not checkable;
* the per-sample check works on samples (window means), not tokens;
* the direction each probe predicts (control check, whole sample) agrees with the token measure of section 9;
* names: "(not confirmed on real data)", "(wrong direction on real data)", UCI HAR "Sharp transition or local trend";
* the three fake sites run every cell.

    python test_step_d.py
"""
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_fake_notebook as h  # noqa: E402
import test_step_a as ta  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

gen = h.gen
OUT = os.path.join(HERE, '_out', 'step_d')
UCI, CAUSAL, PEMS = h.DEFAULT_SITES
check, RESULTS = ta.check, ta.RESULTS


def run(site):
    res, ns, _ = h.run_site(*site, out_root=OUT)
    n_code = len([c for c in gen.build(*site)['cells'] if c['cell_type'] == 'code'])
    bad = [r for r in res if not r['ok']]
    check('{}: all {} cells run'.format(gen.site_name(*site), n_code), not bad and len(res) == n_code,
          bad[0]['error'][-400:] if bad else '')
    if bad:
        raise RuntimeError('cell {} failed'.format(bad[0]['cell']))
    return ns


# ----------------------------------------------------------------------------------------------------------------------
def planted_nc(ns):
    """Synthetic data with known answers -> the generated RDC and NC cells (PEMS-SF namespace: 7 checkable families)."""
    rng = np.random.default_rng(11)
    nw, Tt, d, L = 400, 32, 16, 40
    N = nw * Tt
    q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    Wd = np.zeros((L, d))
    Wd[:11, :12] = q[:11]                                     # latents 0-10: orthonormal directions in dims 0-11
    v = rng.normal(size=(L - 11, 12))
    Wd[11:, :12] = v / np.linalg.norm(v, axis=1, keepdims=True)
    fam = dict(amp='Amplitude', freq='Frequency', ph='Phase', bw='Bandwidth',
               per='Periodicity', sea='Seasonality', tr='Trend')

    def split(seed):
        r = np.random.default_rng(seed)
        f = np.maximum(r.normal(size=(N, L)) - 0.3, 0)
        f[:, 11:] *= 0.2                                      # the other latents are weak
        cen = f @ Wd
        cen[:, 12:] = r.normal(size=(N, 4)) * np.array([1.0, 0.5, 0.5, 0.5])   # dims the decoder cannot make
        hidden = r.normal(size=N)
        raw = cen.copy()
        raw[:, 14] += hidden                                  # only in the original activations (centring removes it)
        e = lambda: 0.05 * r.normal(size=N)  # noqa: E731
        props = {fam['amp']: f[:, 0] + f[:, 1] + f[:, 2] + e(), fam['freq']: hidden, fam['bw']: r.normal(size=N),
                 fam['per']: cen[:, 12].copy(), fam['tr']: f[:, 3] + f[:, 4] + f[:, 5] + e(),
                 fam['ph']: f[:, 6] + f[:, 8] + e(), fam['sea']: f[:, 9] + f[:, 10] + e()}
        return dict(idx=np.arange(nw), y=np.zeros(nw, int), raw=raw.astype(np.float32), cen=cen.astype(np.float32),
                    f=f.astype(np.float32), fw=f.reshape(nw, Tt, L).mean(1).astype(np.float32),
                    win=np.repeat(np.arange(nw), Tt), props=props,
                    pw={k: v_.reshape(nw, Tt).mean(1) for k, v_ in props.items()})

    R = pd.DataFrame([(0, 'amplitude', fam['amp'], 1), (1, 'amplitude', fam['amp'], -1), (2, 'amplitude', fam['amp'], 1),
                      (20, 'trend_up', fam['tr'], 1), (21, 'trend_up', fam['tr'], 1),
                      (3, 'phase_later', fam['ph'], 1), (4, 'phase_later', fam['ph'], 1),
                      (5, 'phase_later', fam['ph'], 1), (6, 'phase_later', fam['ph'], 1),
                      (9, 'seasonality_up', fam['sea'], 1), (10, 'seasonality_up', fam['sea'], 1),
                      (30, 'spike', 'Sharp transition', 1)], columns=['latent', 'probe', 'property', 'effect'])
    R = R.assign(d=1.0, passing='all', effect=R.effect * 0.3)
    measure = {p: m for p, (m, _) in ns['NC_PROPS'].items()}
    CT = pd.DataFrame([dict(probe=pr, vs='control', measured=measure[fm], strength=3, diff_sd=1.0)
                       for pr, fm in R.drop_duplicates('probe')[['probe', 'property']].itertuples(index=False)
                       if fm in measure])
    ns.update(NC={'lab': split(1), 'chk': split(2)}, R=R, CTRL_TAB=CT, W_dec=torch.tensor(Wd, dtype=torch.float32),
              b_dec=torch.zeros(d), SCALE=1.0, L=L, N_RANDOM=10, R_MIN=0.10, DROP_MIN=0.01, GENERAL_N=4)
    for cell in (gen.RDC, gen.NC_CELL):
        exec(compile(cell, '<planted>', 'exec'), ns)
    return ns, fam


def test_planted(ns):
    ns, fam = planted_nc(ns)
    V = ns['NCHK'].set_index('property')
    want = {fam['amp']: 'named correctly', fam['freq']: 'removed by centring', fam['bw']: 'not in model',
            fam['per']: 'lost by SAE', fam['tr']: 'missed by naming', fam['ph']: 'not specific',
            fam['sea']: 'named correctly', 'Sharp transition': 'not checkable'}
    for p, v in want.items():
        check('planted {} -> "{}"'.format(p, v), V.loc[p, 'verdict'] == v,
              '{} (drop {:.3f}, random {:.3f}, p95 {:.3f}; R2 {:.2f}/{:.2f}/{:.2f})'.format(
                  V.loc[p, 'verdict'], V.loc[p, 'r2_drop_named'], V.loc[p, 'r2_drop_random'],
                  V.loc[p, 'r2_drop_random_p95'], V.loc[p, 'r2_original'], V.loc[p, 'r2_centred'],
                  V.loc[p, 'r2_reconstruction']))
    a = V.loc[fam['amp']]
    check('random latents of the same firing frequency: small drop', a.r2_drop_random < 0.2 * a.r2_drop_named,
          'named {:.3f}, random {:.3f}'.format(a.r2_drop_named, a.r2_drop_random))
    check('R2 drop reported next to every checked verdict',
          V[V.verdict.isin(['named correctly', 'missed by naming', 'not specific'])].r2_drop_named.notna().all() and
          list(V.columns[:3]) == ['verdict', 'r2_drop_named', 'r2_drop_random'], str(list(V.columns[:4])))
    check('"not specific" names the property that drops more', V.loc[fam['ph'], 'also_drops'].startswith(fam['tr']),
          V.loc[fam['ph'], 'also_drops'])
    RC = ns['RC'].set_index(['latent', 'property'])
    st_ = lambda j, p: RC.loc[(j, p), 'status']  # noqa: E731
    check('per-sample check: latent that follows its property -> confirmed', st_(0, fam['amp']) == 'confirmed',
          st_(0, fam['amp']))
    check('per-sample check: opposite sign -> wrong direction', st_(1, fam['amp']) == 'wrong direction',
          st_(1, fam['amp']))
    check('per-sample check: unrelated latent -> not confirmed', st_(20, fam['tr']) == 'not confirmed',
          st_(20, fam['tr']))
    check('per-sample check: no real-data measure -> not checkable', st_(30, 'Sharp transition') == 'not checkable')
    check('per-sample check counts samples (400), not tokens (12800)',
          (ns['RC'].loc[ns['RC'].status != 'not checkable', 'n_samples'] == 400).all(),
          str(ns['RC'].n_samples.unique()))
    check('per-sample check: BH q >= p', (ns['RC'].q.dropna() >= ns['RC'].p[ns['RC'].q.notna()] - 1e-12).all())


def test_direction(ns, tag):
    """the probe's predicted direction (control check, whole sample) matches the token measure of section 9."""
    x, t0 = ns['site'].x_raw[ns['BASE']['find'][:40]], ns['T0']['find'][:40]
    bad, n = [], 0
    for p in ns['PROBES']:
        if p['property'] not in ns['NC_PROPS'] or p['local']:
            continue
        sgn = ns['probe_sign'](p['name'], ns['NC_PROPS'][p['property']][0])
        if sgn == 0:
            continue
        s = p['strengths'][-1]
        y = ns['make_edit'](x, p, s, t0, 5)
        z = ns['make_control'](x, y, p, s, t0, 5)
        a, b = ns['token_props'](y)[p['property']], ns['token_props'](z)[p['property']]
        diff = np.nanmean(np.nanmean(a, 1) - np.nanmean(b, 1))
        n += 1
        if not np.sign(diff) == sgn:
            bad.append('{} ({:+.3g} vs {:+d})'.format(p['name'], diff, sgn))
    check('{}: token measures move the way the control check predicts ({} probes)'.format(tag, n), not bad,
          ', '.join(bad))


def test_names():
    ns = ta.run(UCI)
    freq = ns['PROBE']['frequency_high']['property']
    plan = {0: [('frequency_high', 1.0, 'all')], 1: [('frequency_high', 1.0, 'all')], 2: [('step_acc_x', 1.0, 'local')],
            3: [('step_acc_x', 1.0, 'local'), ('spike_acc_x', 1.0, 'local')], 4: []}
    B, _ = ta.planted(ns, plan)
    got = lambda j: B.loc[j, 'name'] if j in B.index else None  # noqa: E731
    check('UCI HAR: step-only latent -> "Sharp transition or local trend"', got(2) == 'Sharp transition or local trend',
          str(got(2)))
    check('... and the label says so', 'or a local trend' in B.loc[2, 'label'] if 2 in B.index else False,
          B.loc[2, 'label'] if 2 in B.index else '')
    check('UCI HAR: step + spike latent -> "Sharp transition" (the spike rules out a local trend)',
          got(3) == 'Sharp transition', str(got(3)))
    ns['REAL'] = {(0, freq): 'not confirmed', (1, freq): 'wrong direction'}
    exec(compile(gen.LAT, '<names>', 'exec'), ns)
    B = ns['BYLAT'].set_index('latent')
    check('not confirmed -> "P (not confirmed on real data)"', B.loc[0, 'name'] == freq + ' (not confirmed on real data)',
          B.loc[0, 'name'])
    check('wrong direction -> "P (wrong direction on real data)"',
          B.loc[1, 'name'] == freq + ' (wrong direction on real data)', B.loc[1, 'name'])
    check('real_data column lists every property', B.loc[0, 'real_data'] == '{}: not confirmed'.format(freq) and
          'not checkable' in B.loc[2, 'real_data'], '{} | {}'.format(B.loc[0, 'real_data'], B.loc[2, 'real_data']))
    check('name counts report the real-data results', ns['NAME_COUNTS']['not_confirmed'] == 1 and
          ns['NAME_COUNTS']['wrong_direction'] == 1, str(ns['NAME_COUNTS']))


# ----------------------------------------------------------------------------------------------------------------------
def main():
    try:
        sites = {}
        print('\n-- fake sites, every cell')
        for site in (UCI, CAUSAL, PEMS):
            sites[site] = run(site)
            ns = sites[site]
            check('{}: real_data_check.csv and naming_check.csv saved'.format(gen.site_name(*site)),
                  all(os.path.exists(os.path.join(ns['OUT'], f)) for f in ('real_data_check.csv', 'naming_check.csv')))
            check('{}: every property has a verdict'.format(gen.site_name(*site)),
                  list(ns['NCHK'].property) == ns['PROPERTIES'] and ns['NCHK'].verdict.notna().all())
        print('\n-- direction of the token measures'); test_direction(sites[UCI], 'UCI HAR')
        test_direction(sites[PEMS], 'PEMS-SF')
        print('\n-- planted naming check'); test_planted(sites[PEMS])
        print('\n-- names'); test_names()
    except Exception:
        traceback.print_exc()
        RESULTS.append(('exception', False, ''))
    n_bad = sum(not ok for _, ok, _ in RESULTS)
    print('\n{} checks, {} failed'.format(len(RESULTS), n_bad))
    return 1 if n_bad else 0


if __name__ == '__main__':
    sys.exit(main())
