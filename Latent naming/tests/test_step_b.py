"""Step B tests: probes and controls (one probe per mirror pair, amplitude contrast, spike controls, PEMS-SF seasonality
control, control check, "P or Q" names, spikes that must pass both controls).

Probe tests run the generated cells up to the control check on the fake UCI HAR and PEMS-SF sites of
run_fake_notebook.py: the probes and their controls depend only on the data, not on the model. The strengths were tuned
on the real raw series in step B (target change 0.5-3 natural SD); that real-data check is no longer part of the tests.
Planted-response tests reuse test_step_a.planted (synthetic model results -> the real RESP and LAT cells).

    python test_step_b.py
"""
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_fake_notebook as h  # noqa: E402
import test_step_a as ta  # noqa: E402

import numpy as np  # noqa: E402

gen = h.gen
OUT = os.path.join(HERE, '_out', 'step_b')
UCI, CAUSAL, PEMS = h.DEFAULT_SITES
check, RESULTS = ta.check, ta.RESULTS
CTRL_CELL = 'import sae_standard as st'          # first line of the control-check cell

EXPECTED = {
    'UCIHAR': ['amplitude', 'frequency_high', 'frequency_slower_motion', 'phase_gyro_lag', 'phase_gyro_lead',
               'bandwidth_wide', 'periodic', 'trend_up', 'spike_acc_x', 'spike_gyro_x', 'step_acc_x'],
    'PEMS-SF': ['amplitude', 'frequency_high', 'phase_later', 'phase_group_later', 'bandwidth_wide', 'periodic',
                'seasonality_up', 'seasonality_down', 'trend_up', 'spike', 'step_up'],
}
CONTRAST = {'amplitude', 'frequency_high', 'bandwidth_wide', 'periodic', 'trend_up', 'phase_later'}


def run_probes(site):
    res, ns, _ = h.run_site(*site, out_root=os.path.join(OUT, 'probes'), stop_after=CTRL_CELL, small=False)
    bad = [r for r in res if not r['ok']]
    if bad:
        raise RuntimeError('cell {} failed:\n{}'.format(bad[0]['cell'], bad[0]['error']))
    return ns


# ----------------------------------------------------------------------------------------------------------------------
def test_probe_list(ns, dataset):
    names = [p['name'] for p in ns['PROBES']]
    check('{}: probe list (mirror pairs removed)'.format(dataset), names == EXPECTED[dataset], str(names))
    check('{}: no "_low" / "_down" mirror of a contrast probe'.format(dataset),
          not any(n.endswith(('_low', '_slow', '_narrow', '_aperiodic', '_earlier')) for n in names)
          and 'trend_down' not in names)
    con = {p['name'] for p in ns['PROBES'] if p['contrast']}
    check('{}: contrast probes'.format(dataset), con == CONTRAST & set(names), str(sorted(con)))
    check('{}: every probe has a target property (or None by construction)'.format(dataset),
          all('target' in p for p in ns['PROBES']))


def sample(ns, n=64):
    idx = ns['BASE']['find'][:n]
    return ns['site'].x_raw[idx].astype(np.float64), ns['T0']['find'][:n]


def test_amplitude_contrast(ns, dataset):
    """x k against x (2 - k): the edit and the control change the motion / swing by the same amount, opposite sign."""
    x, t0 = sample(ns)
    p = ns['PROBE']['amplitude']
    for s in p['strengths']:
        y = ns['make_edit'](x, p, s, t0, 1).astype(np.float64)
        z = ns['make_control'](x, y, p, s, t0, 1).astype(np.float64)
        dy, dz = y - x, z - x
        ry = np.sqrt((dy ** 2).sum((1, 2))); rz = np.sqrt((dz ** 2).sum((1, 2)))
        # tolerance 10%: on PEMS-SF occupancy is clipped to its range, which trims the larger swing a little
        ok = (ry > 0).all() and np.median(np.abs(ry / np.maximum(rz, 1e-12) - 1)) < 0.10
        cos = (dy * dz).sum((1, 2)) / np.maximum(ry * rz, 1e-12)
        check('{}: amplitude x {} vs x {}: equal change sizes, opposite directions'.format(dataset, s, round(2 - s, 2)),
              ok and np.median(cos) < -0.95,
              'median size ratio {:.3f}, median cos {:.3f}'.format(np.median(ry / np.maximum(rz, 1e-12)),
                                                                     np.median(cos)))


def test_spike_controls(ns, dataset):
    """control: a wide bump with the spike's ENERGY; control2: a wide bump with the spike's AREA (same place)."""
    x, t0 = sample(ns)
    for p in ns['PROBES']:
        if 'control2' not in p:
            continue
        s = p['strengths'][-1]
        y = ns['make_edit'](x, p, s, t0, 1).astype(np.float64)
        z = ns['make_control'](x, y, p, s, t0, 1).astype(np.float64)
        z2 = ns['make_control2'](x, p, s, t0, 1).astype(np.float64)
        dy, dz, dz2 = y - x, z - x, z2 - x
        e = lambda d: (d ** 2).sum((1, 2))  # noqa: E731
        a = lambda d: d.sum((1, 2))  # noqa: E731
        re = np.median(np.abs(e(dz) / e(dy) - 1)); ra = np.median(np.abs(a(dz2) / a(dy) - 1))
        check('{} {}: control has the spike\'s energy'.format(dataset, p['name']), re < 0.05, 'median rel diff {:.3f}'
              .format(re))
        check('{} {}: control2 has the spike\'s area'.format(dataset, p['name']), ra < 0.05, 'median rel diff {:.3f}'
              .format(ra))
        peak = lambda d: np.abs(d).max((1, 2))  # noqa: E731
        check('{} {}: both bumps are lower than the spike (gentle)'.format(dataset, p['name']),
              np.median(peak(dz) / peak(dy)) < 0.8 and np.median(peak(dz2) / peak(dy)) < 0.8,
              'peak ratios {:.2f}, {:.2f}'.format(np.median(peak(dz) / peak(dy)), np.median(peak(dz2) / peak(dy))))
        cen = lambda d: (np.abs(d).sum(2) * np.arange(ns['T'])).sum(1) / np.abs(d).sum((1, 2))  # noqa: E731
        check('{} {}: the bumps are centred on the spike'.format(dataset, p['name']),
              np.median(np.abs(cen(dz) - t0)) < 1.5 and np.median(np.abs(cen(dz2) - t0)) < 1.5)


def test_ref_off(ns):
    """PEMS-SF seasonality control: a day pattern uncorrelated with the real average day, same size, per sensor."""
    REF, OFF = ns['REF'].astype(np.float64), ns['REF_OFF'].astype(np.float64)
    rc = REF - REF.mean(0, keepdims=True)
    oc = OFF - OFF.mean(0, keepdims=True)
    corr = (rc * oc).sum(0) / np.maximum(np.sqrt((rc ** 2).sum(0) * (oc ** 2).sum(0)), 1e-12)
    size = np.sqrt((oc ** 2).sum(0) / np.maximum((rc ** 2).sum(0), 1e-12))
    live = (rc ** 2).sum(0) > 1e-10
    check('PEMS-SF: REF_OFF uncorrelated with the average day (every sensor)', np.abs(corr[live]).max() < 1e-6,
          'max |corr| {:.1e} over {} sensors'.format(np.abs(corr[live]).max(), live.sum()))
    check('PEMS-SF: REF_OFF the same size as the average day', np.abs(size[live] - 1).max() < 1e-6)


# ----------------------------------------------------------------------------------------------------------------------
def test_planted_b(ns):
    """ "P or Q": a latent passing P and Q whose probes confound each other; "P" when Q's probe is not passed;
    a spike that passes only the same-energy bump (and not the same-area bump) is not named."""
    spike = 'spike_acc_x' if 'spike_acc_x' in ns['PROBE'] else 'spike'
    freq, trend = ns['PROBE']['frequency_high']['property'], ns['PROBE']['trend_up']['property']
    amp = ns['PROBE']['amplitude']['property']
    plan = {0: [('frequency_high', 1.0, 'all'), ('trend_up', 1.0, 'all')],          # confounded pair -> "or"
            1: [('frequency_high', 1.0, 'all')],                                      # P alone (Q not passed) -> "P"
            2: [(spike, 1.0, 'level_only')],                                          # same response to the area bump
            3: [(spike, 1.0, 'local')],                                               # passes both -> named
            4: [('frequency_high', 1.0, 'all'), ('amplitude', 1.0, 'all')],           # not confounded -> "+"
            5: []}
    B, _ = ta.planted(ns, plan, confound={freq: {trend}, trend: set(), amp: set()})
    got = lambda j: B.loc[j, 'name'] if j in B.index else None  # noqa: E731
    check('confounded pair -> "P or Q"', got(0) in ('{} or {}'.format(freq, trend), '{} or {}'.format(trend, freq)),
          str(got(0)))
    check('P passed, its confound Q not passed -> "P"', got(1) == freq, str(got(1)))
    check('spike passing only the same-energy bump -> not named', got(2) is None, str(got(2)))
    lo = ns['LEVEL_ONLY']
    check('... and listed in the spike level-only table', len(lo) and 2 in set(lo.latent), str(lo.head()))
    check('... and not counted as responding on its peaks only', 2 not in set(ns['PEAK'].latent),
          str(sorted(set(ns['PEAK'].latent))))
    check('spike passing both bumps -> "Sharp transition"', got(3) == 'Sharp transition', str(got(3)))
    check('unconfounded pair -> "P + Q"', got(4) in ('{} + {}'.format(freq, amp), '{} + {}'.format(amp, freq)),
          str(got(4)))
    check('name counts report the "P or Q" latents', ns['NAME_COUNTS']['p_or_q'] == 1, str(ns['NAME_COUNTS']))
    F = ns['FULL']
    check('full table has passes_control2 for the spike only',
          F[F.probe == spike].passes_control2.notna().all() and F[F.probe != spike].passes_control2.isna().all()
          if spike == 'spike' else F[F.probe.str.startswith('spike')].passes_control2.notna().all())


# ----------------------------------------------------------------------------------------------------------------------
def main():
    try:
        probes = {}
        for site in (UCI, PEMS):
            print('\n-- {} probes and controls (fake site)'.format(site[0]))
            ns = probes[site[0]] = run_probes(site)
            test_probe_list(ns, site[0])
            test_amplitude_contrast(ns, site[0])
            test_spike_controls(ns, site[0])
        print('\n-- PEMS-SF seasonality control'); test_ref_off(probes['PEMS-SF'])
        print('\n-- planted responses (UCI HAR fake site)'); test_planted_b(ta.run(UCI))
        print('\n-- planted responses (PEMS-SF fake site)'); test_planted_b(ta.run(PEMS))
        print('\n-- all three fake sites run top to bottom')
        for site in (UCI, CAUSAL, PEMS):
            res, _, _ = h.run_site(*site, out_root=os.path.join(OUT, 'fake'))
            n_code = len([c for c in gen.build(*site)['cells'] if c['cell_type'] == 'code'])
            bad = [r for r in res if not r['ok']]
            check('{}: {} cells run'.format(gen.site_name(*site), n_code), not bad and len(res) == n_code,
                  bad[0]['error'][-300:] if bad else '')
    except Exception:
        traceback.print_exc()
        RESULTS.append(('exception', False, ''))
    n_bad = sum(not ok for _, ok, _ in RESULTS)
    print('\n{} checks, {} failed'.format(len(RESULTS), n_bad))
    return 1 if n_bad else 0


if __name__ == '__main__':
    sys.exit(main())
