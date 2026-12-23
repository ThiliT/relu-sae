"""Step A tests: statistics, naming rule, spike / step centring, causal handling, typical value, placebo.

Every test runs the REAL generated cell code (make_probe_notebooks) on the fake sites of run_fake_notebook.py.
Planted-response tests replace the model results (RES) with synthetic ones whose answer is known, then re-run the
generated response (RESP) and naming (LAT) cells.

    python test_step_a.py
"""
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_fake_notebook as h  # noqa: E402  (sets the paths and the Agg backend)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402

gen = h.gen
OUT = os.path.join(HERE, '_out', 'step_a')
UCI, CAUSAL, PEMS = h.DEFAULT_SITES
RESULTS = []


def check(name, cond, detail=''):
    RESULTS.append((name, bool(cond), detail))
    print('{} {}{}'.format('PASS' if cond else 'FAIL', name, ('  [' + detail + ']') if detail else ''))


def run(site, **over):
    res, ns, _ = h.run_site(*site, out_root=os.path.join(OUT, 'placebo' if over.get('PLACEBO') else 'real'),
                            overrides=over)
    bad = [r for r in res if not r['ok']]
    if bad:
        raise RuntimeError('cell {} failed:\n{}'.format(bad[0]['cell'], bad[0]['error']))
    return ns


# ----------------------------------------------------------------------------------------------------------------------
def test_stats(ns):
    """paired t / p equal scipy.stats.ttest_rel; BH equals a hand-worked example."""
    rng = np.random.default_rng(3)
    n, L = 40, 7
    e = rng.normal(0.05, 0.2, (n, L)); c = e + rng.normal(0.03, 0.1, (n, L))
    key = ('find', 'trend_up', 2)
    saved = {k: ns['RES'][key + (k,)] for k in ('edit', 'control')}
    try:
        ns['RES'][key + ('edit',)] = dict(whole=torch.tensor(e, dtype=torch.float64))
        ns['RES'][key + ('control',)] = dict(whole=torch.tensor(c, dtype=torch.float64))
        gm = ns['GM']['find']
        ns['GM']['find'] = [np.ones(n, bool)]
        s = ns['gstats']('find', 'trend_up', 2, 'whole')
        ns['GM']['find'] = gm
    finally:
        ns['RES'][key + ('edit',)], ns['RES'][key + ('control',)] = saved['edit'], saved['control']
    ref = stats.ttest_rel(e, c, axis=0)
    check('paired t equals scipy ttest_rel', np.allclose(s['t'][0], ref.statistic, atol=1e-8),
          'max |diff| {:.1e}'.format(np.abs(s['t'][0] - ref.statistic).max()))
    check('paired p equals scipy ttest_rel', np.allclose(s['p'][0], ref.pvalue, atol=1e-10))
    d_ref = (e - c).mean(0) / (e - c).std(0, ddof=1)
    check('d = mean / SD of the paired difference', np.allclose(s['d'][0], d_ref))
    q = ns['bh'](np.array([0.01, 0.04, 0.03, 0.005]))
    check('Benjamini-Hochberg hand example', np.allclose(q, [0.02, 0.04, 0.04, 0.02]), str(np.round(q, 4)))
    q2 = ns['bh'](np.array([[0.5, 0.001], [0.2, 0.9]]))
    check('BH keeps the shape and q >= p', q2.shape == (2, 2) and (q2 >= np.array([[0.5, 0.001], [0.2, 0.9]])).all())


# ----------------------------------------------------------------------------------------------------------------------
def planted(ns, plan=None, confound=None):
    """Synthetic model results with known answers -> the real RESP and LAT cells.

    plan: latent -> [(probe, size, rule)] (default: the step A plan below); confound: the CONFOUND map used for the
    names (default: none, so several properties are joined with "+")."""
    rng = np.random.default_rng(7)
    L = ns['L']
    probes = ns['PROBES']
    y = {s: ns['site'].y_true[ns['BASE'][s]] for s in ns['BASE']}
    STR = (0.1, 0.2, 0.3)                                          # planted effect per strength (typical = 1)
    spike = 'spike_acc_x' if 'spike_acc_x' in ns['PROBE'] else 'spike'
    plan = plan if plan is not None else {                         # latent -> list of (probe, size, rule)
        0: [('frequency_high', 1.0, 'all')],
        1: [],
        2: [('frequency_high', 1.0, 'all'), ('trend_up', 1.0, 'all')],
        3: [(n, 1.0, 'all') for n in ('amplitude', 'frequency_high', 'bandwidth_wide', 'periodic', 'trend_up')],
        4: [('frequency_high', 6.0, 'class0')],
        5: [('frequency_high', 1.0, 'shrinking')],
        6: [('frequency_high', 1.0, 'find_only')],
        7: [('frequency_high', 2.0, 'all')],                       # but too rarely active (CAN_NAME False)
        8: [(next(p['name'] for p in probes if not p['contrast'] and not p['local']), 2.0, 'control_reacts')],
        9: [(spike, 1.0, 'local')],
        10: [(spike, 1.0, 'local_spread')],
    }
    if len(plan) == 11:
        for j in range(11, L):                                     # many MI-train-only effects: false replication rate
            plan[j] = [('frequency_high', 1.0, 'find_only')]
    RES = {}
    for split in ns['BASE']:
        n = len(ns['BASE'][split])
        for p in probes:
            for k in range(3):
                e = rng.normal(0, 0.05, (n, L)); c = rng.normal(0, 0.05, (n, L)); c2 = rng.normal(0, 0.05, (n, L))
                far = np.zeros((n, L))
                for j, items in plan.items():
                    for name, size, rule in items:
                        if name != p['name']:
                            continue
                        v = size * STR[k]
                        if rule == 'shrinking':
                            v = size * STR[2 - k]
                        if rule == 'find_only' and split == 'confirm':
                            v = 0.0
                        if rule == 'class0':
                            e[:, j] += v * (y[split] == 0)
                            continue
                        if rule == 'control_reacts':
                            e[:, j] += v; c[:, j] += 0.6 * v
                            continue
                        if rule == 'local_spread':
                            far[:, j] += v
                        if rule == 'level_only':                    # the same-area bump gives the same response
                            c2[:, j] += v
                        e[:, j] += v
                cast = lambda a: torch.tensor(a, dtype=torch.float32).half()  # noqa: E731
                common = dict(fit=0.9, flips=0.0)
                RES[(split, p['name'], k, 'edit')] = dict(near=cast(e), whole=cast(e), far=cast(far), peak=cast(e),
                                                          **common)
                RES[(split, p['name'], k, 'control')] = dict(near=cast(c), whole=cast(c), far=cast(np.zeros((n, L))),
                                                             peak=cast(c), **common)
                if 'control2' in p:
                    RES[(split, p['name'], k, 'control2')] = dict(near=cast(c2), whole=cast(c2),
                                                                  far=cast(np.zeros((n, L))), peak=cast(c2), **common)
    ns['RES'] = RES
    ns['CONFOUND'] = confound if confound is not None else {}
    ns['REAL'] = {}                                                # no real-data check results for planted latents
    ns['typical'] = np.ones(L)
    ns['EDIT_ONLY'] = np.zeros(L, bool)
    ns['CAN_NAME'] = np.ones(L, bool); ns['CAN_NAME'][7] = False
    ns['offd'] = ns['offd'].assign(far_from_training_data=False)
    for cell in (gen.RESP, gen.LAT):
        exec(compile(cell, '<planted>', 'exec'), ns)
    return ns['BYLAT'].set_index('latent'), plan


def test_planted(ns):
    B, plan = planted(ns)
    freq = ns['PROBE']['frequency_high']['property']
    trend = ns['PROBE']['trend_up']['property']
    sharp = 'Sharp transition'
    got = lambda j: B.loc[j, 'name'] if j in B.index else None  # noqa: E731
    check('frequency-only latent -> "{}"'.format(freq), got(0) == freq, str(got(0)))
    lab0 = B.loc[0, 'label'] if 0 in B.index else ''
    check('... direction: rises when fast', lab0.startswith('rises when ' + ns['PROBE']['frequency_high']['when']), lab0)
    check('noise-only latent -> no name', got(1) is None, str(got(1)))
    check('frequency + trend -> "P + Q"', got(2) in ('{} + {}'.format(freq, trend), '{} + {}'.format(trend, freq)),
          str(got(2)))
    check('5 properties -> general', 3 in B.index and bool(B.loc[3, 'general']), str(got(3)))
    w = ns['site'].class_names[0]
    # step F: the user does not want activities shown; the group is kept only in the CSV column groups_only
    check('responds in one group only -> named, no activity in the label, groups_only set',
          got(4) == freq and w not in B.loc[4, 'label'] and bool(B.loc[4, 'groups_only']),
          B.loc[4, 'label'] if 4 in B.index else 'not named')
    check('does not grow with strength -> no name', got(5) is None, str(got(5)))
    fo = [6] + list(range(11, ns['L']))                            # MI-train-only effects (absent on MI-test)
    n_fo = sum(got(j) is not None for j in fo)
    F = ns['FULL']
    f = F[F.latent.isin(fo) & (F.probe == 'frequency_high')]
    old_rule = f[f.size_ok & f.clear & f.dose_ok & (np.sign(f.effect_confirm) == np.sign(f.effect))
                 & (f.p_confirm < 0.01)].latent.nunique()             # replication without the correction
    check('not seen again on MI-test -> named in at most ~2% of {} latents'.format(len(fo)),
          n_fo <= max(1, round(0.02 * len(fo))), 'named {} (uncorrected rule would name {})'.format(n_fo, old_rule))
    check('too rarely active -> no name', got(7) is None, str(got(7)))
    check('control also reacts -> named with note', 8 in B.index and 'also reacts to the control' in B.loc[8, 'note'],
          '{} | {}'.format(got(8), B.loc[8, 'note'] if 8 in B.index else ''))
    check('local response at the edit -> "{}"'.format(sharp), got(9) == sharp and 'spread' not in B.loc[9, 'note'],
          '{} | {}'.format(got(9), B.loc[9, 'note'] if 9 in B.index else ''))
    check('local response spread over the sample -> note', 10 in B.index and 'spread over' in B.loc[10, 'note'],
          '{} | {}'.format(got(10), B.loc[10, 'note'] if 10 in B.index else ''))
    others = sorted(set(B.index) - set(range(11)) - set(fo))
    check('no other latent named (false positives)', not others, str(others))
    full = ns['FULL']
    check('full table: latents x probes x groups rows', len(full) == ns['L'] * len(ns['PROBES']) * len(ns['GROUPS']),
          str(len(full)))


# ----------------------------------------------------------------------------------------------------------------------
def test_centring(ns, causal):
    """spike: with the unedited sample's mean the far tokens do not change (causal: nothing before the spike)."""
    p = ns['PROBE']['spike_acc_x'] if 'spike_acc_x' in ns['PROBE'] else ns['PROBE']['spike']
    idx = ns['BASE']['find'][:16]
    x0, t0 = ns['site'].x_raw[idx], ns['T0']['find'][:16]
    y = ns['make_edit'](x0, p, p['strengths'][-1], t0, 0)
    a0, a1 = ns['runner'].acts(x0), ns['runner'].acts(y)
    f0, _ = ns['encode'](a0)
    f_own, _ = ns['encode'](a1)
    f_keep, _ = ns['encode'](a1, a0.mean(1))
    T = ns['T']
    tt = np.arange(T)[None, :]
    if causal:
        unaffected = tt < t0[:, None] - 1                        # causal: tokens before the spike cannot see it
    else:
        unaffected = np.abs(tt - t0[:, None]) > 6                # fake model sees +-4 steps, the spike +-1
    d_own = (f_own - f0).abs().numpy()[unaffected]
    d_keep = (f_keep - f0).abs().numpy()[unaffected]
    check('{}: own-mean centring shifts tokens away from the spike'.format('causal' if causal else 'bidirectional'),
          d_own.max() > 1e-3, 'max {:.3g}'.format(d_own.max()))
    check('{}: original-mean centring leaves them unchanged'.format('causal' if causal else 'bidirectional'),
          d_keep.max() < 1e-4, 'max {:.3g}'.format(d_keep.max()))
    near_change = (f_keep - f0).abs().numpy()[~unaffected].max()
    check('{}: the response near the spike is kept'.format('causal' if causal else 'bidirectional'),
          near_change > 1e-3, 'max {:.3g}'.format(near_change))


def test_causal(ns):
    T, FAR_MIN = ns['T'], ns['FAR_MIN']
    t0 = np.concatenate(list(ns['T0'].values()))
    check('causal: t0 <= T - FAR_MIN - 4', t0.max() < T - FAR_MIN - 4 + 1, 'max t0 {} (T {}, FAR_MIN {})'.format(
        t0.max(), T, FAR_MIN))
    mn, mf = ns['masks'](t0)
    mn, mf = mn.numpy().astype(bool), mf.numpy().astype(bool)
    first_near = mn.argmax(1)
    check('causal: near starts at t0 - 1', (first_near == t0 - 1).all())
    check('causal: far is only after the edit and never empty',
          mf.any(1).all() and (np.where(mf, np.arange(T)[None, :], T).min(1) == t0 + FAR_MIN).all())


def test_bidirectional_t0(ns):
    t0 = np.concatenate(list(ns['T0'].values()))
    check('bidirectional: t0 range unchanged (24 .. T-24)', t0.min() >= 24 and t0.max() < ns['T'] - 24)


def test_typical(ns):
    E, C, N0 = ns['EDIT_ONLY'], ns['CAN_NAME'], ns['N_ACTIVE_ORIG']
    check('edit-only latents were rare on unedited samples', (N0[E] < ns['MIN_ACTIVE']).all())
    check('a latent can be named only if active enough or edit-only',
          (C == ((N0 >= ns['MIN_ACTIVE']) | E)).all())
    named = set(ns['R'].latent)
    check('no responding latent that is not allowed a name', not (named & set(np.flatnonzero(~C))))
    check('typical values finite for every nameable latent', np.isfinite(ns['typical'][C]).all())


# ----------------------------------------------------------------------------------------------------------------------
def main():
    try:
        real = {s: run(s) for s in (UCI, CAUSAL, PEMS)}
        print('\n-- statistics'); test_stats(real[UCI])
        print('\n-- typical value / activity'); [test_typical(ns) for ns in real.values()]
        print('\n-- centring of spike / step'); test_centring(real[UCI], False); test_centring(real[CAUSAL], True)
        test_centring(real[PEMS], False)
        print('\n-- causal handling'); test_causal(real[CAUSAL]); test_bidirectional_t0(real[UCI])
        print('\n-- placebo')
        for s in (UCI, CAUSAL, PEMS):
            pl = run(s, PLACEBO=True)
            n_real, n_pl = real[s]['NAME_COUNTS']['named'], pl['NAME_COUNTS']['named']
            check('placebo {}: names {} vs real {}'.format(gen.site_name(*s), n_pl, n_real),
                  n_pl <= max(1, 0.05 * n_real))
            check('placebo {}: files in the placebo folder'.format(gen.site_name(*s)),
                  pl['OUT'].endswith('placebo') and os.path.exists(os.path.join(pl['OUT'], 'name_counts.json')))
        print('\n-- planted responses (UCI HAR fake site)'); test_planted(run(UCI))
        print('\n-- planted responses (PEMS-SF fake site)'); test_planted(run(PEMS))
        print('\n-- all 22 notebooks')
        cells = [gen.build(*s) for s in gen.SITES]
        txt = [''.join(''.join(c['source']) for c in nb['cells']) for nb in cells]
        check('22 notebooks build (PEMS-SF wording checks inside build pass)', len(cells) == 22)
        check('new settings in every notebook', all('Q_FDR = 0.05' in t and 'PLACEBO = False' in t and
                                                    'MIN_ACTIVE = 50' in t for t in txt))
        check('old z thresholds gone', not any('Z_MIN' in t or 'Z_CHECK' in t for t in txt))
    except Exception:
        traceback.print_exc()
        RESULTS.append(('exception', False, ''))
    n_bad = sum(not ok for _, ok, _ in RESULTS)
    print('\n{} checks, {} failed'.format(len(RESULTS), n_bad))
    return 1 if n_bad else 0


if __name__ == '__main__':
    sys.exit(main())
