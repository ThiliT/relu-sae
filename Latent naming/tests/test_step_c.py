"""Step C tests: plain names, readable plots, ordered latents, SAE accuracy section, section numbering.

Runs the generated notebooks on the three fake sites of run_fake_notebook.py and checks the figures and tables the
cells leave behind (PIC_FIG, CTRL_FIG, BAR_FIG, HEAT_FIG, PROBE_FIG, REAL_FIG, HEAT_LATENTS, SHOW, ACC). The SAE accuracy numbers are
recomputed independently with numpy (float64) from the fake SAE's weights.

    python test_step_c.py
"""
import os
import re
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_fake_notebook as h  # noqa: E402
import test_step_a as ta  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

gen = h.gen
OUT = os.path.join(HERE, '_out', 'step_c')
check, RESULTS = ta.check, ta.RESULTS
NUM = re.compile(r'^-?\d+\.\d\d$')
CODE_WORDS = ('_', 'gyro', 'body_acc', 'total_acc')          # must not appear in plain names / plot labels


def run(site):
    res, ns, _ = h.run_site(*site, out_root=OUT)
    bad = [r for r in res if not r['ok']]
    if bad:
        raise RuntimeError('cell {} failed:\n{}'.format(bad[0]['cell'], bad[0]['error']))
    return ns


def plain(text):
    return not any(w in text for w in CODE_WORDS)


# ----------------------------------------------------------------------------------------------------------------------
def test_accuracy(ns, tag):
    """section 2: every number recomputed independently (numpy, float64) from the frozen SAE."""
    sw, site, A = ns['an'].sw, ns['site'], ns['ACC']
    idx = ns['acc_idx']
    check('{}: accuracy on MI-test samples only'.format(tag), (site.mi_split[idx] == 1).all() and len(idx) ==
          min(ns['N_ACC'], int((site.mi_split == 1).sum())))
    raw = site.load_acts(idx).astype(np.float64)
    n, T, d = raw.shape
    c = sw.center(torch.as_tensor(raw, dtype=torch.float32)).double().numpy().reshape(-1, d)
    W_e, b_e = sw.model.W_enc.double().numpy(), sw.model.b_enc.double().numpy()
    W_d, b_d = sw.model.W_dec.double().numpy(), sw.model.b_dec.double().numpy()
    sc = float(sw.scale)
    f = np.maximum(c * sc @ W_e + b_e, 0)
    xh = (f @ W_d + b_d) / sc
    sse = ((c - xh) ** 2).sum()
    r2 = raw.reshape(-1, d)
    ref = dict(mse=sse / c.size, ve_centred=1 - sse / ((c - c.mean(0)) ** 2).sum(),
               ve_full=1 - sse / ((r2 - r2.mean(0)) ** 2).sum())
    for k, v in ref.items():
        check('{}: {} = {:.5g} (independent: {:.5g})'.format(tag, k, A[k], v), np.isclose(A[k], v, rtol=1e-4))
    # the training code's units: val_recon_loss is the squared error per token summed over dims, on scaled inputs
    recon_loss = ((c * sc - xh * sc) ** 2).sum(1).mean()
    check('{}: MSE = val_recon_loss / (d_in x scale^2)'.format(tag), np.isclose(A['mse'], recon_loss / (d * sc ** 2),
                                                                                  rtol=1e-4))
    act = f > 1e-6
    l0 = act.sum(1)
    check('{}: L0 mean / median / p10 / p90'.format(tag),
          np.isclose(A['l0_mean'], l0.mean(), rtol=2e-3) and abs(A['l0_median'] - np.median(l0)) <= 1
          and abs(A['l0_p10'] - np.percentile(l0, 10)) <= 1 and abs(A['l0_p90'] - np.percentile(l0, 90)) <= 1,
          '{:.2f} vs {:.2f}'.format(A['l0_mean'], l0.mean()))
    check('{}: tokens with no latent'.format(tag), abs(A['tokens_no_latent'] - (l0 == 0).mean()) < 2e-3)
    check('{}: latents activated + dead = all latents'.format(tag), A['activated'] + A['dead'] == sw.d_sae)
    check('{}: latents activated (independent: {})'.format(tag, int(act.any(0).sum())),
          abs(A['activated'] - int(act.any(0).sum())) <= 1)
    dist = act.reshape(n, T, -1).any(1).sum(1)
    check('{}: distinct latents per sample'.format(tag), np.isclose(A['distinct_mean'], dist.mean(), rtol=2e-3))
    check('{}: accuracy table has 9 measures'.format(tag), len(ns['ACC_TAB']) == 9)
    check('{}: sae_accuracy.csv saved'.format(tag), os.path.exists(os.path.join(ns['OUT'], 'sae_accuracy.csv')))


def test_heatmap(ns, tag):
    """section 11 (user request after the first Kaggle run): latents x PROPERTIES, the TOP_HEAT clearest latents of
    every property in ONE ascending order, one colour, values only where the latent is named; separate plots:
    latents x probes and the real-data check; no group (activity / weekday) anywhere."""
    R, PROPS, top = ns['R'], ns['PROPERTIES'], ns['TOP_HEAT']
    pick = {}
    for prop in PROPS:
        g = R[R.property == prop]
        g = g.reindex(g.d.abs().sort_values(ascending=False).index).drop_duplicates('latent').head(top)
        pick[prop] = set(int(v) for v in g.latent)
    want = sorted(set().union(*pick.values()))
    rows = ns['HEAT_LATENTS']
    check('{}: rows = the TOP_HEAT clearest latents of every property (recomputed)'.format(tag), rows == want,
          '{} vs {}'.format(rows[:12], want[:12]))
    check('{}: one latent order, ascending, no repeats'.format(tag), rows == sorted(set(rows)))
    check('{}: properties with more than TOP_HEAT latents are cut at TOP_HEAT'.format(tag),
          all(len(v) <= top for v in pick.values()) and any(len(set(R.latent[R.property == p])) > top for p in PROPS))
    figs = dict(main=ns['HEAT_FIG'], probes=ns['PROBE_FIG'], real=ns['REAL_FIG'])
    check('{}: three plots drawn'.format(tag), all(f is not None for f in figs.values()))
    if not all(f is not None for f in figs.values()):
        return
    classes = [str(c) for c in ns['site'].class_names]
    for name, fig in figs.items():
        ax = fig.axes[0]
        check('{}: {} plot: one axes (no colour bar), no borders'.format(tag, name), len(fig.axes) == 1 and
              not any(sp.get_visible() for sp in ax.spines.values()))
        check('{}: {} plot: one colour map (Blues)'.format(tag, name), len(ax.images) == 1 and
              ax.images[0].get_cmap().name == 'Blues')
        yl = [t.get_text() for t in ax.get_yticklabels()]
        check('{}: {} plot: y labels = the latent numbers in order, no marks'.format(tag, name),
              yl == [str(j) for j in rows], str(yl[:8]))
        texts = [t.get_text() for t in ax.texts] + [ax.get_title(loc='left')] + \
            [t.get_text() for t in ax.get_xticklabels()]
        check('{}: {} plot: no group (activity / weekday) and no * anywhere'.format(tag, name),
              not any(c in t for t in texts for c in classes) and not any('*' in t for t in texts))
        check('{}: {} plot: no bold text'.format(tag, name), all(t.get_fontweight() == 'normal' for t in ax.texts))
    ax = figs['main'].axes[0]
    xl = [t.get_text() for t in ax.get_xticklabels()]
    check('{}: main plot columns = the short property names'.format(tag), xl == PROPS and
          all('/' not in t for t in xl), str(xl))
    named = R.reindex(R.effect.abs().sort_values(ascending=False).index).drop_duplicates(['latent', 'property'])
    named = named[named.latent.isin(rows)]
    cells = {(rows.index(int(r.latent)), PROPS.index(r.property)): '{:+.2f}'.format(r.effect)
             for r in named.itertuples()}
    got = {}
    for t in ax.texts:
        x, y = t.get_position()
        got[(int(round(y)), int(round(x)))] = t.get_text()
    check('{}: main plot: a value exactly in the cells where the latent is named (strongest probe)'.format(tag),
          got == cells, '{} texts, {} named cells'.format(len(got), len(cells)))
    multi = [j for j in rows if (named.latent == j).sum() > 1]
    check('{}: main plot: a latent named for 2+ properties has 2+ filled cells'.format(tag),
          all(sum(1 for (i, _) in got if i == rows.index(j)) == (named.latent == j).sum() for j in multi),
          '{} such latents'.format(len(multi)))
    check('{}: main plot: the sign is in every number'.format(tag), all(v[0] in '+-' for v in got.values()))
    pax = figs['probes'].axes[0]
    E = ns['EFF'].pivot(index='latent', columns='probe', values='effect').loc[rows, list(ns['PROBE'])].to_numpy()
    check('{}: probe plot: one column per probe, a value in every cell with a change'.format(tag),
          len(pax.get_xticklabels()) == len(ns['PROBE']) and
          len(pax.texts) == int((np.isfinite(E) & (np.abs(E) >= 0.005)).sum()))
    rax = figs['real'].axes[0]
    RC = ns['RC']
    n_rc = int(RC[RC.latent.isin(rows)].drop_duplicates(['latent', 'property']).shape[0])
    st = [t.get_text().split('\n')[0] for t in rax.texts]
    check('{}: real-data plot: one cell per checked latent x property, with its result'.format(tag),
          len(rax.texts) == n_rc and set(st) <= {'confirmed', 'not confirmed', 'wrong direction', 'not checkable'},
          '{} texts, {} checks'.format(len(rax.texts), n_rc))
    B = ns['BYLAT']
    check('{}: no group (activity / weekday) in the name labels or the section 8 table'.format(tag),
          not any(c in l for l in B.label for c in classes) and ns['GROUP_COL'] not in ns['BYPROP'].columns)


def test_plots(ns, tag):
    fig = ns['PIC_FIG']
    axs = [a for a in fig.axes if a.get_visible() and a.axison]
    gs = fig.axes[0].get_subplotspec().get_gridspec()
    check('{}: probe picture 4 per row'.format(tag), gs.ncols == 4)
    titles = [a.get_title(loc='left') for a in axs if a.get_title(loc='left')]
    check('{}: probe picture titles in plain words'.format(tag), len(titles) == len(ns['PROBES']) and
          all(plain(t) for t in titles), str([t for t in titles if not plain(t)]))
    loc = [p for p in ns['PROBES'] if p['local']]
    spans = sum(any(type(c).__name__ == 'Polygon' for c in a.patches) for a in axs)
    check('{}: shaded band on every spike / step panel'.format(tag), spans == len(loc), '{} of {}'.format(spans,
                                                                                                    len(loc)))
    check('{}: every probe has a plain name and "applied to"'.format(tag),
          all(p.get('label') and p.get('applied') and plain(p['label']) and plain(p['when']) for p in ns['PROBES']),
          str([p['name'] for p in ns['PROBES'] if not plain(p['when'])]))
    cax = ns['CTRL_FIG'].axes
    check('{}: control-check heatmap: no colour bar, plain row and column names'.format(tag), len(cax) == 1 and
          all(plain(t.get_text().replace('(vs same-area bump)', '')) for t in cax[0].get_yticklabels()) and
          all(plain(t.get_text()) for t in cax[0].get_xticklabels()))
    bax = ns['BAR_FIG'].axes[0]
    totals = [t.get_text() for t in bax.texts if t.get_text().endswith(('latent', 'latents'))]
    want = ['{} latent{}'.format(n, '' if n == 1 else 's') for n in ns['BYPROP'].n_latents]
    check('{}: bars show each property\'s count'.format(tag), totals == want, str(totals))
    S = ns['SHOW'].reset_index()
    B = ns['BYLAT'].set_index('latent')
    key = [(bool(B.loc[j, 'general']), ns['PROPERTIES'].index(B.loc[j, 'main_property']), j) for j in S.latent]
    check('{}: name table grouped by property, latent numbers in order'.format(tag), key == sorted(key))
    check('{}: name table has sentence labels'.format(tag), S.label.str.match(r'^(rises|drops) when ').all())


def test_markdown():
    bad_num, bad_ref, bad_words = [], [], []
    for site in gen.SITES:
        nb = gen.build(*site)
        mds = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']
        heads = [m.group(1) for t in mds for m in re.finditer(r'^## (\d+)\. ', t, re.M)]
        if heads != [str(i) for i in range(1, 15)]:
            bad_num.append((gen.site_name(*site), heads))
        text = '\n'.join(mds)
        refs = {int(m.group(1)) for m in re.finditer(r'[Ss]ection (\d+)', text)}
        if not refs <= set(range(1, 15)):
            bad_ref.append((gen.site_name(*site), sorted(refs)))
        if any(w in text for w in ('body_acc', 'gyro', 'total_acc')):
            bad_words.append(gen.site_name(*site))
    check('22 notebooks: sections numbered 1-14 in order', not bad_num, str(bad_num[:2]))
    check('22 notebooks: every "section N" exists', not bad_ref, str(bad_ref[:2]))
    check('22 notebooks: no channel codes in the text', not bad_words, str(bad_words[:3]))
    check('section 12 titles show no group (activity / weekday)', 'class_names' not in gen.EX and
          'class_names' not in gen.P_EX)
    check('section 11 is "Latents x properties"', '## 11. Latents x properties' in gen.HEAT_MD)
    check('short property names only', 'Frequency / period' not in open(gen.__file__, encoding='utf-8').read() and
          'Periodic / aperiodic' not in open(gen.__file__, encoding='utf-8').read())
    check('section 12 is "Strongest example"', '## 12. Strongest example of each property' in gen.EX_MD and
          '## 12. Strongest example of each property' in gen.P_EX_MD and 'Strongest example' in gen.EX)


# ----------------------------------------------------------------------------------------------------------------------
def main():
    try:
        for site in h.DEFAULT_SITES:
            tag = gen.site_name(*site)
            print('\n--', tag)
            ns = run(site)
            test_accuracy(ns, tag)
            test_heatmap(ns, tag)
            test_plots(ns, tag)
        print('\n-- markdown of all 22 notebooks'); test_markdown()
    except Exception:
        traceback.print_exc()
        RESULTS.append(('exception', False, ''))
    n_bad = sum(not ok for _, ok, _ in RESULTS)
    print('\n{} checks, {} failed'.format(len(RESULTS), n_bad))
    print('figures:', OUT)
    return 1 if n_bad else 0


if __name__ == '__main__':
    sys.exit(main())
