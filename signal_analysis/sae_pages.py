"""
sae_pages: plots of the signal-property analysis (plan Steps 8, 9, 11).

    overview_plots(an)          Step 8: firing rate, ICC, property histograms and correlations, latent x property MI,
                                real vs null vs neurons / random directions, within vs all-token MI, class / position
    latent_page(an, j)          Step 9: one page per latent (token-level; sample-level, channel-tower and layer-0
                                variants), with the six questions and automatic hints
    pick_examples(an, j)        top / middle / matched-off / random-off examples (<= 3 per unit, <= 1 per chain)
    summary_scatter(an)         Step 11: labeling vs checking matched AUROC of all labeled latents
    blind_export(an, latents)   Step 11: pages without scores + a CSV template for a second person
    make_quiz / score_quiz      Step 11 "too vague": guess which of 20 checking-split tokens fire from the label alone
"""
from __future__ import annotations

import math
import os

import numpy as np

import sae_props as sp
import sae_scoring as sc

BLUE, ORANGE, INK, MUTED, FAINT, GREEN, RED = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#d4d3cc', '#2e9e5b', '#c23b3b'
CAT_COLORS = {'dead': '#b9b8b2', 'too rare': '#8f8e88', 'dense': ORANGE, 'sample-level': '#8a5cc2',
              'token-level': BLUE}


def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.edgecolor': MUTED, 'axes.labelcolor': MUTED, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.titlecolor': INK, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': False, 'font.size': 9, 'axes.titlesize': 9.5,
                         'axes.titlelocation': 'left', 'figure.dpi': 90})
    return plt


def _pos_axis(an, short=False):
    """Name of the token-position axis, with its unit."""
    if an.site.kind == 'channel':
        return 'channel (sensor)' if short else 'channel token (sensor index)'
    if an.site.dataset == 'PEMS-SF':
        return 'time step (10 min)' if short else 'time step (10 min each, 0 = 00:00)'
    if an.site.dataset == 'UCIHAR':
        return 'time step (20 ms)' if short else 'time step (20 ms each, 50 Hz)'
    return 'token position'


def _save(an, fig, *name):
    if an is None:
        return None
    p = an.path(*name)
    fig.savefig(p, dpi=110, bbox_inches='tight')
    return p


# ======================================================================================================================
# Step 8: overview plots
# ======================================================================================================================
def overview_plots(an, save=True, show=True, max_props_hist=60):
    plt = _style()
    S = an.summary
    figs = []
    # 1-2: firing rate (log) and ICC
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.8), constrained_layout=True)
    fr = S.firing_rate.values
    bins = np.linspace(np.log10(max(fr[fr > 0].min(), 1e-7)) if (fr > 0).any() else -7, 0, 50)
    for cat, col in CAT_COLORS.items():
        v = fr[(S.category == cat).values & (fr > 0)]
        if len(v):
            ax[0].hist(np.log10(v), bins=bins, color=col, alpha=0.85, label='{} ({})'.format(cat, len(v)),
                       edgecolor='white', linewidth=0.5)
    ax[0].axvline(np.log10(an.settings.dense_rate), color=INK, ls=':', lw=1)
    ax[0].set_xlabel('log10 firing rate (labeling split)')
    ax[0].set_ylabel('latents')
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title('1. Firing rate: dead {}, rare / normal / dense'.format(int((S.category == 'dead').sum())))
    icc = S.icc.values[S.n_on.values > 0]
    ax[1].hist(np.clip(icc, 0, 1), bins=40, color=BLUE, edgecolor='white', linewidth=0.5)
    ax[1].axvline(an.settings.icc_sample_level, color=INK, ls='--', lw=1)
    ax[1].set_xlabel('ICC of the pre-activation (between-sample share of variance)')
    ax[1].set_ylabel('latents')
    ax[1].set_title('2. ICC: {} latents above {} are sample-level'.format(
        int((icc > an.settings.icc_sample_level).sum()), an.settings.icc_sample_level))
    pe = S.pos_entropy.values[S.n_on.values > 0]
    ax[2].hist(pe[np.isfinite(pe)], bins=40, color=BLUE, edgecolor='white', linewidth=0.5)
    ax[2].axvline(an.settings.pos_entropy_flag, color=INK, ls='--', lw=1)
    ax[2].set_xlabel('{} entropy of on-tokens (share of max)'.format(
        'channel' if an.site.kind == 'channel' else 'position'))
    ax[2].set_ylabel('latents')
    ax[2].set_title('8b. {}-preferring latents: {}'.format('Channel' if an.site.kind == 'channel' else 'Position',
                                                          int(S.pos_flag.sum())))
    figs.append(fig)
    if save:
        _save(an, fig, 'overview', '01_firing_icc_position.png')
    # 3: property histograms (ranked properties)
    meta = an.prep_lab.meta
    names = [n for n in an.prep_lab.rank_names][:max_props_hist]
    nc = 8
    nr = int(math.ceil(len(names) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.1 * nc, 1.5 * nr), constrained_layout=True, squeeze=False)
    for a, nm in zip(axs.flat, names):
        v = an.ps_lab.values[nm]
        v = v[np.isfinite(v)]
        if v.size:
            lo, hi = np.percentile(v, [0.5, 99.5])
            a.hist(np.clip(v, lo, hi), bins=30, color=BLUE)
        a.set_title(nm, fontsize=6.5)
        a.set_yticks([])
        a.tick_params(labelsize=6)
    for a in list(axs.flat)[len(names):]:
        a.axis('off')
    fig.supxlabel('property value (each panel: the property in its title; clipped to the 0.5-99.5 percentiles)',
                  fontsize=8)
    fig.supylabel('number of tokens', fontsize=8)
    fig.suptitle('3. Property distributions (labeling split, valid positions only; first {} ranked properties)'.format(
        len(names)), x=0.01, ha='left', fontsize=10)
    figs.append(fig)
    if save:
        _save(an, fig, 'overview', '03_property_histograms.png')
    # 4: property correlation heatmap (Spearman on a token subsample)
    import pandas as pd
    rng = np.random.default_rng(0)
    rn = an.prep_lab.rank_names
    flat = np.stack([an.ps_lab.values[n].ravel() for n in rn], 1)
    pick = rng.choice(len(flat), min(20000, len(flat)), replace=False)
    corr = pd.DataFrame(flat[pick], columns=rn).corr(method='spearman', min_periods=200).values
    fig, a = plt.subplots(figsize=(13, 11), constrained_layout=True)
    im = a.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
    if len(rn) <= 160:
        a.set_xticks(range(len(rn)))
        a.set_xticklabels(rn, rotation=90, fontsize=4.5)
        a.set_yticks(range(len(rn)))
        a.set_yticklabels(rn, fontsize=4.5)
    a.set_xlabel('property')
    a.set_ylabel('property')
    fig.colorbar(im, ax=a, shrink=0.6, label='Spearman correlation between the two properties')
    a.set_title('4. Property correlations (incl. across windows): |rho| near 1 = properties that can be confused')
    figs.append(fig)
    if save:
        _save(an, fig, 'overview', '04_property_correlations.png')
    # 5: latent x property MI heatmap
    if len(an.scores):
        tab = an.scores.pivot_table(index='latent', columns='property', values='mi')
        cols = [c for c in rn if c in tab.columns]
        tab = tab[cols]
        order = np.lexsort((-tab.max(1).values, tab.values.argmax(1)))
        tab = tab.iloc[order]
        fig, a = plt.subplots(figsize=(14, max(3, 0.12 * len(tab) + 2)), constrained_layout=True)
        im = a.imshow(tab.values, aspect='auto', cmap='Blues', interpolation='nearest',
                      vmax=np.nanpercentile(tab.values, 99.5))
        a.set_xticks(range(len(cols)))
        a.set_xticklabels(cols, rotation=90, fontsize=4.5)
        a.set_yticks(range(len(tab)))
        a.set_yticklabels(['{}'.format(j) for j in tab.index], fontsize=5)
        a.set_xlabel('property')
        a.set_ylabel('latent index')
        fig.colorbar(im, ax=a, shrink=0.6, label='within-sample MI (bits)')
        a.set_title('5. Latent x property MI (token-level latents, matched centring): blocks = latents tied to one '
                    'property; empty rows = tied to none')
        figs.append(fig)
        if save:
            _save(an, fig, 'overview', '05_latent_property_mi.png')
    # 6-7: real vs null vs baselines; within vs all-token
    lt = an.latent_results_table()
    tokl = lt[lt.path == 'token']
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2), constrained_layout=True)
    groups = [('latents (best property)', tokl.top_mi.values, BLUE)]
    nullmax = np.concatenate([M.max(1) for M in an.null_M.values() if M is not None]) if an.null_M else np.array([])
    if nullmax.size:
        groups.append(('null run maxima', nullmax, FAINT))
    if len(an.baselines):
        for kind, col in (('neuron', ORANGE), ('random', MUTED)):
            v = an.baselines[an.baselines.kind == kind].best_mi.values
            if len(v):
                groups.append(('{}s'.format(kind) if kind == 'neuron' else 'random directions', v, col))
    for i, (lab, v, col) in enumerate(groups):
        x = i + 0.25 * (rng.random(len(v)) - 0.5)
        ax[0].scatter(x, v, s=8, color=col, alpha=0.7, linewidths=0)
        if len(v):
            ax[0].hlines(np.median(v), i - 0.3, i + 0.3, color=INK, lw=1.5)
    for k, b in an.bars.items():
        ax[0].axhline(b, color=RED, lw=0.8, ls=':', alpha=0.6)
    ax[0].set_xticks(range(len(groups)))
    ax[0].set_xticklabels([g[0] for g in groups])
    ax[0].set_xlabel('group (one dot = one latent / null run / neuron / random direction; black line = median)')
    ax[0].set_ylabel('best within-sample MI (bits)')
    ax[0].set_title('6. Real latents vs null vs neurons and random directions (red: pooled bars)')
    if len(tokl):
        c = np.where(tokl.above_bar.values, BLUE, FAINT)
        ax[1].scatter(tokl.mi_all.values, tokl.top_mi.values, s=14, c=c, linewidths=0)
        mx = np.nanmax(np.r_[tokl.mi_all.values, tokl.top_mi.values, 1e-3])
        ax[1].plot([0, mx], [0, mx], ls='--', color=MUTED, lw=1)
        ax[1].set_xlabel('all-token MI (no matching, no centring)')
        ax[1].set_ylabel('within-sample MI (matched)')
        ax[1].set_title('7. Within vs all-token MI: far below the diagonal = mostly class or unit (blue = above bar)')
    figs.append(fig)
    if save:
        _save(an, fig, 'overview', '06_real_null_baselines.png')
    # 8: class enrichment heatmap of analyzed latents
    lat = an.first_round
    E = an.enrich[lat]
    fig, a = plt.subplots(figsize=(1.0 * len(an.site.class_names) + 3, max(3, 0.11 * len(lat) + 1.5)),
                          constrained_layout=True)
    order = np.lexsort((-np.nan_to_num(E.max(1)), np.nan_to_num(E).argmax(1)))
    im = a.imshow(np.log2(np.clip(E[order], 1 / 16, 16)), aspect='auto', cmap='RdBu_r', vmin=-4, vmax=4,
                  interpolation='nearest')
    a.set_xticks(range(len(an.site.class_names)))
    a.set_xticklabels(an.site.class_names, rotation=30, ha='right')
    a.set_yticks(range(len(lat)))
    a.set_yticklabels([str(lat[i]) for i in order], fontsize=5)
    a.set_xlabel('class')
    a.set_ylabel('latent index')
    fig.colorbar(im, ax=a, label='log2 class enrichment (on-token share / dataset share)', shrink=0.7)
    a.set_title('8. Class enrichment of the first-round latents')
    figs.append(fig)
    if save:
        _save(an, fig, 'overview', '08_class_enrichment.png')
    if show:
        plt.show()
    else:
        for f in figs:
            plt.close(f)
    return figs


# ======================================================================================================================
# examples (Step 9)
# ======================================================================================================================
def _unique_pick(cands, values, split, n, per_unit, per_chain, rng=None):
    out, cu, cc = [], {}, {}
    for r, p in cands:
        u, c = split.unit[r], split.chain[r]
        if cu.get(u, 0) >= per_unit or cc.get(c, 0) >= per_chain:
            continue
        out.append((int(r), int(p)))
        cu[u] = cu.get(u, 0) + 1
        cc[c] = cc.get(c, 0) + 1
        if len(out) >= n:
            break
    return out


def pick_examples(an, j, split='label', prop=None, rng=None):
    s = an.settings
    rng = rng or np.random.default_rng(s.seed + int(j))
    sd = an.lab if split == 'label' else an.chk
    ld = an.latent_data(j, split)
    ps = an.ps_lab if split == 'label' else an.ps_chk
    valid = np.ones(ld.on.shape, bool)
    half, mode = 1, 'cross'
    res = getattr(an, 'results', {}).get(j)
    if prop is None and res is not None:
        prop = res.get('best') or res.get('top')
    if prop is not None and prop in ps.values:
        valid = np.isfinite(ps.values[prop])
        m = ps.meta.loc[prop]
        half = int(m['half'])
        mode = sc.eff_match(m, res['mode']) if res else m['match']
    on = ld.on & valid
    rr, pp = np.nonzero(on)
    vals = ld.value[rr, pp]
    order = np.argsort(-vals)
    top = _unique_pick(zip(rr[order], pp[order]), vals, sd, s.n_top, s.top_per_unit, s.top_per_chain)
    mid = []
    if len(vals) >= 10:
        dec = np.quantile(vals, np.linspace(0, 1, 11))
        for b in range(10):
            sel = np.flatnonzero((vals >= dec[b]) & (vals <= dec[b + 1]))
            for k in rng.permutation(sel)[:s.mid_per_decile]:
                mid.append((int(rr[k]), int(pp[k]), b))
    el = ld.eligible_off(half, mode, valid)
    offm = []
    for r, p in top:
        if mode == 'within':
            c = np.flatnonzero(el[r])
            if len(c):
                offm.append((r, int(rng.choice(c))))
        else:
            same = np.flatnonzero((sd.group == sd.group[r]) & el[:, p])
            same = same[same != r]
            if len(same):
                offm.append((int(rng.choice(same)), p))
        if len(offm) >= s.n_off_matched:
            break
    off_all = np.argwhere(valid & ~ld.on)
    mc = an.summary.main_class.values[j]
    offr = []
    if len(off_all):
        inmc = off_all[sd.y[off_all[:, 0]] == mc]
        k1 = s.n_off_random // 2
        for arr, k in ((inmc, k1), (off_all, s.n_off_random - k1)):
            if len(arr):
                for i in rng.choice(len(arr), min(k, len(arr)), replace=False):
                    offr.append((int(arr[i, 0]), int(arr[i, 1])))
    return dict(top=top, middle=mid, off_matched=offm, off_random=offr, prop=prop, mode=mode, ld=ld, split=sd,
                ps=ps)


def _plot_channels(an, prop, ps):
    """Which derived channels to draw in example panels."""
    if an.site.kind == 'channel':
        return []
    chans = []
    if prop is not None:
        c = ps.meta.loc[prop, 'channel'] if prop in ps.values else None
        if c in ps.channels:
            chans.append(c)
        elif c == 'gravity':
            chans += [k for k in ('grav_x',) if k in ps.channels]
            chans += ['_grav_y', '_grav_z']
        elif c == 'body_acc':
            chans += ['body_acc_x', '_body_acc_y', '_body_acc_z']
    for c in (['acc_norm', 'gyro_norm'] if an.site.dataset == 'UCIHAR' else ['occ_mean']):
        if c in ps.channels and c not in chans:
            chans.append(c)
    return chans[:3]


def _series(an, ps, sd, c, r):
    if c in ps.channels:
        return ps.channels[c][r]
    nm = c.lstrip('_')
    return sp.derived_channels(an.site.dataset, sd.x_raw[r:r + 1], [nm], getattr(an, 'clusters', None))[nm][0]


def _example_panel(fig, cell, an, ex, r, p, chans, title, color=BLUE, win_half=None, past=None, legend=False):
    sd, ps, ld = ex['split'], ex['ps'], ex['ld']
    g = cell.subgridspec(2, 1, height_ratios=[2.2, 1], hspace=0.05 if an.site.kind != 'channel' else 0.55)
    a = fig.add_subplot(g[0])
    # channel sites: the top plot is over time, the bottom one over channels, so they do not share the x axis
    b = fig.add_subplot(g[1], sharex=a if an.site.kind != 'channel' else None)
    if an.site.kind == 'channel':
        x = sd.x_raw[r]
        for c in range(min(x.shape[1], 30)):
            if c != p:
                a.plot(x[:, c], color=FAINT, lw=0.5)
        a.plot(x[:, p], color=color, lw=1.2)
        a.set_title('{} | {} {}'.format(title, an.site.channel_names[p], an.site.class_names[sd.y[r]]), fontsize=7)
        a.set_xlabel('time step', fontsize=6, labelpad=1)
        a.set_ylabel('sensor value\n(grey: other sensors)', fontsize=6)
        b.bar(np.arange(ld.pre.shape[1]), ld.pre[r], color=[color if q == p else FAINT for q in range(ld.pre.shape[1])])
        a.tick_params(labelsize=6)
        b.tick_params(labelsize=6)
        b.set_xlabel(_pos_axis(an, short=True), fontsize=6, labelpad=1)
        b.set_ylabel('latent pre-act.', fontsize=6)
        return a
    else:
        cols = [color, ORANGE, MUTED]
        for k, c in enumerate(chans):
            y = _series(an, ps, sd, c, r)
            yy = (y - np.nanmean(y)) / (np.nanstd(y) + 1e-12) if k else y
            a.plot(yy if len(chans) > 1 and k else y, color=cols[k % 3], lw=1.0 if k == 0 else 0.7,
                   alpha=1 if k == 0 else 0.7, label=c.lstrip('_') + (' (z)' if k else ''))
        a.axvline(p, color=RED, lw=0.8)
        if win_half:
            a.axvspan(p - win_half, p + win_half, color=BLUE, alpha=0.08)
        if past:
            a.axvspan(p - past, p, color=GREEN, alpha=0.08)
        a.set_title('{} | {} {} | {} {}'.format(title, an.site.unit_name, sd.unit[r], an.site.class_names[sd.y[r]],
                                                an.site.position_label(p)), fontsize=7)
        b.plot(ld.pre[r], color=INK, lw=0.8)
        b.axhline(ld.thr if ld.thr is not None else 0, color=RED, lw=0.5, ls=':')
        b.axvline(p, color=RED, lw=0.8)
        if chans:
            a.set_ylabel('{} value{}'.format(chans[0].lstrip('_'), '\n(others z-scored)' if len(chans) > 1 else ''),
                         fontsize=6)
        if legend and chans:
            a.legend(frameon=False, fontsize=5, loc='upper left')
    a.tick_params(labelbottom=False, labelsize=6)
    b.tick_params(labelsize=6)
    b.set_xlabel(_pos_axis(an, short=True) + ' (red line = marked token)', fontsize=6, labelpad=1)
    b.set_ylabel('latent pre-act.', fontsize=6)
    return a


def _questions(an, j, res, ex):
    """The six questions of Step 9, with automatic hints (the answers are the user's)."""
    S = an.summary
    hints = []
    es, med = an.event_or_state(j) if an.site.kind == 'time' else ('n/a', np.nan)
    hints.append('1 Event or state, or sample-level?  auto: {} (median on-run {} steps), ICC {:.2f}'.format(
        es, '{:.0f}'.format(med) if np.isfinite(med) else '-', S.icc.values[j]))
    hints.append('2 What do the windows around the mark share?  -> panels 5 and 8')
    hints.append('3 Do middle examples show it weaker?  -> panel 6 (mixed = type "mixed")')
    hints.append('4 What differs from matched off?  -> panel 7 and 9')
    if res is not None:
        d = res['details'].get(res.get('best') or res['top'], {})
        a = d.get('auroc', np.nan)
        hints.append('5 Do plots 5-9 match the winner in plot 10?  winner {} (AUROC {}, best-bin {:.2f})'.format(
            res.get('best') or res['top'] + ' (below bar)', '{:.2f}'.format(a) if np.isfinite(a) else '-',
            d.get('best_bin_auroc', np.nan)))
        r_all = float(np.max(res['mi_all']))
        hints.append('6 Signal, or class / unit / position?  all-token MI max {:.3f} vs within {:.3f}; class enrich '
                     '{:.1f} ({}); position entropy {:.2f}'.format(r_all, res['best_mi'], S.class_enrich_max.values[j],
                                                                 S.main_class_name.values[j],
                                                                 S.pos_entropy.values[j]))
    return hints


def latent_page(an, j, save=True, show=True, blind=False, prop=None):
    """Step 9 page of one latent. blind=True hides every score (for the second person). prop = look at the latent
    against any other property (manual exploration; the page is then saved as latent_<j>__<prop>.png)."""
    j = int(j)
    if an.site.kind == 'layer0' and hasattr(an, 'layer0') and j in an.layer0['latents']:
        return layer0_page(an, j, save, show, blind)
    if j in getattr(an, 'sample_results', {}):
        return sample_page(an, j, save, show, blind)
    plt = _style()
    s = an.settings
    S = an.summary
    res = an.results.get(j)
    if prop is not None and res is not None and prop not in res['details']:
        em = sc.eff_match(an.prep_lab.meta.loc[prop], res['mode'])
        res['details'][prop] = an._detail(an.prep_lab, an.latent_data(j), prop, em,
                                          sc.unit_bootstrap(an.lab, min(an.settings.n_boot, 200),
                                                            np.random.default_rng(0)))
    custom = prop is not None
    ex = pick_examples(an, j, prop=prop)
    prop = ex['prop']
    meta = an.prep_lab.meta
    m = meta.loc[prop] if prop in meta.index else None
    chans = _plot_channels(an, prop, an.ps_lab)
    win_half = None
    past = None
    if m is not None and an.site.kind == 'time':
        w = m['window']
        if sp.window_half(s, an.site.dataset, w) is not None:
            win_half = sp.window_half(s, an.site.dataset, w)
        elif w.startswith('past'):
            past = int(w[4:])
        else:
            win_half = s.windows[an.site.dataset]['medium']
    fig = plt.figure(figsize=(17, 21))
    gs = fig.add_gridspec(8, 4, height_ratios=[0.35, 1, 1.25, 1.25, 1.25, 1.15, 1.15, 0.9], hspace=0.85, wspace=0.3)
    # 1 summary
    a = fig.add_subplot(gs[0, :])
    a.axis('off')
    d = res['details'].get(prop if custom else (res.get('best') or res['top']), {}) if res else {}
    if blind:
        txt = 'latent {} | {} | firing rate {:.4f} | {} {}s'.format(j, an.site.name, S.firing_rate.values[j],
                                                                   S.n_units.values[j], an.site.unit_name)
    else:
        txt = ('latent {} | {} | firing rate {:.4f} | ICC {:.2f} | {} {}s | {} | mode {}\n'
               '{}: {}  MI {:.4f} [{:.4f}, {:.4f}]  bar {:.4f}  matched AUROC {}  best-bin AUROC {:.2f}  '
               'all-token MI {:.4f}  runner-up {}{}'.format(
                   j, an.site.name, S.firing_rate.values[j], S.icc.values[j], S.n_units.values[j],
                   an.site.unit_name, S.category.values[j], res['mode'] if res else '-',
                   'shown (best: {})'.format(res.get('best')) if (custom and res) else 'best',
                   prop if custom else (res.get('best') or '(none above bar; top: {})'.format(res['top'])) if res else '-',
                   d.get('mi', np.nan), d.get('mi_lo', np.nan), d.get('mi_hi', np.nan),
                   res.get('bar', np.nan) if res else np.nan,
                   '{:.2f}'.format(d['auroc']) if np.isfinite(d.get('auroc', np.nan)) else '-',
                   d.get('best_bin_auroc', np.nan),
                   float(res['mi_all'][res['names'].index(prop)]) if res and prop in res['names'] else np.nan,
                   res.get('runner_up') if res else '-', ' (TIED)' if res and res.get('tied') else ''))
    a.text(0, 1, txt, va='top', fontsize=10, color=INK, family='monospace')
    # 2 activation histogram
    ld = ex['ld']
    a = fig.add_subplot(gs[1, 0])
    v = ld.value[ld.on]
    a.hist(v, bins=40, color=BLUE)
    a.set_xlabel('latent activation (ReLU value, on-tokens only)')
    a.set_ylabel('number of tokens')
    a.set_title('2. ReLU value over on-tokens (n={})'.format(v.size))
    # 3 class + unit bars
    a = fig.add_subplot(gs[1, 1])
    K = len(an.site.class_names)
    cs = np.bincount(an.lab.y[np.nonzero(ld.on)[0]], minlength=K) / max(ld.on.sum(), 1)
    base = np.bincount(an.lab.y, minlength=K) / an.lab.n
    xk = np.arange(K)
    a.bar(xk - 0.2, cs, 0.4, color=BLUE, label='on-tokens')
    a.bar(xk + 0.2, base, 0.4, color=FAINT, label='dataset')
    a.set_xticks(xk)
    a.set_xticklabels([c[:8] for c in an.site.class_names], rotation=30, fontsize=7)
    a.legend(frameon=False, fontsize=7)
    a.set_xlabel('class')
    a.set_ylabel('share of tokens')
    a.set_title('3a. Class share')
    a = fig.add_subplot(gs[1, 2])
    cnt = np.bincount(an.lab.unit_idx, weights=ld.on.sum(1), minlength=an.lab.n_units)
    uu = np.unique(an.lab.unit)
    o = np.argsort(-cnt)[:30]
    a.bar(range(len(o)), cnt[o] / max(cnt.sum(), 1), color=BLUE)
    a.set_xticks(range(len(o)))
    a.set_xticklabels([str(uu[i]) for i in o], rotation=90, fontsize=6)
    a.set_xlabel('{} id (top 30)'.format(an.site.unit_name))
    a.set_ylabel('share of on-tokens')
    a.set_title('3b. {} share of on-tokens ({} {}s)'.format(an.site.unit_name.capitalize(), int((cnt > 0).sum()),
                                                            an.site.unit_name))
    # 4 position / channel bar
    a = fig.add_subplot(gs[1, 3])
    ph = ld.on.sum(0)
    a.bar(np.arange(len(ph)), ph, color=BLUE, width=1.0)
    a.set_xlabel(_pos_axis(an))
    a.set_ylabel('number of on-tokens')
    if an.site.kind == 'time':
        h = s.windows[an.site.dataset]['long']
        a.axvspan(0, h - 0.5, color=FAINT, alpha=0.5)
        a.axvspan(an.site.T - h - 0.5, an.site.T, color=FAINT, alpha=0.5)
        a.set_title('4. Position of on-tokens (grey: long window invalid)')
    else:
        a.set_title('4. Channel of on-tokens' if an.site.kind == 'channel' else '4. Position of on-tokens')
        if an.site.kind == 'channel' and an.site.C <= 20:
            a.set_xticks(range(an.site.C))
            a.set_xticklabels(an.site.channel_names, rotation=60, fontsize=6)
    # 5 top examples (8), 6 middle (4), 7 matched off (4)
    for k, (r, p) in enumerate(ex['top'][:8]):
        _example_panel(fig, gs[2 + k // 4, k % 4], an, ex, r, p, chans, '5. top #{}'.format(k + 1),
                       win_half=win_half, past=past, legend=(k == 0))
    mids = ex['middle']
    pickm = [mids[i] for i in np.linspace(0, len(mids) - 1, min(4, len(mids))).astype(int)] if mids else []
    g2 = gs[4, :2].subgridspec(1, 2, wspace=0.25)
    g3 = gs[4, 2:].subgridspec(1, 2, wspace=0.25)
    for k, (r, p, b) in enumerate(pickm[:2]):
        _example_panel(fig, g2[0, k], an, ex, r, p, chans, '6. middle (decile {})'.format(b + 1), color=GREEN,
                       win_half=win_half, past=past)
    for k, (r, p) in enumerate(ex['off_matched'][:2]):
        _example_panel(fig, g3[0, k], an, ex, r, p, chans, '7. matched off', color=MUTED, win_half=win_half,
                       past=past)
    # 8 overlay of top windows; 9 mean spectrum top vs matched off
    a8 = fig.add_subplot(gs[5, 0])
    a9 = fig.add_subplot(gs[5, 1])
    if an.site.kind == 'time' and chans:
        c0 = chans[0]
        hm = s.windows[an.site.dataset]['medium']
        segs = []
        for r, p in ex['top']:
            y = _series(an, an.ps_lab, an.lab, c0, r)
            if hm <= p < len(y) - hm:
                segs.append(y[p - hm:p + hm + 1])
        if segs:
            segs = np.array(segs)
            for sg in segs:
                a8.plot(np.arange(-hm, hm + 1), sg, color=BLUE, alpha=0.25, lw=0.7)
            a8.plot(np.arange(-hm, hm + 1), segs.mean(0), color=INK, lw=2)
        a8.axvline(0, color=RED, lw=0.8)
        a8.set_xlabel('steps from the marked token (1 step = {})'.format(_pos_axis(an, short=True).split('(')[-1].rstrip(')')))
        a8.set_ylabel('{} value (black = mean)'.format(c0.lstrip('_')))
        a8.set_title('8. Top {}-step windows, {}'.format(2 * hm + 1, c0.lstrip('_')))
        if an.site.dataset == 'UCIHAR':
            hl = s.windows['UCIHAR']['long']
            for lst, col, lab in ((ex['top'], BLUE, 'top'), (ex['off_matched'], MUTED, 'matched off')):
                P_ = []
                for r, p in lst:
                    y = _series(an, an.ps_lab, an.lab, c0, r)
                    if hl <= p < len(y) - hl:
                        P_.append(np.abs(np.fft.rfft(sp._detrend_hann(y[p - hl:p + hl + 1]))) ** 2)
                if P_:
                    f = np.arange(len(P_[0])) * s.fs['UCIHAR'] / (2 * hl + 1)
                    a9.semilogy(f[1:], np.mean(P_, 0)[1:], color=col, label=lab)
            a9.legend(frameon=False, fontsize=7)
            a9.set_xlabel('frequency (Hz)')
            a9.set_ylabel('mean power (log scale)')
            a9.set_title('9. Mean spectrum, {}-step windows'.format(2 * hl + 1))
        else:
            a9.axis('off')
    elif an.site.kind == 'channel':
        for lst, col, lab in ((ex['top'], BLUE, 'top'), (ex['off_matched'], MUTED, 'matched off')):
            P_ = [np.abs(np.fft.rfft(sp._detrend_hann(an.lab.x_raw[r, :, p].astype(np.float64)))) ** 2
                  for r, p in lst]
            if P_:
                a9.semilogy(np.mean(P_, 0)[1:], color=col, label=lab)
            for r, p in lst[:20] if lab == 'top' else []:
                y = an.lab.x_raw[r, :, p]
                a8.plot((y - y.mean()) / (y.std() + 1e-9), color=BLUE, alpha=0.25, lw=0.6)
        a8.set_xlabel('time step')
        a8.set_ylabel('sensor value (z-scored)')
        a8.set_title('8. Top channel tokens (whole series, z-scored)')
        a9.set_xlabel('frequency (cycles per series, DC left out)')
        a9.set_ylabel('mean power (log scale)')
        a9.legend(frameon=False, fontsize=7)
        a9.set_title('9. Mean spectrum of the whole channel series: top vs matched off')
    # 10 MI bar chart with bar
    a = fig.add_subplot(gs[5, 2:])
    if res is not None and not blind:
        names, real = res['names'], res['real']
        o = np.argsort(-real)[:15][::-1]
        passed = set(res.get('passed_names', []))
        a.barh(range(len(o)), real[o], color=['#a9c8ef' if names[i] in passed else '#e9e8e4' for i in o])
        a.axvline(res.get('bar', np.nan), color=RED, ls='--', lw=1, label='best-property bar')
        a.set_yticks([])
        for y_, i in enumerate(o):
            a.text(real[o].max() * 0.01, y_, names[i], va='center', ha='left', fontsize=6, color=INK)
        a.legend(frameon=False, fontsize=7, loc='lower right')
        a.set_xlabel('within-sample MI between the latent and the property (bits)')
        a.set_ylabel('property (top 15)')
        a.set_title('10. Within-sample MI, top 15 (blue = passes step-down)')
    else:
        a.axis('off')
    # 11 firing rate / strength per bin; 12 pre vs best property (extra gap: 11 has a right-hand axis label)
    g67 = gs[6, :].subgridspec(1, 2, wspace=0.32)
    a = fig.add_subplot(g67[0, 0])
    if res is not None and prop in res['details'] and not blind:
        dd = res['details'][prop]
        K = an.settings.n_bins
        a.bar(np.arange(K), dd['fr_bin'], color=FAINT, label='firing rate')
        a2 = a.twinx()
        a2.plot(np.arange(K), dd['strength_bin'], 'o-', color=BLUE, label='mean on-value')
        a.set_xlabel('bin of centred {} (low -> high)'.format(prop))
        a.set_ylabel('firing rate (grey bars)')
        a2.set_ylabel('mean activation when on (blue line)', color=BLUE)
        a2.tick_params(labelsize=6, colors=BLUE)
        a.set_title('11. Firing rate (bars) and strength (line) per bin: rho {:.2f}, {}'.format(
            dd['strength_rho'], 'agrees' if res.get('strength_ok') else 'check: off regime?'))
    else:
        a.axis('off')
    a = fig.add_subplot(g67[0, 1])
    if prop is not None and m is not None and not blind:
        em = ex['mode']
        c = an.prep_lab.centred(prop, em)
        ok = np.isfinite(c)
        cp = sc.center(ld.pre, ok, em, an.prep_lab.how) if m['kind'] == 'cont' else ld.pre
        qb = an.prep_lab.bins[em][prop] if prop in an.prep_lab.bins[em] else an.prep_lab.raw_bins[prop]
        K = an.settings.n_bins
        xs, med, q1, q3 = [], [], [], []
        for b in range(K):
            v = cp[(qb == b) & ok & np.isfinite(cp)]
            if v.size:
                xs.append(b)
                med.append(np.median(v))
                q1.append(np.percentile(v, 25))
                q3.append(np.percentile(v, 75))
        a.fill_between(xs, q1, q3, color=BLUE, alpha=0.2, label='IQR')
        a.plot(xs, med, 'o-', color=BLUE, label='median')
        a.legend(frameon=False, fontsize=7)
        a.set_xlabel('bin of centred {} (low -> high)'.format(prop))
        a.set_ylabel('centred pre-activation')
        a.set_title('12. Centred pre-activation per property bin ({} matching)'.format(em))
    else:
        a.axis('off')
    # questions
    a = fig.add_subplot(gs[7, :])
    a.axis('off')
    q = _questions(an, j, None if blind else res, ex)
    a.text(0, 1, 'Questions (answer in the MANUAL cell):\n' + '\n'.join(q), va='top', fontsize=9, color=INK)
    if save:
        name = 'latent_{:05d}{}.png'.format(j, '__' + ''.join(c if c.isalnum() else '_' for c in prop) if custom
                                            else '')
        _save(an, fig, 'pages_blind' if blind else 'pages', name)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def sample_page(an, j, save=True, show=True, blind=False):
    plt = _style()
    S = an.summary
    r = an.sample_results[j]
    sl = an.sl_lab
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.5), constrained_layout=True)
    ld = an.latent_data(j)
    ax[0, 0].hist(ld.value[ld.on], bins=40, color=BLUE)
    ax[0, 0].set_xlabel('latent activation (ReLU value, on-tokens only)')
    ax[0, 0].set_ylabel('number of tokens')
    ax[0, 0].set_title('2. ReLU value over on-tokens')
    K = len(an.site.class_names)
    cs = np.bincount(an.lab.y[np.nonzero(ld.on)[0]], minlength=K) / max(ld.on.sum(), 1)
    base = np.bincount(an.lab.y, minlength=K) / an.lab.n
    ax[0, 1].bar(np.arange(K) - 0.2, cs, 0.4, color=BLUE)
    ax[0, 1].bar(np.arange(K) + 0.2, base, 0.4, color=FAINT)
    ax[0, 1].set_xticks(range(K))
    ax[0, 1].set_xticklabels([c[:8] for c in an.site.class_names], rotation=30)
    ax[0, 1].set_xlabel('class')
    ax[0, 1].set_ylabel('share of tokens')
    ax[0, 1].set_title('3a. Class share (blue on-tokens, grey dataset)')
    cnt = np.bincount(an.lab.unit_idx, weights=ld.on.sum(1), minlength=an.lab.n_units)
    uu = np.unique(an.lab.unit)
    o = np.argsort(-cnt)[:30]
    ax[0, 2].bar(range(len(o)), cnt[o] / max(cnt.sum(), 1), color=BLUE)
    ax[0, 2].set_xticks(range(len(o)))
    ax[0, 2].set_xticklabels([str(uu[i]) for i in o], rotation=90, fontsize=6)
    ax[0, 2].set_xlabel('{} id (top 30)'.format(an.site.unit_name))
    ax[0, 2].set_ylabel('share of on-tokens')
    ax[0, 2].set_title('3b. {} share'.format(an.site.unit_name))
    k = sl.names.index(r['best'])
    y1, _ = sl.latent_rows(ld)
    x = sl.X_raw[:, k]
    cls = an.lab.y[sl.rows_sample]
    import matplotlib.cm as cm
    for c in range(K):
        sel = cls == c
        ax[1, 0].scatter(x[sel], y1[sel], s=6, color=cm.tab10(c), label=an.site.class_names[c], alpha=0.7)
    ax[1, 0].legend(frameon=False, fontsize=7, markerscale=2)
    ax[1, 0].set_xlabel('{} (whole-series value of each sample)'.format(r['best']))
    ax[1, 0].set_ylabel('mean pre-activation per {}'.format('channel token' if an.site.kind == 'channel' else
                                                            'sample'))
    ax[1, 0].set_title('Per-sample mean pre-activation vs best whole-series property (colour = class)')
    if not blind:
        mi = r['scores']['mi_pre']
        o = np.argsort(-np.nan_to_num(mi, nan=-1))[:25]
        ax[1, 1].bar(range(len(o)), mi[o], color=BLUE)
        ax[1, 1].axhline(an.sample_bars['mi'], color=RED, ls='--', lw=1)
        ax[1, 1].set_xticks(range(len(o)))
        ax[1, 1].set_xticklabels([sl.names[i] for i in o], rotation=75, fontsize=6)
        ax[1, 1].set_xlabel('whole-series property (top 25 by MI)')
        ax[1, 1].set_ylabel('MI with the latent (bits)')
        ax[1, 1].set_title('MI after ranking within class (red: shuffle bar)')
        rho = r['scores']['spearman_pre']
        ax[1, 2].bar(range(len(o)), rho[o], color=ORANGE)
        ax[1, 2].axhline(an.sample_bars['spearman'], color=RED, ls='--', lw=1)
        ax[1, 2].axhline(-an.sample_bars['spearman'], color=RED, ls='--', lw=1)
        ax[1, 2].set_xticks(range(len(o)))
        ax[1, 2].set_xticklabels([sl.names[i] for i in o], rotation=75, fontsize=6)
        ax[1, 2].set_xlabel('whole-series property (same order as the MI plot)')
        ax[1, 2].set_ylabel('Spearman rho with the latent')
        ax[1, 2].set_title('Within-class Spearman (red: shuffle bar, +/-)')
    else:
        ax[1, 1].axis('off')
        ax[1, 2].axis('off')
    title = 'latent {} (sample-level) | ICC {:.2f} | firing {:.4f}'.format(j, S.icc.values[j],
                                                                          S.firing_rate.values[j])
    if not blind:
        title += ' | best {} MI {:.3f} Spearman {:.2f} [{:.2f}, {:.2f}] | {}'.format(
            r['best'], r['mi'], r['spearman'], r.get('spearman_lo', np.nan), r.get('spearman_hi', np.nan),
            'above bar' if r['above_bar'] else 'below bar')
    fig.suptitle(title, x=0.01, ha='left')
    if save:
        _save(an, fig, 'pages_blind' if blind else 'pages', 'latent_{:05d}.png'.format(j))
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def layer0_page(an, j, save=True, show=True, blind=False):
    plt = _style()
    L0 = an.layer0
    i = L0['latents'].index(j)
    v, p = L0['v'][i], L0['p'][i]
    fig, ax = plt.subplots(2, 2, figsize=(16, 8), constrained_layout=True)
    o = np.argsort(-np.abs(v))
    ax[0, 0].plot(v, color=BLUE, lw=0.6)
    ax[0, 0].set_xlabel('sensor index')
    ax[0, 0].set_ylabel('weight v_i (per standardized input unit)')
    ax[0, 0].set_title('Sensor-weight map v_i (standardized input units), all {} sensors'.format(len(v)))
    ax[0, 1].bar(range(20), v[o[:20]], color=[BLUE if x > 0 else ORANGE for x in v[o[:20]]])
    ax[0, 1].set_xticks(range(20))
    ax[0, 1].set_xticklabels([an.site.channel_names[k] for k in o[:20]], rotation=75, fontsize=6)
    ax[0, 1].set_xlabel('sensor (blue = positive, orange = negative weight)')
    ax[0, 1].set_ylabel('weight v_i')
    ax[0, 1].set_title('Top 20 sensors by |v_i|')
    ax[1, 0].plot([an.site.position_label(t) for t in range(len(p))], p, color=INK)
    ax[1, 0].set_xticks(range(0, len(p), 12))
    ax[1, 0].set_xlabel('time of day (HH:MM)')
    ax[1, 0].set_ylabel('positional term p_i(t)')
    ax[1, 0].set_title('Time-of-day profile p_i(t) (positional term incl. bias)')
    vals = [L0['var_sensor'][i], L0['var_pos'][i], L0['cov2'][i]]
    ax[1, 1].bar(['Var(sensor)', 'Var(position)', '2 Cov'], vals, color=[BLUE, ORANGE, MUTED])
    ax[1, 1].set_xlabel('component of the pre-activation')
    ax[1, 1].set_ylabel('variance')
    ax[1, 1].set_title('Variance split of the pre-activation')
    row = L0['table'].set_index('latent').loc[j]
    fig.suptitle('latent {} | TST-ft PEMS-SF layer 0 | decomposition from {} | label from weights: {}'.format(
        j, L0['source'], row['label_from_weights']), x=0.01, ha='left')
    if save:
        _save(an, fig, 'pages', 'latent_{:05d}.png'.format(j))
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def make_pages(an, latents=None, only_above_bar=False, show=False):
    lat = latents if latents is not None else list(an.results) + list(getattr(an, 'sample_results', {}))
    out = []
    for j in lat:
        if only_above_bar:
            r = an.results.get(j) or an.sample_results.get(j)
            if not (r.get('best') if 'path' not in r else r.get('above_bar')):
                continue
        latent_page(an, j, save=True, show=show)
        out.append(j)
    return out


# ======================================================================================================================
# Step 11 plots and tools
# ======================================================================================================================
def summary_scatter(an, save=True, show=True):
    plt = _style()
    st = an.step11
    fig, a = plt.subplots(figsize=(5.5, 5.2), constrained_layout=True)
    if 'check_auroc' in st:
        lab = an.labels.set_index('latent')
        x = [lab.loc[j, 'auroc'] for j in st.latent]
        y = st.check_auroc.values
        ok = st.get('check_ok', np.zeros(len(st), bool)).fillna(False).astype(bool).values
        a.scatter(x, y, c=[GREEN if o else RED for o in ok], s=20)
        a.plot([0, 1], [0, 1], ls='--', color=MUTED)
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        for j, xi, yi in zip(st.latent, x, y):
            a.annotate(str(j), (xi, yi), fontsize=6, color=MUTED)
    a.set_xlabel('matched AUROC, labeling split')
    a.set_ylabel('matched AUROC, checking split')
    a.set_title('Labels hold when points lie near the diagonal (green = check passed)')
    if save:
        _save(an, fig, 'overview', '11_labeling_vs_checking.png')
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def blind_export(an, latents, n=20):
    """Pages without any score for a second person, plus a CSV template to fill in."""
    import pandas as pd
    lat = list(latents)[:n]
    for j in lat:
        latent_page(an, j, save=True, show=False, blind=True)
    tmpl = pd.DataFrame(dict(latent=lat, label='', type='', window='', channel='', direction='', notes=''))
    p = an.path('pages_blind', 'second_person_labels.csv')
    tmpl.to_csv(p, index=False)
    return p


def compare_second_person(an, csv_path):
    """Agreement of the second person's labels with the label table (same channel and window and direction)."""
    import pandas as pd
    other = pd.read_csv(csv_path).fillna('')
    lab = an.labels.set_index('latent')
    rows = []
    for _, r in other.iterrows():
        if r.latent not in lab.index:
            continue
        L = lab.loc[r.latent]
        agree = dict(channel=str(r.channel).strip() == str(L.get('channel', '')).strip() if r.channel else None,
                     window=str(r.window).strip() == str(L.get('window', '')).strip() if r.window else None,
                     direction=(str(r.direction).strip().lower() in str(L.get('direction', '')).lower())
                     if r.direction else None)
        vals = [v for v in agree.values() if v is not None]
        rows.append(dict(latent=r.latent, theirs=r.label, ours=L.get('label'), **agree,
                         agree=bool(vals) and all(vals)))
    out = pd.DataFrame(rows)
    for _, r in out.iterrows():
        an.labels.loc[an.labels.latent == r.latent, 'second_person'] = 'agree' if r.agree else 'disagree'
    return out


def make_quiz(an, j, n=20, seed=0, show=True):
    """20 checking-split tokens (half on, half matched off) drawn without the answer; guess from the label alone."""
    plt = _style()
    rng = np.random.default_rng(seed + int(j))
    ex = pick_examples(an, j, split='check')
    pos = ex['top'][:n // 2]
    neg = (ex['off_matched'] + ex['off_random'])[:n - len(pos)]
    items = [(r, p, 1) for r, p in pos] + [(r, p, 0) for r, p in neg]
    items = [items[i] for i in rng.permutation(len(items))]
    lab = an.labels.set_index('latent').loc[j, 'label'] if hasattr(an, 'labels') else ''
    prop = ex['prop']
    chans = _plot_channels(an, prop, an.ps_chk)
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(4, 5, hspace=0.6)
    s = an.settings
    hw = s.windows.get(an.site.dataset, {}).get('medium') if an.site.kind == 'time' else None
    for k, (r, p, _) in enumerate(items[:20]):
        cell = gs[k // 5, k % 5]
        g = cell.subgridspec(1, 1)
        a = fig.add_subplot(g[0])
        if an.site.kind == 'channel':
            a.plot(an.chk.x_raw[r, :, p], color=INK, lw=0.8)
            a.set_title('#{}: {}'.format(k + 1, an.site.channel_names[p]), fontsize=7)
        else:
            for i, c in enumerate(chans[:2]):
                y = _series(an, an.ps_chk, an.chk, c, r)
                a.plot(y if i == 0 else (y - y.mean()) / (y.std() + 1e-9), lw=0.8, color=[INK, ORANGE][i])
            a.axvline(p, color=RED, lw=0.8)
            if hw:
                a.axvspan(p - hw, p + hw, color=BLUE, alpha=0.08)
            a.set_title('#{}'.format(k + 1), fontsize=8)
        a.tick_params(labelsize=6)
    fig.suptitle('Quiz for latent {}: label = "{}". Which marked tokens fire? Answer guesses=[1/0 x {}]'.format(
        j, lab, len(items)), x=0.01, ha='left')
    if an.site.kind == 'channel':
        fig.supxlabel('time step')
        fig.supylabel('sensor value')
    else:
        fig.supxlabel(_pos_axis(an) + '  (red line = the token to guess)')
        fig.supylabel(' / '.join([chans[0].lstrip('_') + ' value'] + [c.lstrip('_') + ' (orange, z-scored)'
                                                                       for c in chans[1:2]]) if chans else 'value')
    if show:
        plt.show()
    else:
        plt.close(fig)
    return dict(latent=j, answers=[a for _, _, a in items], items=items)


def score_quiz(an, quiz, guesses):
    g = np.asarray(guesses, int)
    a = np.asarray(quiz['answers'], int)[:len(g)]
    acc = float((g == a).mean())
    if hasattr(an, 'labels'):
        an.labels.loc[an.labels.latent == quiz['latent'], 'quiz'] = '{:.0%} of {}'.format(acc, len(g))
    return acc
