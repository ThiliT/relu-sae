"""
sae_discover: bottom-up looks at ReLU-SAE latents that need no property list, and latent families.

The property scoring of Steps 6-7 can only find what the property list measures. These views start from the latent
instead and show what the raw signal looks like where it fires, so a pattern outside the list can still be seen
(and then added as a property with Analysis.add_property and scored properly).

    triggered_average(an, j)       time-token sites: the derived channels in a window around each moment the latent
                                   peaks, averaged, against matched moments where it is off (same class, same
                                   position, another unit when possible). Channel tower: the whole series of the
                                   channel tokens it fires on, against the same channel in matched samples.
    triggered_table(an, latents)   the same as one table: per latent, the channels with the largest
                                   event - baseline difference (in baseline standard deviations) and where it is.
                                   A naming hint, not a label: a label still needs Steps 7-11.
    latent_families(an, thr)       groups of latents whose decoder directions are near copies (average-linkage
                                   clustering on cosine distance, cut at 1 - thr)
    family_ablation(an, runner)    switch whole families off inside the model at once (sae_edits.ablation_effect);
                                   with near-copies, removing one latent leaves its copies doing the same job

Works after Analysis.step5_latents (needs an.summary and an.enc_lab); uses an.ps_lab.channels when Step 6 has run.
"""
from __future__ import annotations

import functools
import warnings

import numpy as np

import sae_pages as pg

DEFAULT_HALF = {'UCIHAR': 32, 'PEMS-SF': 18}      # steps each side: 0.64 s at 50 Hz, 3 h at 10 min per step


def _column(an, j):
    """Values of latent j on the labeling split, [n_samples, n_pos] (0 where off)."""
    if not hasattr(an, '_F_csc'):
        an._F_csc = an.enc_lab['F'].tocsc()
    col = an._F_csc[:, int(j)].toarray().ravel().astype(np.float32)
    return col.reshape(an.lab.n, an.site.n_pos)


def _channels(an):
    """Derived channel series {name: [n, T]} of the labeling split."""
    ps = getattr(an, 'ps_lab', None)
    if ps is not None and ps.channels:
        return dict(ps.channels)
    x = an.lab.x_raw
    names = an.site.channel_names
    if x.shape[-1] <= 12:
        return {names[c]: x[:, :, c] for c in range(x.shape[-1])}
    return {'mean_over_channels': x.mean(-1)}


def _time_unit(an):
    fs = an.settings.fs[an.site.dataset]
    if fs >= 1:
        return 1.0 / fs, 's'
    return 1.0 / fs / 3600.0, 'h'


def _pick_events(V, thr, unit, max_events, per_unit, rng):
    """Peak token of each sample where the latent is on; the strongest first, at most per_unit per unit."""
    n, P = V.shape
    pos = V.argmax(1)
    val = V[np.arange(n), pos]
    cand = np.flatnonzero(val > thr)
    cand = cand[np.argsort(-val[cand], kind='stable')]
    used, out = {}, []
    for i in cand:
        u = unit[i]
        if used.get(u, 0) >= per_unit:
            continue
        used[u] = used.get(u, 0) + 1
        out.append((int(i), int(pos[i])))
        if len(out) >= max_events:
            break
    return out


def _matched(an, V, thr, i, p, k, rng, same_pos=True):
    """k samples of the same class as sample i (another unit when possible) where the latent is off at position p."""
    lab = an.lab
    same = np.flatnonzero((lab.y == lab.y[i]) & (np.arange(lab.n) != i))
    other = same[lab.unit[same] != lab.unit[i]]
    pool = other if len(other) >= k else same
    pool = pool[V[pool, p] <= thr] if same_pos else pool
    if not len(pool):
        return []
    return list(rng.choice(pool, min(k, len(pool)), replace=False))


def _segment(y, t, h):
    T = y.shape[-1]
    out = np.full(2 * h + 1, np.nan, np.float32)
    lo, hi = max(0, t - h), min(T, t + h + 1)
    out[lo - (t - h):hi - (t - h)] = y[lo:hi]
    return out


def _quiet(fn):
    # all-NaN offsets near the series edges are expected: no "Mean of empty slice" warnings
    @functools.wraps(fn)
    def wrapped(*a, **k):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return fn(*a, **k)
    return wrapped


@_quiet
def triggered_average(an, j, half=None, max_events=200, n_base=5, per_unit=None, show=True, save=True, seed=0):
    """What the raw signal looks like where latent j fires (see the module docstring). Returns a dict with the
    event and baseline means / standard deviations and an 'effects' table; draws and saves a figure."""
    j = int(j)
    rng = np.random.default_rng(seed + j)
    S = an.summary.set_index('latent')
    thr = float(S.loc[j, 'on_thr'])
    V = _column(an, j)
    per_unit = per_unit or an.settings.top_per_unit
    if an.site.kind == 'channel':
        return _triggered_channel(an, j, V, thr, max_events, n_base, per_unit, rng, show, save)
    h = int(half or DEFAULT_HALF.get(an.site.dataset, 16))
    ev = _pick_events(V, thr, an.lab.unit, max_events, per_unit, rng)
    chans = _channels(an)
    dt, unit = _time_unit(an)
    offs = np.arange(-h, h + 1)
    res = dict(latent=j, n_events=len(ev), half=h, offsets=offs * dt, time_unit=unit, channels={},
               events=ev, n_units=len({an.lab.unit[i] for i, _ in ev}))
    if not ev:
        res['effects'] = _empty_effects()
        return res
    rows = []
    base = [(b, p) for i, p in ev for b in _matched(an, V, thr, i, p, n_base, rng)]   # same baseline for all channels
    res['n_baseline'] = len(base)
    for name, Y in chans.items():
        E = np.stack([_segment(Y[i], p, h) for i, p in ev])
        B = np.stack([_segment(Y[b], p, h) for b, p in base]) if base else np.full((1, 2 * h + 1), np.nan, np.float32)
        me, se_ = np.nanmean(E, 0), np.nanstd(E, 0)
        mb, sb = np.nanmean(B, 0), np.nanstd(B, 0)
        z = (me - mb) / _pooled_sd(E, B)
        k = int(np.nanargmax(np.abs(z))) if np.isfinite(z).any() else h
        res['channels'][name] = dict(event_mean=me, event_sd=se_, base_mean=mb, base_sd=sb, z=z)
        rows.append(dict(latent=j, channel=name, effect_sd=float(z[k]), offset=float(offs[k] * dt),
                         effect_at_0=float(z[h]), mean_abs_effect=float(np.nanmean(np.abs(z)))))
    import pandas as pd
    res['effects'] = pd.DataFrame(rows).sort_values('effect_sd', key=np.abs, ascending=False).reset_index(drop=True)
    if show or save:
        _plot_time(an, res, show, save)
    return res


MIN_BASELINE = 5           # fewer matched off-series than this -> no effect size (NaN)


def _pooled_sd(E, B):
    """One spread for the effect size: sqrt of the mean of the event and baseline variances (median over offsets
    for series); NaN when the baseline is too small or there is no spread at all."""
    n_b = int(np.isfinite(B).sum()) if np.ndim(B) == 1 else int(np.isfinite(B).any(-1).sum())
    if n_b < MIN_BASELINE:
        return np.nan
    v = 0.5 * (np.nanvar(E, 0) + np.nanvar(B, 0))
    s = float(np.sqrt(np.nanmedian(v))) if np.ndim(v) else float(np.sqrt(v))
    return s if s > 1e-9 else np.nan


def _empty_effects():
    import pandas as pd
    return pd.DataFrame(columns=['latent', 'channel', 'effect_sd', 'offset', 'effect_at_0', 'mean_abs_effect'])


def _plot_time(an, res, show, save, n_show=6):
    plt = pg._style()
    eff = res['effects']
    names = list(eff.channel[:n_show])
    j = res['latent']
    fig, ax = plt.subplots(len(names), 1, figsize=(8.5, 1.65 * len(names) + 0.9), sharex=True, squeeze=False,
                           constrained_layout=True)
    x = res['offsets']
    lab = an.lab
    cls = np.bincount(lab.y[[i for i, _ in res['events']]], minlength=len(an.site.class_names))
    mix = ', '.join('{} {:.0%}'.format(an.site.class_names[k], c / cls.sum()) for k, c in
                    sorted(enumerate(cls), key=lambda kc: -kc[1])[:3] if c)
    fig.suptitle('latent {}: raw signal around its peak ({} events, {} {}s; {})\nblue = where it fires, '
                 'grey = same class and position where it is off; bands = 1 sd'.format(
                     j, res['n_events'], res['n_units'], an.site.unit_name, mix), x=0.01, ha='left', fontsize=10)
    for a, name in zip(ax[:, 0], names):
        c = res['channels'][name]
        a.fill_between(x, c['base_mean'] - c['base_sd'], c['base_mean'] + c['base_sd'], color=pg.FAINT, alpha=0.5,
                       lw=0)
        a.plot(x, c['base_mean'], color=pg.MUTED, lw=1.2, ls='--')
        a.fill_between(x, c['event_mean'] - c['event_sd'], c['event_mean'] + c['event_sd'], color=pg.BLUE,
                       alpha=0.15, lw=0)
        a.plot(x, c['event_mean'], color=pg.BLUE, lw=1.8)
        a.axvline(0, color=pg.INK, lw=0.8, ls=':')
        r = eff[eff.channel == name].iloc[0]
        a.set_title('{}   largest difference {:+.2f} sd at {:+.2f} {}'.format(name, r.effect_sd, r.offset,
                                                                               res['time_unit']), fontsize=8.5)
    ax[-1, 0].set_xlabel('time from the latent\'s peak ({})'.format(res['time_unit']))
    if save:
        fig.savefig(an.path('discover', 'latent_{}_triggered.png'.format(j)), dpi=110, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)


def _triggered_channel(an, j, V, thr, max_events, n_base, per_unit, rng, show, save):
    """Channel tower: token = one whole channel series. Events = the strongest (sample, channel) tokens."""
    import pandas as pd
    lab, site = an.lab, an.site
    x = lab.x_raw                                                   # [n, T, C]
    mu, sd = x.mean((0, 1)), x.std((0, 1)) + 1e-9                    # per channel, labeling split
    n, C = V.shape
    order = np.argsort(-V, axis=None, kind='stable')
    used, ev = {}, []
    for f in order:
        i, c = divmod(int(f), C)
        if V[i, c] <= thr:
            break
        u = lab.unit[i]
        if used.get(u, 0) >= per_unit:
            continue
        used[u] = used.get(u, 0) + 1
        ev.append((i, c))
        if len(ev) >= max_events:
            break
    res = dict(latent=j, n_events=len(ev), events=ev, n_units=len(used), channels={})
    if not ev:
        res['effects'] = _empty_effects()
        return res
    E = np.stack([(x[i, :, c] - mu[c]) / sd[c] for i, c in ev])
    B = [(x[b, :, c] - mu[c]) / sd[c] for i, c in ev for b in _matched(an, V, thr, i, c, n_base, rng)]
    res['n_baseline'] = len(B)
    if len(B) < MIN_BASELINE:
        # it fires on this channel in (almost) every sample of the class: channel identity / class, not a pattern
        print('latent {}: only {} matched off-series (same class and channel, latent off): effect sizes are not '
              'computed; the latent fires on that channel for nearly every sample of the class'.format(j, len(B)))
    B = np.stack(B) if B else np.full((1, x.shape[1]), np.nan, np.float32)

    def stats(Z):
        spec = np.abs(np.fft.rfft(Z - Z.mean(1, keepdims=True), axis=1))
        return dict(level=Z.mean(1), spread=Z.std(1), slope=np.polyfit(np.arange(Z.shape[1]), Z.T, 1)[0],
                    roughness=np.abs(np.diff(Z, axis=1)).mean(1), dom_freq_bin=spec[:, 1:].argmax(1) + 1.0), spec
    se_, spec_e = stats(E)
    if res['n_baseline']:
        sb, spec_b = stats(B)
    else:
        sb, spec_b = {k: np.full(1, np.nan) for k in se_}, np.full_like(spec_e[:1], np.nan)
    rows = []
    for k in se_:
        pooled = _pooled_sd(se_[k], sb[k])
        rows.append(dict(latent=j, channel='(series) ' + k,
                         effect_sd=float((np.nanmean(se_[k]) - np.nanmean(sb[k])) / pooled),
                         offset=np.nan, effect_at_0=np.nan, mean_abs_effect=np.nan))
    share = np.bincount([c for _, c in ev], minlength=C) / len(ev)
    res.update(event_series=E, base_series=B, spec_event=spec_e.mean(0), spec_base=spec_b.mean(0),
               channel_share=share, effects=pd.DataFrame(rows).sort_values('effect_sd', key=np.abs,
                                                                            ascending=False).reset_index(drop=True))
    if show or save:
        plt = pg._style()
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
        top = np.argsort(-share)[:min(C, 12)]
        ax[0].bar(range(len(top)), share[top], color=pg.BLUE)
        ax[0].set_xticks(range(len(top)))
        ax[0].set_xticklabels([site.channel_names[c] for c in top], rotation=45, ha='right', fontsize=7)
        ax[0].set_title('which channel tokens it fires on (share of events)')
        t = np.arange(E.shape[1])
        for Z, col, lab_ in ((B, pg.MUTED, 'matched, off'), (E, pg.BLUE, 'where it fires')):
            m, s_ = Z.mean(0), Z.std(0)
            ax[1].fill_between(t, m - s_, m + s_, color=col, alpha=0.15, lw=0)
            ax[1].plot(t, m, color=col, lw=1.6, label=lab_)
        ax[1].legend(frameon=False, fontsize=8)
        ax[1].set_title('channel series, standardized per channel (mean, 1 sd)')
        ax[1].set_xlabel('time step')
        fq = np.fft.rfftfreq(E.shape[1], 1 / an.settings.fs[site.dataset]) if an.settings.fs[site.dataset] >= 1 \
            else np.arange(len(res['spec_event']))
        ax[2].plot(fq[1:], res['spec_base'][1:], color=pg.MUTED, ls='--', label='matched, off')
        ax[2].plot(fq[1:], res['spec_event'][1:], color=pg.BLUE, lw=1.6, label='where it fires')
        ax[2].set_yscale('log')
        ax[2].legend(frameon=False, fontsize=8)
        ax[2].set_title('mean amplitude spectrum')
        ax[2].set_xlabel('Hz' if an.settings.fs[site.dataset] >= 1 else 'cycles per series')
        e0 = res['effects'].iloc[0]
        fig.suptitle('latent {}: {} channel-token events on {} {}s; largest series difference: {} {:+.2f} sd'.format(
            j, len(ev), len(used), site.unit_name, e0.channel, e0.effect_sd), x=0.01, ha='left', fontsize=10)
        if save:
            fig.savefig(an.path('discover', 'latent_{}_triggered.png'.format(j)), dpi=110, bbox_inches='tight')
        if show:
            plt.show()
        plt.close(fig)
    return res


def triggered_table(an, latents, n_channels=3, **kw):
    """One row per latent: its strongest event-vs-baseline differences as a naming hint."""
    import pandas as pd
    S = an.summary.set_index('latent')
    rows = []
    for j in latents:
        r = triggered_average(an, int(j), show=False, save=False, **kw)
        eff = r['effects'].head(n_channels)
        unit = r.get('time_unit', '')
        if r['n_events'] and r.get('n_baseline', 0) < MIN_BASELINE:
            hint = ('no matched off-tokens: it fires at this {} for nearly every sample of the class '
                    '(identity / class, not a signal pattern)'.format('channel' if an.site.kind == 'channel'
                                                                        else 'position'))
        else:
            hint = '; '.join('{} {:+.1f} sd{}'.format(e.channel, e.effect_sd,
                                                      '' if not np.isfinite(e.offset) else
                                                      ' at {:+.2f} {}'.format(e.offset, unit))
                             for e in eff.itertuples() if np.isfinite(e.effect_sd))
        row = dict(latent=int(j), category=S.loc[int(j), 'category'], main_class=S.loc[int(j), 'main_class_name'],
                   n_events=r['n_events'], n_units=r['n_units'],
                   top_effect_sd=float(eff.effect_sd.iloc[0]) if len(eff) else np.nan, hint=hint)
        if an.site.kind == 'channel' and r['n_events']:
            c = int(np.argmax(r['channel_share']))
            row['main_channel'] = '{} ({:.0%})'.format(an.site.channel_names[c], r['channel_share'][c])
        rows.append(row)
    tab = pd.DataFrame(rows)
    if len(tab):
        tab = tab.sort_values('top_effect_sd', key=np.abs, ascending=False).reset_index(drop=True)
        tab.to_csv(an.path('discover', 'triggered_table.csv'), index=False)
    return tab


# ======================================================================================================================
# families of near-duplicate latents
# ======================================================================================================================
def latent_families(an, thr=0.9):
    """Average-linkage clusters of the alive latents on decoder cosine distance, cut at 1 - thr. Returns a table
    (one row per family of 2 or more latents, largest first) and sets an.family (latent -> family id, -1 = alone)."""
    import pandas as pd
    import torch
    from scipy.cluster.hierarchy import fcluster, linkage
    S = an.summary.set_index('latent')
    alive = np.flatnonzero(S.n_nonzero.values > 0)
    W = torch.nn.functional.normalize(an.sw.W_dec.detach().float(), dim=1)[torch.as_tensor(alive)].cpu().numpy()
    fam = np.full(len(S), -1, np.int64)
    if len(alive) >= 2:
        Z = linkage(W.astype(np.float64), method='average', metric='cosine')
        lab = fcluster(Z, t=1 - thr, criterion='distance')
        sizes = np.bincount(lab)
        multi = [c for c in np.unique(lab) if sizes[c] >= 2]
        multi.sort(key=lambda c: -sizes[c])
        for k, c in enumerate(multi):
            fam[alive[lab == c]] = k
    an.family = fam
    labels = getattr(an, 'labels', None)
    rows = []
    for k in range(fam.max() + 1):
        mem = np.flatnonzero(fam == k)
        mem = mem[np.argsort(-S.loc[mem, 'firing_rate'].values)]
        Wm = W[np.searchsorted(alive, mem)]
        c = Wm @ Wm.T
        row = dict(family=k, size=len(mem), members=[int(m) for m in mem], representative=int(mem[0]),
                   min_cosine=float(c.min()), firing_rate_max=float(S.loc[mem, 'firing_rate'].max()),
                   categories=S.loc[mem, 'category'].value_counts().to_dict(),
                   main_classes=S.loc[mem, 'main_class_name'].value_counts().head(3).to_dict())
        if labels is not None and len(labels):
            L = labels[labels.latent.isin(mem) & labels.best.notna()]
            if len(L):
                b = L.sort_values('mi', ascending=False).iloc[0]
                row.update(family_label=b.label, label_from=int(b.latent), n_labeled=len(L))
        rows.append(row)
    tab = pd.DataFrame(rows)
    n_in = int((fam >= 0).sum())
    print('{} families of 2+ latents hold {} of {} alive latents ({} stand alone); decoder cosine cut {}'.format(
        len(tab), n_in, len(alive), len(alive) - n_in, thr))
    if len(tab):
        tab.to_csv(an.path('families.csv'), index=False)
    return tab


def family_ablation(an, runner, families=None, min_size=2, max_families=40, n_samples=512):
    """Switch each family off as a whole inside the model (all members at once). families: the table of
    latent_families (default: computed). Returns the ablation table with the family id."""
    import sae_edits as se
    if families is None:
        families = latent_families(an)
    fam = families[families['size'] >= min_size].head(max_families)
    if not len(fam):
        print('no family of {} or more latents'.format(min_size))
        return fam
    tab = se.ablation_effect(an, runner, [list(m) for m in fam.members], n_samples=n_samples)
    tab.insert(0, 'family', fam.family.values)
    tab.insert(1, 'size', fam['size'].values)
    if 'family_label' in fam:
        tab.insert(2, 'family_label', fam['family_label'].values)
    tab.to_csv(an.path('ablation_families.csv'), index=False)
    return tab
