"""
sae_analysis: the per-site driver of the plan (Steps 1-11; Step 12 is in sae_edits, plots in sae_pages).

    an = Analysis('vanilla', 'UCIHAR', 2)
    an.step1_scope(); an.step2_describe(); an.step3_rules(); an.step4_encode(); an.step5_latents()
    an.step6_properties(); an.step7_score(); an.step10_labels(); an.step11_checks(); an.save()

Outputs (out_dir/<site>/): scope.json, settings.json, latent_summary.csv, token_table_label.csv.gz,
scores_label.csv (latent x property), latent_results.csv, label_table.csv, step11_*.csv, bars.json, plots and pages.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch

import sae_props as sp
import sae_scoring as sc
try:                                    # the standard property set (optional: classic notebooks copy
    import sae_standard as st           # only their own list of code files)
except ImportError:                     # pragma: no cover
    st = None
from sae_props import log


def pd_series_of(values, index):
    import pandas as pd
    return pd.Series(list(values), index=index, dtype=object)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


RESULT_COLUMNS = ['latent', 'path', 'mode', 'mode_reason', 'pool', 'bar', 'top', 'top_mi', 'best', 'above_bar',
                  'n_passed', 'mi', 'mi_lo', 'mi_hi', 'auroc', 'auroc_lo', 'auroc_hi', 'best_bin_auroc', 'best_bin',
                  'spearman', 'strength_rho', 'strength_ok', 'random_off_auroc', 'mi_all', 'runner_up', 'tied', 'note',
                  'firing_rate', 'icc', 'n_units', 'main_class', 'class_enrich', 'pos_flag']
LABEL_COLUMNS = ['latent', 'site', 'path', 'label', 'property', 'category', 'window_span', 'feature', 'type', 'best',
                 'window', 'channel', 'added',
                 'direction', 'mi',
                 'mi_lo', 'mi_hi', 'auroc', 'auroc_lo', 'auroc_hi', 'best_bin_auroc', 'best_bin', 'spearman', 'mi_all',
                 'bar', 'above_bar', 'runner_up', 'tied', 'tied_unresolved', 'strength_ok', 'event_or_state',
                 'median_on_run', 'icc', 'main_class', 'top_units', 'firing_rate', 'n_units', 'notes']


class Analysis:
    def __init__(self, model, dataset, layer, tower=None, input_root='/kaggle/input',
                 out_dir='/kaggle/working/analysis', settings=None, device=None, pilot=False, h5_path=None):
        self.t0 = time.time()
        self.site = sp.Site(model, dataset, layer, tower, input_root=input_root, h5_path=h5_path)
        self.settings = settings or sp.Settings()
        self.device = torch.device(device) if device else sp.default_device()
        self.pilot = pilot
        self.out = os.path.join(out_dir, self.site.name + ('_pilot' if pilot else ''))
        os.makedirs(self.out, exist_ok=True)
        self.rng = np.random.default_rng(self.settings.seed)
        self.timings = {}
        self.manual = {}
        self.added = []
        log('site {} | {} | acts/{} {} | device {}'.format(self.site.name, self.site.kind, self.site.acts_key,
                                                           self.site.acts_shape, self.device))

    def _time(self, k, t):
        self.timings[k] = round(time.time() - t, 1)

    def path(self, *p):
        q = os.path.join(self.out, *p)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        return q

    # ------------------------------------------------------------------------------------------------ Step 1
    def step1_scope(self, sae_choice='auto', sae_paths=(), center=None):
        """center: keep only SAEs trained with this centring ('none' | 'window' | 'token' | 'both'); None = any."""
        import pandas as pd
        t = time.time()
        rows, ok, rep = self.site.capture_checks()
        checks = pd.DataFrame(rows)
        cands = sp.find_sae_candidates(self.site, extra_paths=sae_paths, center=center)
        evals = [sp.evaluate_sae(self.site, c, self.device) for c in cands]
        chosen, why = sp.choose_sae(evals, sae_choice)
        self.sw = sp.SAEWrap(chosen['path'], self.device)
        self.sae_choice = dict(chosen, reason=why)
        scope = self.site.scope()
        scope.update(sae=dict(path=chosen['path'], kind=chosen['kind'], d_sae=chosen['d_sae'],
                              act_scale=chosen['act_scale'], val_var_explained=chosen['val_var_explained'],
                              logged_val_var_explained=chosen['logged_val_var_explained'],
                              dead_frac=chosen['dead_frac'], near_duplicates=chosen['near_duplicates'],
                              center=chosen.get('center', 'none'),
                              val_var_explained_full=chosen.get('val_var_explained_full'),
                              reason=why), capture_checks_passed=ok, capture_report=rep,
                     cls_note='vanilla: position 0 = [CLS] is dropped; token p = time step p'
                     if self.site.cls_position is not None else '')
        self.scope = scope
        with open(self.path('scope.json'), 'w') as f:
            json.dump(_jsonable(scope), f, indent=1)
        self._time('step1', t)
        return dict(checks=checks, checks_ok=ok, report=rep, sae_table=pd.DataFrame(evals), chosen=chosen, why=why)

    # ------------------------------------------------------------------------------------------------ Step 2
    def step2_describe(self):
        import pandas as pd
        s, site = self.settings, self.site
        win = sp.window_table(site, s)
        if site.kind == 'channel':
            ch = pd.DataFrame([dict(channel=c, note='one token = this channel\'s whole series') for c in
                               (site.channel_names if site.C <= 20 else site.channel_names[:5] + ['...'])])
        else:
            ch = pd.DataFrame([dict(channel=c) for c in s.channels[site.dataset]])
            if site.dataset == 'UCIHAR':
                ch['units'] = ['g' if 'acc' in c or 'grav' in c else 'rad/s' for c in ch.channel]
                ch['from x_raw'] = [{'acc_norm': '||body_acc_xyz||', 'gyro_norm': '||body_gyro_xyz||'}.get(
                    c, 'total_acc - body_acc' if c.startswith('grav') else 'raw') for c in ch.channel]
        notes = []
        if site.kind == 'channel':
            notes.append('channel tower: no positional encoding, shared Linear(T -> d), order-free attention; it can '
                         'tell channels apart only by content. Cross-sample matching on channel.')
        if site.kind == 'layer0':
            notes.append('TST-ft PEMS-SF block input: Linear(963 -> d) of one time step + learnable positional '
                         'encoding; labels read off the weights (exact decomposition).')
        if site.use_past:
            notes.append('GTN step tower trained with mask=True (causal): past-only windows t-8..t and t-32..t added.')
        if site.fam == 'gtn':
            notes.append('GTN settings from the file: {}'.format(site.gtn_settings))
        return dict(windows=win, channels=ch, notes=notes)

    # ------------------------------------------------------------------------------------------------ Step 3
    def step3_rules(self):
        import pandas as pd
        s, site = self.settings, self.site
        n_lab = int((site.mi_split == 0).sum())
        n_chk = int((site.mi_split == 1).sum())
        u_lab = len(np.unique(site.unit[site.mi_split == 0]))
        u_chk = len(np.unique(site.unit[site.mi_split == 1]))
        rules = [
            ('split', 'labeling = MI-train ({} samples, {} {}s); checking = MI-test ({} samples, {} {}s); checking used '
             'only in Step 11'.format(n_lab, u_lab, site.unit_name, n_chk, u_chk, site.unit_name)),
            ('minimum evidence', 'labeled only if on in >= {} {}s (labeling) / >= {} (checking)'.format(
                s.min_units_label[site.dataset], site.unit_name, s.min_units_check[site.dataset])),
            ('uncertainty', 'bootstrap over whole {}s, {} resamples'.format(site.unit_name, s.n_boot)),
            ('nulls', 'circular shift (within-sample matching), between-sample swap (cross-sample), sample shuffle '
                      '(sample-level); offsets / partners shared across properties within a run'),
            ('best-property bar', '{:.0%} quantile of run maxima over all properties; {} runs per pool; pools = '
                                  '{} firing-rate x {} autocorrelation bins'.format(
                                      s.bar_quantile, s.n_null_runs, s.fr_pool_bins, s.ac_pool_bins)),
            ('other properties', 'Westfall-Young step-down on the same runs'),
            ('checking bar', 'single-property bar: {:.0%} quantile of that property\'s own null'.format(
                s.bar_quantile)),
            ('baselines', 'model neurons ({}) and random directions ({}): comparison only'.format(
                s.n_neurons, s.n_random_dirs)),
            ('on', 'ReLU value > {:.0%} of the latent\'s 99th percentile of non-zero values'.format(s.on_frac_of_p99)),
            ('dead / dense', 'never on / on in > {:.0%} of tokens'.format(s.dense_rate)),
            ('sample-level', 'ICC of the pre-activation > {}'.format(s.icc_sample_level)),
            ('position-preferring', 'position entropy < {:.0%} of maximum (flag; matched on position)'.format(
                s.pos_entropy_flag)),
            ('examples', 'top {} (<= {} per {}, <= {} per chain); middle {} per decile; off {} matched + {} random'
             .format(s.n_top, s.top_per_unit, site.unit_name, s.top_per_chain, s.mid_per_decile, s.n_off_matched,
                     s.n_off_random)),
            ('bins / first round', '{} equal-count bins / {} latents'.format(s.n_bins, s.first_round)),
            ('token confidence', 'clear: above bar; matched AUROC >= {} or <= {} (or best-bin >= {}); checking same '
                                 'direction above single bar; strength agrees; multivariate unique; plots agree. '
                                 'partial: one check weaker (AUROC {}-{})'.format(
                                     s.auroc_clear, 1 - s.auroc_clear, s.auroc_clear, s.auroc_partial, s.auroc_clear)),
            ('sample confidence', 'clear: |Spearman| >= {} within class, Spearman and MI above the shuffle bar, '
                                  'checking same direction; partial: |Spearman| >= {}'.format(
                                      s.spearman_clear, s.spearman_partial)),
            ('frozen', 'yes (pilot)' if s.frozen else 'NO - defaults or pilot in progress'),
        ]
        s.save(self.path('settings.json'))
        return pd.DataFrame(rules, columns=['rule', 'value'])

    # ------------------------------------------------------------------------------------------------ Step 4
    def step4_encode(self, splits=('label', 'check')):
        import pandas as pd
        t = time.time()
        self.lab = sp.SplitData(self.site, 'label')
        self.chk = sp.SplitData(self.site, 'check') if 'check' in splits else None
        self.enc_lab = sp.encode_split(self.site, self.lab, self.sw, stats=True)
        self.enc_chk = sp.encode_split(self.site, self.chk, self.sw, stats=False) if self.chk else None
        valid = {}
        if self.site.kind == 'time':
            for w, h in self.settings.windows[self.site.dataset].items():
                m = np.zeros(self.site.n_pos, bool)
                m[h:self.site.T - h] = True
                valid[w] = m
            if self.site.use_past:
                for L in self.settings.past_windows:
                    m = np.zeros(self.site.n_pos, bool)
                    m[L:] = True
                    valid['past{}'.format(L)] = m
        self.valid_pos = valid
        self.tokens_lab = self.lab.token_table(valid)
        info = dict(label_tokens=len(self.tokens_lab), label_l0=self.enc_lab['l0'],
                    label_nnz=int(self.enc_lab['F'].nnz), seconds=self.enc_lab['seconds'])
        if self.chk:
            self.tokens_chk = self.chk.token_table(valid)
            info.update(check_tokens=len(self.tokens_chk), check_l0=self.enc_chk['l0'])
        if self.site.dataset == 'UCIHAR':
            info.update(chains_label=int(self.lab.chain.max()) + 1,
                        chains_check=int(self.chk.chain.max()) + 1 if self.chk else None)
        self._time('step4', t)
        return info

    def on_mask_from_F(self, F, j, thr, n, P):
        col = F[:, j].tocoo()
        m = np.zeros(n * P, bool)
        m[col.row[col.data > thr]] = True
        return m.reshape(n, P)

    # ------------------------------------------------------------------------------------------------ Step 5
    def step5_latents(self, n_first=None, must=()):
        t = time.time()
        s = self.settings
        self.summary, self.enrich = sp.latent_summary(self.site, self.lab, self.enc_lab, s)
        n = n_first or (20 if self.pilot else s.first_round)
        self.first_round, self.first_why = sp.select_first_round(self.summary, s, n=n, must=must)
        self.summary['first_round'] = self.summary.latent.isin(self.first_round)
        self.summary['why'] = [self.first_why.get(int(j), '') for j in self.summary.latent]
        self._load_pre(self.first_round)
        self.base_lab, self.base_names = sp.baseline_projections(self.site, self.lab, s.n_neurons,
                                                                 s.n_random_dirs, s.seed, sw=self.sw)
        self.summary.to_csv(self.path('latent_summary.csv'), index=False)
        self._time('step5', t)
        counts = self.summary.category.value_counts().to_dict()
        counts['position-preferring (flag)'] = int(self.summary.pos_flag.sum())
        return counts

    def _load_pre(self, latents):
        self.col = {int(j): i for i, j in enumerate(latents)}
        self.pre_lab = sp.pre_activations(self.site, self.lab, self.sw, latents)
        self.pre_chk = sp.pre_activations(self.site, self.chk, self.sw, latents) if self.chk else None

    def latent_data(self, j, split='label'):
        thr = float(self.summary.on_thr.values[j])
        arr = self.pre_lab if split == 'label' else self.pre_chk
        if int(j) in self.col:
            pre = arr[:, :, self.col[int(j)]]
        else:
            sd = self.lab if split == 'label' else self.chk
            pre = sp.pre_activations(self.site, sd, self.sw, [int(j)])[:, :, 0]
        return sc.LatentData(pre.astype(np.float32), thr=thr, name='latent {}'.format(j))

    # ------------------------------------------------------------------------------------------------ Step 6
    def step6_properties(self, check=True):
        t = time.time()
        s, site = self.settings, self.site
        self.clusters = None
        if site.dataset == 'PEMS-SF' and site.kind != 'channel':
            self.clusters = sp.pems_clusters(self.lab.x_raw, s.n_pems_clusters, s.seed)
            np.save(self.path('pems_sensor_clusters.npy'), self.clusters)
        self.ps_lab = sp.compute_properties(site, self.lab, s, self.clusters)
        # the checking split uses the labeling split's average day (PEMS-SF seasonality), like the sensor clusters
        self.ps_chk = (sp.compute_properties(site, self.chk, s, self.clusters, reference=self.ps_lab.reference)
                       if (check and self.chk) else None)
        self.prep_lab = sc.Prepared(self.ps_lab, self.lab, s)
        self.prep_chk = None
        self.ps_lab.meta.to_csv(self.path('property_list.csv'), index=False)
        self._time('step6', t)
        m = self.ps_lab.meta
        return dict(token_properties=len(m), ranked=int((m.role == 'rank').sum()),
                    sample_properties=len(self.ps_lab.sample_values),
                    within_matched=int((m.match == 'within').sum()), cross_matched=int((m.match == 'cross').sum()),
                    prepare_seconds=round(self.prep_lab.seconds, 1))

    def _engine(self, prep, mode):
        key = (id(prep), mode)
        if not hasattr(self, '_engines'):
            self._engines = {}
        if key not in self._engines:
            self._engines[key] = sc.NullEngine(prep, self.settings, self.device, mode)
        return self._engines[key]

    def _med_half(self):
        if self.site.kind != 'time':
            return 1
        return math.ceil((2 * self.settings.windows[self.site.dataset]['medium'] + 1) / 2)

    # ------------------------------------------------------------------------------------------------ Step 7
    def step7_score(self, latents=None, n_runs=None, verbose=True):
        """Score every analyzed latent against every property; pooled nulls; bars; step-down; details."""
        import pandas as pd
        t = time.time()
        s = self.settings
        n_runs = n_runs or s.n_null_runs
        lat = list(self.first_round if latents is None else latents)
        summ = self.summary
        tok = [j for j in lat if summ.category.values[j] == 'token-level']
        smp = [j for j in lat if summ.category.values[j] == 'sample-level']
        # modes and pools
        rows = []
        for j in tok:
            ld = self.latent_data(j)
            mode, why = sc.latent_mode(self.site, summ.iloc[j], ld, s, self._med_half())
            rows.append(dict(latent=j, mode=mode, mode_reason=why, firing_rate=summ.firing_rate.values[j],
                             ac1=summ.ac1.values[j]))
        modes = pd.DataFrame(rows)
        self.pool_edges = {}
        pools, pool_of = self._pools(modes) if len(modes) else ({}, {})
        self.pools = pools
        runs_for = {}
        for key, mem in pools.items():
            draw = self.rng.choice(mem, n_runs, replace=True)
            for r, j in enumerate(draw):
                runs_for.setdefault(int(j), []).append((key, r))
        self.null_M = {key: None for key in pools}
        self.results = {}
        self.score_rows = []
        for i, j in enumerate(tok):
            mode = modes.set_index('latent').loc[j, 'mode']
            res = self._score_latent(j, mode, runs_for.get(j, []))
            res['mode_reason'] = modes.set_index('latent').loc[j, 'mode_reason']
            res['pool'] = pool_of.get(j)
            self.results[j] = res
            if verbose and (i % 20 == 0 or i == len(tok) - 1):
                log('  step 7: {}/{} token-level latents scored ({:.0f} s)'.format(i + 1, len(tok), time.time() - t))
        self.bars = {}
        for key, M in self.null_M.items():
            if M is None:
                continue
            self.bars[key] = float(np.quantile(M.max(1), s.bar_quantile))
        for j, res in self.results.items():
            self._decide(j, res)
        self.sample_results = self._sample_level(smp, n_runs) if smp else {}
        self._baselines()
        if self.site.kind == 'layer0':
            self.layer0 = self.layer0_decomposition(lat)
        self.scores = pd.DataFrame(self.score_rows)
        self.scores.to_csv(self.path('scores_label.csv'), index=False)
        self.latent_results_table().to_csv(self.path('latent_results.csv'), index=False)
        with open(self.path('bars.json'), 'w') as f:
            json.dump(_jsonable({'{}|{}|{}'.format(*k): v for k, v in self.bars.items()}), f, indent=1)
        self._time('step7', t)
        return self.latent_results_table()

    def _pools(self, modes):
        s = self.settings
        pools, pool_of = {}, {}
        for mode, g in modes.groupby('mode'):
            fr = g.firing_rate.values
            ac = np.nan_to_num(g.ac1.values)
            nf = int(min(s.fr_pool_bins, max(1, len(g) // max(s.min_pool_size * s.ac_pool_bins, 1))))
            fe = np.quantile(fr, np.linspace(0, 1, nf + 1)[1:-1]) if nf > 1 else np.array([])
            fb = np.searchsorted(fe, fr, side='right')
            ae = np.median(ac) if (s.ac_pool_bins > 1 and len(g) >= 2 * s.min_pool_size) else None
            ab = (ac > ae).astype(int) if ae is not None else np.zeros(len(g), int)
            keys = list(zip(fb, ab))
            for b in range(nf):                          # merge AC halves of an FR bin if one is too small
                sel = fb == b
                if ae is not None and min((ab[sel] == 0).sum(), (ab[sel] == 1).sum()) < s.min_pool_size:
                    ab[sel] = 0
            keys = list(zip(fb, ab))
            self.pool_edges[mode] = dict(fr=fe.tolist(), ac=None if ae is None else float(ae))
            for j, (b1, b2) in zip(g.latent.values, keys):
                k = (mode, int(b1), int(b2))
                pools.setdefault(k, []).append(int(j))
                pool_of[int(j)] = k
        return pools, pool_of

    def pool_for(self, mode, fr, ac):
        e = self.pool_edges.get(mode)
        if e is None:
            return None
        b1 = int(np.searchsorted(np.asarray(e['fr']), fr, side='right'))
        b2 = int(e['ac'] is not None and ac > e['ac'])
        for key in ((mode, b1, b2), (mode, b1, 0)):
            if key in self.bars:
                return key
        cand = [k for k in self.bars if k[0] == mode]
        return min(cand, key=lambda k: abs(k[1] - b1) + abs(k[2] - b2)) if cand else None

    def _score_latent(self, j, mode, runs, prep=None, record=True):
        s = self.settings
        prep = prep or self.prep_lab
        ld = self.latent_data(j)
        eng = self._engine(prep, mode)
        pre_t = eng.pre_tensors(ld)
        real = eng.mi_real(ld, pre_t)
        if runs:
            M = eng.mi_null(ld, len(runs), self.rng, pre_t)
            for (key, r), row in zip(runs, M):
                if self.null_M[key] is None:
                    self.null_M[key] = np.full((s.n_null_runs, len(eng.names)), np.nan)
                self.null_M[key][r] = row
        names = eng.names
        meta = prep.meta
        auroc = np.full(len(names), np.nan)
        mi_all = np.full(len(names), np.nan)
        for i, nm in enumerate(names):
            em = sc.eff_match(meta.loc[nm], mode)
            auroc[i] = sc.matched_auroc(prep, ld, nm, em)[0]
            mi_all[i] = sc.all_token_mi(prep, ld, nm)
        order = np.argsort(-real)
        details = {}
        w = sc.unit_bootstrap(self.lab, s.n_boot, self.rng)
        for i in order[:s.top_k_detail]:
            nm = names[i]
            details[nm] = self._detail(prep, ld, nm, sc.eff_match(meta.loc[nm], mode), w)
        if record:
            for i, nm in enumerate(names):
                self.score_rows.append(dict(latent=j, property=nm, mi=real[i], auroc=auroc[i], mi_all=mi_all[i],
                                            match=sc.eff_match(meta.loc[nm], mode)))
        return dict(latent=j, mode=mode, names=names, real=real, auroc=auroc, mi_all=mi_all, details=details)

    def _detail(self, prep, ld, nm, em, w):
        s = self.settings
        tables = sc.per_sample_tables(prep, ld, nm, em)
        a, U, Pp = sc.matched_auroc(prep, ld, nm, em)
        ci, _ = sc.boot_ci(prep, ld, nm, em, w, tables, U, Pp)
        bb, bj, _, _ = sc.best_bin_auroc(prep, ld, nm, em)
        fr, st, rho, n_on = sc.strength_per_bin(prep, ld, nm, em)
        c = prep.centred(nm, em)
        cp = sc.center(ld.pre, np.isfinite(c), em, prep.how) if prep.meta.loc[nm, 'kind'] == 'cont' else ld.pre
        rs = sc.spearman(cp.ravel(), c.ravel()) if prep.meta.loc[nm, 'kind'] == 'cont' else np.nan
        return dict(mi=sc.mi_np(tables.sum(0)), auroc=a, best_bin_auroc=bb, best_bin=bj, spearman=rs, fr_bin=fr,
                    strength_bin=st, strength_rho=rho, random_off_auroc=sc.random_off_auroc(prep, ld, nm, s, self.rng),
                    edges=sc.bin_edges(prep, nm, em), match=em, **ci)

    def _strength_ok(self, d):
        a, rho = d['auroc'], d['strength_rho']
        st = d['strength_bin']
        if np.isfinite(a) and abs(a - 0.5) >= 0.15:
            if not np.isfinite(rho):
                return None
            return bool(np.sign(rho) == np.sign(a - 0.5)) or abs(rho) < 0.2
        bj = d['best_bin']
        if bj is None or bj < 0 or not np.isfinite(st[bj]):
            return None
        return bool(st[bj] >= np.nanmedian(st))

    def _decide(self, j, res):
        s = self.settings
        key = res['pool']
        M = self.null_M.get(key)
        res['bar'] = self.bars.get(key, np.nan)
        names, real = res['names'], res['real']
        if M is None or np.isnan(M).any():
            M = np.nan_to_num(M) if M is not None else np.zeros((1, len(names)))
        order, thr, passed = sc.step_down(real, M, names, s.bar_quantile)
        res['order'], res['stepdown_thr'], res['passed'] = order, thr, passed
        res['passed_names'] = [names[order[k]] for k in range(len(order)) if passed[k]]
        best = None
        fallback_note = ''
        for k in range(len(order)):
            if not passed[k]:
                break
            nm = names[order[k]]
            d = res['details'].get(nm)
            if d is None:
                d = self._detail(self.prep_lab, self.latent_data(j), nm, sc.eff_match(self.prep_lab.meta.loc[nm],
                                                                                       res['mode']),
                                 sc.unit_bootstrap(self.lab, s.n_boot, self.rng))
                res['details'][nm] = d
            ok = self._strength_ok(d)
            if ok is False:
                fallback_note += '{} describes the off regime (strength disagrees); '.format(nm)
                continue
            best = nm
            break
        res['best'] = best
        res['best_mi'] = float(real[order[0]])
        res['top'] = names[order[0]]
        res['runner_up'] = names[order[1]] if len(order) > 1 else None
        res['note'] = fallback_note
        if best is not None:
            d = res['details'][best]
            ru = [names[i] for i in order if names[i] != best][0]
            if ru not in res['details']:
                res['details'][ru] = self._detail(self.prep_lab, self.latent_data(j),
                                                  ru, sc.eff_match(self.prep_lab.meta.loc[ru], res['mode']),
                                                  sc.unit_bootstrap(self.lab, s.n_boot, self.rng))
            dr = res['details'][ru]
            res['runner_up'] = ru
            res['tied'] = bool(d['mi_lo'] <= dr['mi_hi'])
            res['strength_ok'] = self._strength_ok(d)

    # ------------------------------------------------------------------------------------------------ sample-level
    def _sample_level(self, latents, n_runs):
        s = self.settings
        if not latents:
            return {}
        self.sl_lab = sc.SampleLevel(self.site, self.lab, self.ps_lab, s)
        out = {}
        Ms_all, Mi_all = [], []
        draw = self.rng.choice(latents, n_runs, replace=True)
        runs = {int(j): int((draw == j).sum()) for j in latents}
        for j in latents:
            ld = self.latent_data(j)
            r = self.sl_lab.scores(ld)
            if runs[j]:
                Ms, Mi = self.sl_lab.null(ld, runs[j], self.rng)
                Ms_all.append(Ms)
                Mi_all.append(Mi)
            out[j] = dict(latent=j, scores=r)
        Ms_all, Mi_all = np.concatenate(Ms_all), np.concatenate(Mi_all)
        self.sample_bars = dict(spearman=float(np.quantile(np.nanmax(Ms_all, 1), s.bar_quantile)),
                                mi=float(np.quantile(np.nanmax(Mi_all, 1), s.bar_quantile)))
        names = self.sl_lab.names
        for j, res in out.items():
            r = res['scores']
            mi = np.nan_to_num(r['mi_pre'], nan=-1)
            o = np.argsort(-mi)
            b = int(o[0])
            res.update(best=names[b], mi=float(r['mi_pre'][b]), spearman=float(r['spearman_pre'][b]),
                       spearman_on=float(r['spearman_on'][b]), runner_up=names[int(o[1])] if len(o) > 1 else None,
                       above_bar=bool(r['mi_pre'][b] > self.sample_bars['mi'] and
                                      abs(r['spearman_pre'][b]) > self.sample_bars['spearman']))
            lo, hi = self.sl_lab.boot_spearman(self.latent_data(j), b, None, self.rng, min(s.n_boot, 300))
            res.update(spearman_lo=lo, spearman_hi=hi)
            if len(o) > 1:
                r2 = abs(r['spearman_pre'][o[1]])
                res['tied'] = bool(abs(res['spearman']) - r2 < 0.02)
        return out

    # ------------------------------------------------------------------------------------------------ baselines
    def _baselines(self):
        """Neurons and random directions: scored like pre-activations, 'on' = top tokens at a firing rate taken
        from the analyzed latents. Comparison only (never part of a bar)."""
        s = self.settings
        fr = [self.summary.firing_rate.values[j] for j in self.results] or [0.01]
        mode = 'within' if (self.site.dataset == 'UCIHAR' and self.site.kind == 'time') else 'cross'
        eng = self._engine(self.prep_lab, mode)
        rows = []
        for i, nm in enumerate(self.base_names):
            pre = self.base_lab[:, :, i].astype(np.float32)
            rate = float(fr[i % len(fr)])
            thr = np.quantile(pre, 1 - rate)
            ld = sc.LatentData(pre, thr=thr, name=nm)
            real = eng.mi_real(ld)
            k = int(np.argmax(real))
            rows.append(dict(baseline=nm, kind=nm.split('_')[0], firing_rate=rate, best_mi=float(real[k]),
                             best=eng.names[k]))
        import pandas as pd
        self.baselines = pd.DataFrame(rows)
        self.baselines.to_csv(self.path('baselines.csv'), index=False)
        return self.baselines

    # ------------------------------------------------------------------------------------------------ layer 0
    def layer0_decomposition(self, latents, weights=None):
        res = sc.layer0_decomposition(self.site, self.lab, self.sw, latents, weights)
        import pandas as pd
        rows = []
        for i, j in enumerate(res['latents']):
            v, p = res['v'][i], res['p'][i]
            top = np.argsort(-np.abs(v))[:5]
            tot = res['var_sensor'][i] + res['var_pos'][i] + res['cov2'][i]
            share_s = res['var_sensor'][i] / tot if tot > 0 else np.nan
            peak = int(np.argmax(p))
            if share_s >= 0.5:
                lab = 'sensors {} {}'.format(', '.join(self.site.channel_names[k] for k in top[:3]),
                                             'high' if v[top[0]] > 0 else 'low')
            else:
                lab = 'time of day: peak at {}'.format(self.site.position_label(peak))
            rows.append(dict(latent=j, label_from_weights=lab, var_sensor=res['var_sensor'][i],
                             var_position=res['var_pos'][i], two_cov=res['cov2'][i], sensor_share=share_s,
                             top_sensors=[self.site.channel_names[k] for k in top],
                             top_weights=[float(v[k]) for k in top], peak_time=self.site.position_label(peak)))
        res['table'] = pd.DataFrame(rows)
        res['table'].to_csv(self.path('layer0_decomposition.csv'), index=False)
        log('  layer-0 decomposition ({}): activation reconstruction rel. error {:.2e}, pre-activation max |err| '
            '{:.3g} (max |pre| {:.3g})'.format(res['source'], res['act_rel_err'], res['pre_max_abs_err'],
                                               res['pre_max_abs']))
        return res

    # ------------------------------------------------------------------------------------------------ tables
    def latent_results_table(self):
        import pandas as pd
        rows = []
        S = self.summary
        for j, r in self.results.items():
            best = r.get('best')
            d = r['details'].get(best) if best else r['details'].get(r['top'], {})
            rows.append(dict(latent=j, path='token', mode=r['mode'], mode_reason=r.get('mode_reason', ''),
                             pool='{}|{}|{}'.format(*r['pool']) if r.get('pool') else '', bar=r.get('bar'),
                             top=r['top'], top_mi=r['best_mi'], best=best, above_bar=best is not None,
                             n_passed=len(r.get('passed_names', [])),
                             mi=d.get('mi'), mi_lo=d.get('mi_lo'), mi_hi=d.get('mi_hi'), auroc=d.get('auroc'),
                             auroc_lo=d.get('auroc_lo'), auroc_hi=d.get('auroc_hi'),
                             best_bin_auroc=d.get('best_bin_auroc'), best_bin=d.get('best_bin'),
                             spearman=d.get('spearman'), strength_rho=d.get('strength_rho'),
                             strength_ok=r.get('strength_ok'), random_off_auroc=d.get('random_off_auroc'),
                             mi_all=float(r['mi_all'][r['names'].index(best or r['top'])]),
                             runner_up=r.get('runner_up'), tied=r.get('tied', False), note=r.get('note', ''),
                             firing_rate=S.firing_rate.values[j], icc=S.icc.values[j], n_units=S.n_units.values[j],
                             main_class=S.main_class_name.values[j], class_enrich=S.class_enrich_max.values[j],
                             pos_flag=bool(S.pos_flag.values[j])))
        for j, r in getattr(self, 'sample_results', {}).items():
            rows.append(dict(latent=j, path='sample', mode='sample', best=r['best'] if r['above_bar'] else None,
                             top=r['best'], top_mi=r['mi'], above_bar=r['above_bar'], mi=r['mi'],
                             spearman=r['spearman'], spearman_lo=r.get('spearman_lo'),
                             spearman_hi=r.get('spearman_hi'), bar=self.sample_bars['mi'],
                             runner_up=r['runner_up'], tied=r.get('tied', False),
                             firing_rate=S.firing_rate.values[j], icc=S.icc.values[j], n_units=S.n_units.values[j],
                             main_class=S.main_class_name.values[j], class_enrich=S.class_enrich_max.values[j],
                             pos_flag=bool(S.pos_flag.values[j])))
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=RESULT_COLUMNS)

    # ------------------------------------------------------------------------------------------------ events
    def event_or_state(self, j):
        """Auto guess: on-runs shorter than half the medium window -> event; longer than the medium window or
        on in most of the sample -> state."""
        ld = self.latent_data(j)
        runs = []
        for row in ld.on[ld.on.any(1)][:2000]:
            d = np.diff(np.r_[0, row.astype(np.int8), 0])
            st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            runs += list(en - st)
        if not runs:
            return 'n/a', np.nan
        med = float(np.median(runs))
        if self.site.kind != 'time':
            return 'n/a (no time axis)', med
        W = 2 * self.settings.windows[self.site.dataset]['medium'] + 1
        if med >= W or ld.on[ld.on.any(1)].mean() > 0.5:
            return 'state', med
        if med <= W / 4:
            return 'event', med
        return 'in between', med

    # ------------------------------------------------------------------------------------------------ Step 10
    def step10_labels(self):
        """Draft label table from the scores. Plot-based decisions are added with set_manual()."""
        import pandas as pd
        s, site = self.settings, self.site
        rows = []
        S = self.summary
        meta = self.prep_lab.meta
        for j, r in self.results.items():
            best = r.get('best')
            row = dict(latent=j, site=site.name, path='token', icc=S.icc.values[j], main_class=S.main_class_name.values[j],
                       firing_rate=S.firing_rate.values[j], n_units=S.n_units.values[j])
            units = self._top_units(j)
            row['top_units'] = units
            es, med = self.event_or_state(j)
            row['event_or_state'], row['median_on_run'] = es, med
            row['bar'] = r.get('bar')
            if best:
                d = r['details'][best]
                m = meta.loc[best]
                direction = sc.direction_text(m, d['auroc'], d['best_bin'], d['edges'])
                label = sc.label_text(site, s, m, direction)
                if st is not None and st.is_std_row(m):
                    label = st.standard_label(site, s, m, d['auroc'], d['best_bin'], d['edges'])
                    row.update(st.label_parts(site, s, m))
                    direction = {1: 'high', -1: 'low'}.get(st.direction_of(d['auroc']), 'bin {}'.format(
                        d['best_bin'] + 1 if d['best_bin'] is not None else '?'))
                row.update(label=label, feature=sp.feature_of(m['prop']),
                           type='token signal', best=best,
                           window=m['window'], channel=m['channel'], added=bool(m.get('added', False)),
                           mi=d['mi'], mi_lo=d['mi_lo'], mi_hi=d['mi_hi'], auroc=d['auroc'],
                           auroc_lo=d.get('auroc_lo'), auroc_hi=d.get('auroc_hi'),
                           best_bin_auroc=d['best_bin_auroc'], best_bin=d['best_bin'], spearman=d['spearman'],
                           mi_all=float(r['mi_all'][r['names'].index(best)]), runner_up=r.get('runner_up'),
                           tied=r.get('tied', False), tied_unresolved=r.get('tied', False), above_bar=True,
                           strength_ok=r.get('strength_ok'), direction=direction)
            else:
                row.update(label='unclear', type=self._fallback_type(j, r), best=None, above_bar=False,
                           mi=r['best_mi'], runner_up=r.get('runner_up'), top=r['top'],
                           mi_all=float(np.max(r['mi_all'])))
                top = r.get('top')
                if isinstance(top, str) and top in meta.index and st is not None and st.is_std_row(meta.loc[top]):
                    dt = r.get('details', {}).get(top, {})
                    row['label'] = 'unclear (closest: {})'.format(st.standard_label(
                        site, s, meta.loc[top], dt.get('auroc'), dt.get('best_bin'), dt.get('edges')))
                    row.update(st.label_parts(site, s, meta.loc[top]))
            row['notes'] = r.get('note', '')
            rows.append(row)
        for j, r in getattr(self, 'sample_results', {}).items():
            sm = self.ps_lab.sample_meta.loc[r['best']]
            hi = r['spearman'] > 0
            row = dict(latent=j, site=site.name, path='sample', icc=S.icc.values[j],
                       main_class=S.main_class_name.values[j], firing_rate=S.firing_rate.values[j],
                       n_units=S.n_units.values[j], top_units=self._top_units(j), event_or_state='sample-level',
                       best=r['best'], window=sm['window'], channel=sm['channel'], mi=r['mi'],
                       spearman=r['spearman'], spearman_lo=r.get('spearman_lo'), spearman_hi=r.get('spearman_hi'),
                       above_bar=r['above_bar'], bar=self.sample_bars['mi'], runner_up=r['runner_up'],
                       tied=r.get('tied', False), added=False)
            if r['above_bar']:
                row.update(type='sample-level signal', feature=sp.feature_of(sm['prop']),
                           label='whole-series {} of {}, {}'.format(
                    sm['prop'].replace('_', ' '), sm['channel'], 'high' if hi else 'low'), direction='high' if hi
                    else 'low')
                if st is not None and st.is_std_row(sm):
                    row.update(label=st.standard_label(site, s, sm, sign=r['spearman']), **st.label_parts(site, s, sm))
            else:
                row.update(type='unclear', label='unclear (sample-level)')
                if st is not None and st.is_std_row(sm):
                    row['label'] = 'unclear (sample-level; closest: {})'.format(
                        st.standard_label(site, s, sm, sign=r['spearman']))
                    row.update(st.label_parts(site, s, sm))
            rows.append(row)
        self.labels = pd.DataFrame(rows) if rows else pd.DataFrame(columns=LABEL_COLUMNS)
        for c in ('plots_agree', 'check_ok', 'mv_ok', 'edit_result', 'ablation_effect', 'second_person', 'quiz'):
            if c not in self.labels:
                self.labels[c] = None
        self._apply_manual()
        self._confidence()
        self.labels.to_csv(self.path('label_table.csv'), index=False)
        return self.labels

    def _top_units(self, j, k=3):
        ld = self.latent_data(j)
        cnt = np.bincount(self.lab.unit_idx, weights=ld.on.sum(1), minlength=self.lab.n_units)
        uu = np.unique(self.lab.unit)
        top = np.argsort(-cnt)[:k]
        return ['{}:{:.0%}'.format(uu[i], cnt[i] / max(cnt.sum(), 1)) for i in top if cnt[i] > 0]

    def _fallback_type(self, j, r):
        S = self.summary
        bar = r.get('bar', np.nan)
        if np.isfinite(bar) and np.max(r['mi_all']) > 2 * bar and r['best_mi'] <= bar:
            ld = self.latent_data(j)
            cnt = np.bincount(self.lab.unit_idx, weights=ld.on.sum(1), minlength=self.lab.n_units)
            if S.class_enrich_max.values[j] >= 2.0:
                return 'class'
            if cnt.max() / max(cnt.sum(), 1) > 0.3:
                return 'unit'
        if bool(S.pos_flag.values[j]):
            return 'channel' if self.site.kind == 'channel' else 'position'
        if S.class_enrich_max.values[j] >= 3.0:
            return 'class'
        return 'unclear'

    def set_manual(self, decisions):
        """decisions: {latent: dict(plots_agree=True/False/'mostly', label=..., type=..., event_or_state=...,
        notes=..., second_person=..., quiz=...)}. Applied to the label table, confidence recomputed."""
        for j, d in decisions.items():
            self.manual.setdefault(int(j), {}).update(d)
        if hasattr(self, 'labels'):
            self._apply_manual()
            self._confidence()
            self.labels.to_csv(self.path('label_table.csv'), index=False)
        with open(self.path('manual_decisions.json'), 'w') as f:
            json.dump(_jsonable(self.manual), f, indent=1)
        return self.labels if hasattr(self, 'labels') else None

    def _apply_manual(self):
        for j, d in self.manual.items():
            sel = self.labels.latent == j
            if not sel.any():
                continue
            for k, v in d.items():
                if k not in self.labels:
                    self.labels[k] = None
                self.labels.loc[sel, k] = [v] * int(sel.sum()) if isinstance(v, (list, tuple)) else v

    def _confidence(self):
        s = self.settings
        conf = []
        for _, r in self.labels.iterrows():
            d = r.to_dict()
            for k in ('plots_agree', 'check_ok', 'mv_ok', 'strength_ok'):
                v = d.get(k)
                if v is not None and not isinstance(v, (bool, str)) and not (isinstance(v, float) and np.isnan(v)):
                    d[k] = bool(v)
                elif isinstance(v, float) and np.isnan(v):
                    d[k] = None
            if d['path'] == 'sample':
                conf.append(sc.confidence_sample(d, s))
            else:
                conf.append(sc.confidence_token(d, s))
        self.labels['confidence'] = pd_series_of(conf, self.labels.index)
        if 'added' in self.labels and len(self.labels):
            add = self.labels.added.fillna(False).astype(bool) & (self.labels.check_ok.isin([None]) |
                                                                    self.labels.check_ok.isna())
            self.labels.loc[add & self.labels.confidence.astype(str).str.startswith('clear'), 'confidence'] = \
                'clear (added property: needs the checking split)'

    # ------------------------------------------------------------------------------------------------ Step 11
    def step11_checks(self, latents=None, checking=True, multivariate=True, n_runs=None):
        """Rule out the traps (labeling split) and repeat on the checking split. Fills label-table columns."""
        import pandas as pd
        t = time.time()
        s = self.settings
        n_runs = n_runs or s.n_null_runs
        lab = self.labels
        todo = lab[(lab.path == 'token') & lab.best.notna()]
        if latents is not None:
            todo = todo[todo.latent.isin(latents)]
        rows, mv_rows = [], []
        prep = self.prep_lab
        meta = prep.meta
        if checking and self.chk is not None and self.prep_chk is None and self.ps_chk is not None:
            self.prep_chk = sc.Prepared(self.ps_chk, self.chk, s, with_orders=True)
        for _, r in todo.iterrows():
            j, best = int(r.latent), r.best
            res = self.results[j]
            mode = res['mode']
            em = sc.eff_match(meta.loc[best], mode)
            ld = self.latent_data(j)
            eng = self._engine(prep, mode)
            pre_t = eng.pre_tensors(ld)
            bar = res['bar']
            out = dict(latent=j, best=best, mi=res['real'][res['names'].index(best)], bar=bar)
            # chance: best vs bar; runner-up via step-down
            out['chance_ok'] = bool(out['mi'] > bar)
            ru = res.get('runner_up')
            out['runner_up_passes'] = bool(ru in res.get('passed_names', []))
            # class: main class only
            mc = self.summary.main_class.values[j]
            rows_mc = self.lab.y == mc
            mi_c = eng.mi_real(ld, pre_t, rows_mask=rows_mc)[eng.col[best]]
            out.update(class_mi=mi_c, class_ok=bool(mi_c > bar))
            # unit: leave one top unit out
            tables = sc.per_sample_tables(prep, ld, best, em)
            cnt = np.bincount(self.lab.unit_idx, weights=ld.on.sum(1), minlength=self.lab.n_units)
            drops = []
            for u in np.argsort(-cnt)[:3]:
                keep = self.lab.unit_idx != u
                drops.append(sc.mi_np(tables[keep].sum(0)))
            out.update(unit_min_mi=float(min(drops)), unit_ok=bool(min(drops) >= (1 - s.unit_drop_tol) * out['mi']))
            # position: cross-sample matching + swap null
            eng_c = self._engine(prep, 'cross')
            if best in eng_c.col:
                real_c, null_c = eng_c.mi_null_single(ld, best, min(n_runs, 100), self.rng)
                a_c = sc.matched_auroc(prep, ld, best, 'cross')[0]
                bb_c = sc.best_bin_auroc(prep, ld, best, 'cross')[0]
                bar_c = float(np.quantile(null_c, s.bar_quantile))
                strong = (np.isfinite(a_c) and abs(a_c - 0.5) >= s.auroc_partial - 0.5) or (
                    np.isfinite(bb_c) and bb_c >= s.auroc_partial)
                out.update(pos_mi=real_c, pos_bar=bar_c, pos_auroc=a_c, pos_ok=bool(real_c > bar_c and strong))
            # edges: positions valid for every window
            if self.site.kind == 'time':
                lo = max(self.settings.windows[self.site.dataset].values())
                pm = np.zeros(self.site.n_pos, bool)
                pm[lo:self.site.T - lo] = True
                real_e, null_e = eng.mi_null_single(ld, best, min(n_runs, 100), self.rng, pre_t, pos_mask=pm)
                out.update(edge_mi=real_e, edge_bar=float(np.quantile(null_e, s.bar_quantile)),
                           edge_ok=bool(real_e > np.quantile(null_e, s.bar_quantile)))
            # window size (same property and channel, every window)
            mb = meta.loc[best]
            fam = [n for n in eng.names if meta.loc[n, 'prop'] == mb['prop'] and meta.loc[n, 'channel'] ==
                   mb['channel']]
            wmi = {meta.loc[n, 'window']: float(res['real'][res['names'].index(n)]) for n in fam}
            out['window_mi'] = wmi
            out['best_window'] = max(wmi, key=wmi.get) if wmi else mb['window']
            out['off_regime_ok'] = r.get('strength_ok')
            # multivariate
            if multivariate:
                extra = [ru] if ru else []
                tab, full = sc.multivariate_check(prep, ld, best, mode, self.lab, s, self.rng, extra=extra)
                if len(tab):
                    tab.insert(0, 'latent', j)
                    mv_rows.append(tab)
                    own = tab[tab.removed == best].auroc_drop.values
                    grp = tab[tab.removed.str.startswith('group')].auroc_drop.values
                    out['mv_auroc'] = full
                    out['mv_drop'] = float(own[0]) if len(own) else np.nan
                    out['mv_ok'] = bool(len(own) and own[0] >= s.mv_min_drop)
                    if not out['mv_ok'] and len(grp) and grp.max() >= s.mv_min_drop:
                        out['mv_group'] = tab[tab.removed.str.startswith('group')].removed.values[int(grp.argmax())]
                    if ru:
                        rr = tab[tab.removed == ru].auroc_drop.values
                        out['tie_resolved'] = bool(out['mv_ok'] and (not len(rr) or rr[0] < s.mv_min_drop))
            # checking split
            if checking and self.prep_chk is not None:
                out.update(self._check_split(j, best, mode, n_runs))
            rows.append(out)
        self.step11 = pd.DataFrame(rows) if rows else pd.DataFrame(columns=['latent', 'best'])
        self.step11_mv = pd.concat(mv_rows) if mv_rows else pd.DataFrame()
        self.step11.to_csv(self.path('step11_checks.csv'), index=False)
        if len(self.step11_mv):
            self.step11_mv.to_csv(self.path('step11_multivariate.csv'), index=False)
        if getattr(self, 'sample_results', None) and checking and self.ps_chk is not None:
            self.step11_sample = self._check_sample_level()
        self._fill_step11()
        self._time('step11', t)
        return self.step11

    def _check_split(self, j, best, mode, n_runs):
        s = self.settings
        prep = self.prep_chk
        if best not in prep.meta.index:
            return dict(check_note='property not in the checking split')
        ld = self.latent_data(j, 'check')
        units_on = len(np.unique(self.chk.unit[ld.on.any(1)]))
        out = dict(check_units=units_on, check_min_units=s.min_units_check[self.site.dataset])
        if units_on < s.min_units_check[self.site.dataset]:
            out.update(check_ok=False, check_note='too rare in the checking split')
            return out
        eng = self._engine(prep, mode)
        if best not in eng.col:
            return dict(out, check_note='not scorable')
        real, null = eng.mi_null_single(ld, best, n_runs, self.rng)
        bar = float(np.quantile(null, s.bar_quantile))
        em = sc.eff_match(prep.meta.loc[best], mode)
        a = sc.matched_auroc(prep, ld, best, em)[0]
        bb, bj, _, _ = sc.best_bin_auroc(prep, ld, best, em)
        dl = self.results[j]['details'][best]
        if np.isfinite(dl['auroc']) and abs(dl['auroc'] - 0.5) >= 0.15:
            same = np.isfinite(a) and np.sign(a - 0.5) == np.sign(dl['auroc'] - 0.5)
        else:
            same = bj == dl['best_bin'] or (bj >= 0 and abs(bj - dl['best_bin']) <= 1)
        out.update(check_mi=real, check_bar=bar, check_auroc=a, check_best_bin=bj, check_best_bin_auroc=bb,
                   check_same_direction=bool(same), check_ok=bool(real > bar and same))
        return out

    def _check_sample_level(self):
        import pandas as pd
        s = self.settings
        sl = sc.SampleLevel(self.site, self.chk, self.ps_chk, s)
        rows = []
        for j, r in self.sample_results.items():
            if not r['above_bar']:
                continue
            ld = self.latent_data(j, 'check')
            k = sl.names.index(r['best'])
            sco = sl.scores(ld)
            Ms, Mi = sl.null(ld, min(s.n_null_runs, 200), self.rng)
            bar_s = float(np.quantile(Ms[:, k], s.bar_quantile))
            rho = float(sco['spearman_pre'][k])
            ok = bool(abs(rho) > bar_s and np.sign(rho) == np.sign(r['spearman']))
            rows.append(dict(latent=j, best=r['best'], check_spearman=rho, check_bar=bar_s, check_ok=ok))
            self.labels.loc[self.labels.latent == j, 'check_ok'] = ok
        return pd.DataFrame(rows)

    def _fill_step11(self):
        # no early return when there are no token-level checks: the sample-level check_ok values were filled by
        # _check_sample_level and confidence must still be recomputed (and the table re-saved) for them
        for _, r in self.step11.iterrows():
            sel = self.labels.latent == r.latent
            for k in ('check_ok', 'mv_ok', 'class_ok', 'unit_ok', 'pos_ok', 'edge_ok', 'best_window',
                      'check_units', 'check_note', 'mv_group', 'tie_resolved'):
                if k in r and not (isinstance(r[k], float) and np.isnan(r[k])):
                    if k not in self.labels:
                        self.labels[k] = None
                    self.labels.loc[sel, k] = r[k]
            if r.get('tie_resolved') is True:
                self.labels.loc[sel, 'tied_unresolved'] = False
        self._apply_manual()
        self._confidence()
        self.labels.to_csv(self.path('label_table.csv'), index=False)

    # ------------------------------------------------------------------------------------------------ Step 10 extras
    def add_property(self, prop, channel, window, fn, kind='cont', match=None, half=None, lo=None, hi=None,
                     latents=None):
        """Add a property after seeing the plots (exploration; marked 'added'). fn(split_data, prop_set) -> [n, P].
        Re-scores `latents` (default: the labeled-or-unclear first-round token latents) against the new list."""
        name = sp.prop_name(prop, channel, window)
        P = self.site.n_pos
        for ps, split in ((self.ps_lab, self.lab), (self.ps_chk, self.chk)):
            if ps is None:
                continue
            arr = np.asarray(fn(split, ps), dtype=np.float32)
            ok = np.isfinite(arr)
            lo_ = int(lo if lo is not None else np.flatnonzero(ok.any(0))[0])
            hi_ = int(hi if hi is not None else np.flatnonzero(ok.any(0))[-1])
            m = match or ('within' if (self.site.dataset == 'UCIHAR' and self.site.kind == 'time' and
                                       window in ('point', 'short', 'medium')) else 'cross')
            ps.add(name, arr, prop=prop, channel=channel, window=window, kind=kind, role='rank', match=m,
                   half=int(half if half is not None else 1), lo=lo_, hi=hi_, added=True)
        self.prep_lab.add_property(name)
        if self.prep_chk is not None:
            self.prep_chk.add_property(name)
        self._engines = {}
        self.added.append(name)
        log('added property {}; re-scoring'.format(name))
        return self.rescore(latents)

    def rescore(self, latents=None):
        lat = latents if latents is not None else list(self.results)
        return self.step7_score(latents=sorted(set(lat) | set(self.sample_results)), verbose=False)

    # ------------------------------------------------------------------------------------------------ later rounds
    def later_rounds(self, max_latents=None, batch=128):
        """Steps 6-7 on every remaining usable token-level latent (real MI vs the frozen pool bars, step-down,
        details for those that clear the bar). Returns a table; make pages only for those above the bar."""
        import pandas as pd
        t = time.time()
        s = self.settings
        S = self.summary
        rest = [int(j) for j in S.latent[(S.category == 'token-level') & ~S.first_round]]
        if max_latents:
            rest = rest[:max_latents]
        rows = []
        for b in range(0, len(rest), batch):
            ids = rest[b:b + batch]
            pre = sp.pre_activations(self.site, self.lab, self.sw, ids)
            for i, j in enumerate(ids):
                ld = sc.LatentData(pre[:, :, i].astype(np.float32), thr=float(S.on_thr.values[j]))
                mode, _ = sc.latent_mode(self.site, S.iloc[j], ld, s, self._med_half())
                key = self.pool_for(mode, S.firing_rate.values[j], S.ac1.values[j])
                if key is None:
                    continue
                eng = self._engine(self.prep_lab, mode)
                real = eng.mi_real(ld)
                M = self.null_M[key]
                order, thr, passed = sc.step_down(real, np.nan_to_num(M), eng.names, s.bar_quantile)
                best = eng.names[order[0]] if passed[0] else None
                row = dict(latent=j, mode=mode, pool='{}|{}|{}'.format(*key), bar=self.bars[key],
                           top=eng.names[order[0]], top_mi=float(real[order[0]]), above_bar=best is not None,
                           n_passed=int(passed.sum()))
                if best:
                    em = sc.eff_match(self.prep_lab.meta.loc[best], mode)
                    a = sc.matched_auroc(self.prep_lab, ld, best, em)[0]
                    bb, bj, _, _ = sc.best_bin_auroc(self.prep_lab, ld, best, em)
                    m = self.prep_lab.meta.loc[best]
                    row.update(best=best, feature=sp.feature_of(m['prop']), auroc=a, best_bin_auroc=bb,
                               label_draft=sc.label_text(
                        self.site, s, m, sc.direction_text(m, a, bj, sc.bin_edges(self.prep_lab, best, em))))
                rows.append(row)
            log('  later rounds: {}/{} latents ({:.0f} s)'.format(min(b + batch, len(rest)), len(rest),
                                                                  time.time() - t))
        self.later = pd.DataFrame(rows)
        self.later.to_csv(self.path('later_rounds.csv'), index=False)
        self._time('later_rounds', t)
        return self.later

    # ------------------------------------------------------------------------------------------------ pilot
    def pilot_report(self, n_own=5, n_runs=None):
        """Pilot questions: how many latents are sample-level; does the long window survive double centring; are
        the pooled bars too strict or too loose (vs latents run on their own, neurons, random directions); time."""
        import pandas as pd
        s = self.settings
        n_runs = n_runs or s.n_null_runs
        out = {}
        S = self.summary
        usable = S[S.category.isin(['token-level', 'sample-level'])]
        out['share_sample_level_of_usable'] = float((usable.category == 'sample-level').mean()) if len(usable) else 0
        out['categories'] = S.category.value_counts().to_dict()
        sc_ = self.scores
        if len(sc_):
            win = sc_.merge(self.prep_lab.meta[['window']], left_on='property', right_index=True)
            out['median_mi_by_window'] = win.groupby('window').mi.median().to_dict()
            out['best_property_window_counts'] = pd.Series(
                [self.prep_lab.meta.loc[r['best'], 'window'] for r in self.results.values() if r.get('best')]
            ).value_counts().to_dict()
        own = []
        for j in list(self.results)[:n_own]:
            r = self.results[j]
            ld = self.latent_data(j)
            eng = self._engine(self.prep_lab, r['mode'])
            M = eng.mi_null(ld, n_runs, self.rng)
            own.append(dict(latent=j, pooled_bar=r['bar'], own_bar=float(np.quantile(M.max(1), s.bar_quantile)),
                            best_mi=r['best_mi']))
        out['pooled_vs_own_bars'] = pd.DataFrame(own)
        b = self.baselines
        out['baselines_above_bar_share'] = float((b.best_mi > np.nanmedian(list(self.bars.values()))).mean()) \
            if len(self.bars) else np.nan
        out['latents_above_bar_share'] = float(np.mean([r.get('best') is not None for r in self.results.values()])) \
            if self.results else np.nan
        out['timings_s'] = dict(self.timings)
        return out

    # ------------------------------------------------------------------------------------------------ save
    def save(self):
        if hasattr(self, 'labels'):
            self.labels.to_csv(self.path('label_table.csv'), index=False)
        self.tokens_lab.to_csv(self.path('token_table_label.csv.gz'), index=False, compression='gzip')
        if self.chk is not None:
            self.tokens_chk.to_csv(self.path('token_table_check.csv.gz'), index=False, compression='gzip')
        np.savez_compressed(self.path('first_round_pre_label.npz'), latents=np.asarray(self.first_round),
                            pre=self.pre_lab)
        with open(self.path('timings.json'), 'w') as f:
            json.dump(dict(self.timings, total=round(time.time() - self.t0, 1)), f, indent=1)
        size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(self.out) for f in fs)
        log('saved to {} ({:.1f} MB)'.format(self.out, size / 1e6))
        return self.out

    def checklist(self):
        """The plan's final checklist for this site (what exists)."""
        have = lambda a: hasattr(self, a) and getattr(self, a) is not None    # noqa: E731
        items = [
            ('pilot / frozen settings', self.settings.frozen),
            ('scope recorded, capture checks read, CLS dropped, GTN settings, variance explained checked',
             have('scope')),
            ('windows, valid positions, past-only windows (GTN), channel set', have('valid_pos')),
            ('split, minimums, nulls, bars, step-down, checking bars, pools, baselines, settings', have('bars')),
            ('token table with recording chains, ReLU values, pre-activations', have('tokens_lab')),
            ('latent summary with ICC and categories', have('summary')),
            ('token- and sample-level property tables', have('ps_lab')),
            ('scores, null bars, strength check, sample-level path, layer-0 decomposition', have('results')),
            ('overview plots and one page per analyzed latent', os.path.isdir(os.path.join(self.out, 'pages'))),
            ('label table; Step 11 checks incl. multivariate; summary scatter', have('step11')),
            ('edit and transplant tests (clear / partial labels)', os.path.isfile(os.path.join(self.out,
                                                                                               'step12_edits.csv'))),
        ]
        import pandas as pd
        return pd.DataFrame(items, columns=['item', 'done'])
