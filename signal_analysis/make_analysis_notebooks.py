"""
Generates the Kaggle notebooks of the signal-property analysis of the ReLU SAEs:

    notebooks/pilot_vanilla_UCIHAR_layer2.ipynb          Part B: pilot on ~20 latents, labeling split only; writes
                                                         frozen_settings.json (attach it to every site notebook)
    notebooks/analyze_<model>_<dataset>_layer<L>[_<tower>].ipynb   Parts C + D for one trained ReLU SAE (29 sites)

The site list is the list of trained ReLU SAEs (relu_sae/notebooks + the vanilla UCI HAR layer 2 template). Only the
Run cell differs between site notebooks.

    python make_analysis_notebooks.py
"""
import os

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'notebooks')

N_BLOCKS = {('vanilla', 'UCIHAR'): 3, ('vanilla', 'PEMS-SF'): 3, ('gtn', 'UCIHAR'): 8, ('gtn', 'PEMS-SF'): 8,
            ('tst-sup', 'UCIHAR'): 4, ('tst-sup', 'PEMS-SF'): 3, ('tst-ft', 'UCIHAR'): 4, ('tst-ft', 'PEMS-SF'): 1}
SLUG = {'UCIHAR': 'uci-har', 'PEMS-SF': 'pems-sf'}
MODEL_NAME = {'vanilla': 'Vanilla Transformer', 'gtn': 'GTN', 'tst-sup': 'TST (supervised)',
              'tst-ft': 'TST (pretrained + fine-tuned)'}
CODE_INPUT = {'vanilla': 'the Vanilla run output (it contains `vtsc/`)',
              'gtn': 'the GTN run output (`best_train_loss_model.pt`, `best_model.pt`, `metrics.json`, '
                     '`test_predictions.csv`) and `gtn-custom`',
              'tst-sup': 'the TST run output (`supervised/a2_full_train/<tag>/`) and `tst-custom-code`',
              'tst-ft': 'the TST run output (`pretrained/b3_finetune_full_train/<tag>/`) and `tst-custom-code`'}


def captured(model, dataset):
    L = N_BLOCKS[(model, dataset)]
    if L == 1:
        return [0, 1]
    out = []
    for i in (0, (L - 1) // 2, L - 1):
        if i + 1 not in out:
            out.append(i + 1)
    return out


def sites():
    for dataset in ('UCIHAR', 'PEMS-SF'):
        for model in ('vanilla', 'gtn', 'tst-sup', 'tst-ft'):
            for tower in (('step', 'channel') if model == 'gtn' else (None,)):
                for layer in captured(model, dataset):
                    yield dict(model=model, dataset=dataset, layer=layer, tower=tower)


def site_name(s):
    return '{}_{}_layer{}'.format(s['model'], s['dataset'], s['layer']) + ('_' + s['tower'] if s['tower'] else '')


def kind_note(s):
    if s['tower'] == 'channel':
        return ('**Channel tower:** one token = one whole input channel ({} per sample). Properties are that '
                'channel\'s whole-series properties; matching is cross-sample on the same channel; there are no '
                'windows and no "event vs state".'.format(9 if s['dataset'] == 'UCIHAR' else 963))
    if s['model'] == 'tst-ft' and s['dataset'] == 'PEMS-SF' and s['layer'] == 0:
        return ('**Block input (layer 0):** each token is an affine function of its own time step (963 sensors) '
                'plus a learnable positional encoding. Step 7 adds the exact decomposition into sensor weights and '
                'a time-of-day profile (from the checkpoint if attached, else fitted exactly by least squares).')
    if s['model'] == 'gtn':
        return ('**GTN step tower:** one token per time step. If the file says `mask=True` (causal in training), '
                'past-only windows t-8..t and t-32..t are added.')
    if s['model'] == 'vanilla':
        return '**Vanilla:** position 0 is `[CLS]` and is dropped (the SAE was trained without it).'
    return '**TST:** one token per time step.'


def runtime_note(s):
    if s['dataset'] == 'PEMS-SF' and s['tower'] != 'channel':
        return 'about 10-30 minutes on a T4'
    if s['tower'] == 'channel' and s['dataset'] == 'PEMS-SF':
        return 'about 1-2 hours on a T4 (8,192 latents x 257k channel tokens)'
    return 'about 1.5-3 hours on a T4 (Steps 7, 11 and 12 dominate); later rounds add up to a few hours'


# ----------------------------------------------------------------------------------------------------------------------
IMPORT_CELL = r'''# Make the analysis code importable: sae.py (training code, for load_sae) + sae_props / sae_scoring / sae_analysis /
# sae_pages / sae_edits. They are found anywhere under INPUT_ROOT (a Dataset or Utility Scripts) and copied here.
import glob, os, shutil, sys, time
NEEDED = ['sae.py', 'sae_props.py', 'sae_scoring.py', 'sae_analysis.py', 'sae_pages.py', 'sae_edits.py']
CODE_DIR = '/kaggle/working/sae_code' if os.path.isdir('/kaggle/working') else os.path.abspath('sae_code')
os.makedirs(CODE_DIR, exist_ok=True)
for name in NEEDED:
    hits = sorted(glob.glob(os.path.join(INPUT_ROOT, '**', name), recursive=True)
                  + glob.glob('/kaggle/usr/lib/**/' + name, recursive=True))
    if not hits:
        raise FileNotFoundError(name + ' not found: attach the code dataset (see KAGGLE_ANALYSIS_STEPS.md)')
    shutil.copy(hits[0], os.path.join(CODE_DIR, name))
sys.path.insert(0, CODE_DIR)
import importlib
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
import sae, sae_props as sp, sae_scoring as sc, sae_analysis as sa, sae_pages as pg, sae_edits as se
for m in (sp, sc, sa, pg, se):
    importlib.reload(m)
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 90)
pd.set_option('display.max_rows', None)      # show every row (all latents), not just the first and last five
from IPython.display import display
print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)')
'''

SETTINGS_SITE = r'''# Step 3 settings: the FROZEN settings written by the pilot notebook (attach its output). Without them the defaults
# are used and the run is marked "unfrozen" in settings.json and in the checklist.
settings, settings_path = sp.Settings.find(INPUT_ROOT)
if settings is None:
    settings = sp.Settings()
    print('WARNING: frozen_settings.json not found - using the default settings (not frozen). Run the pilot first.')
else:
    print('frozen settings from', settings_path, '| frozen =', settings.frozen)
    for c in settings.pilot_changes:
        print('  pilot change:', c)
for k, v in SETTINGS_OVERRIDE.items():          # only for quick test runs; leave empty for the real analysis
    setattr(settings, k, v)
'''

SETTINGS_PILOT = r'''# Pilot: start from the default settings (written down before any result is seen). They are adjusted ONCE at the end of
# this notebook and frozen.
settings = sp.Settings()
for k, v in SETTINGS_OVERRIDE.items():
    setattr(settings, k, v)
print(pd.Series({k: v for k, v in settings.__dict__.items() if k not in ('windows', 'channels', 'fs')}).to_string())
'''

STEP1 = r'''an = sa.Analysis(MODEL, DATASET, LAYER, TOWER, input_root=INPUT_ROOT, out_dir=OUTPUT_DIR, settings=settings,
                 pilot=PILOT)
r1 = an.step1_scope(sae_choice=SAE_CHOICE)
print('Capture checks (from the file and *_capture_report.json):')
display(r1['checks'])
assert r1['checks_ok'], 'a capture check did not pass: do not analyse this file'
print('\nReLU SAE candidates trained on acts/{} (validation samples rebuilt exactly as in training):'.format(an.site.acts_key))
display(r1['sae_table'][['kind', 'path', 'd_sae', 'val_var_explained', 'logged_val_var_explained', 've_matches_log',
                         'val_l0', 'dead_frac', 'near_duplicates']])
print('chosen:', r1['chosen']['path'], '|', r1['why'])
if r1['chosen']['ve_matches_log'] is False:
    print('WARNING: recomputed variance explained differs from the training log - wrong SAE or file?')
print('\nscope:', {k: an.scope[k] for k in ('site', 'kind', 'acts_key', 'acts_shape', 'cls_dropped', 'norm_formula',
                                           'gtn_settings', 'past_windows')})
'''

STEP2 = r'''d2 = an.step2_describe()
display(d2['windows'])
display(d2['channels'])
for n in d2['notes']:
    print('-', n)
'''

STEP3 = r'''rules = an.step3_rules()          # also saved as settings.json next to the results
display(rules)
'''

STEP4 = r'''info = an.step4_encode(splits=('label',) if PILOT else ('label', 'check'))
print(info)
display(an.tokens_lab.head())
'''

STEP5 = r'''counts = an.step5_latents(n_first=N_FIRST_ROUND, must=MUST_INCLUDE)
print('categories (all latents):', counts)
display(an.summary.sort_values('firing_rate', ascending=False).head(10))
print('first round: {} latents ->'.format(len(an.first_round)), pd.Series(an.first_why).value_counts().to_dict())
'''

STEP6 = r'''info6 = an.step6_properties(check=not PILOT)
print(info6)
display(an.ps_lab.meta[['prop', 'channel', 'window', 'kind', 'role', 'match', 'lo', 'hi', 'family']].head(30))
'''

STEP7 = r'''t0 = time.time()
res7 = an.step7_score()
print('Step 7: {:.0f} s'.format(time.time() - t0))
print('pooled best-property bars:', {('|'.join(map(str, k))): round(v, 5) for k, v in an.bars.items()})
if getattr(an, 'sample_bars', None):
    print('sample-level bars:', an.sample_bars)
display(res7.sort_values('top_mi', ascending=False))
if an.site.kind == 'layer0':
    display(an.layer0['table'])
print('baselines (comparison only):')
display(an.baselines.groupby('kind').best_mi.describe())
'''

STEP8 = r'''figs = pg.overview_plots(an, show=True)     # saved under overview/
'''

STEP9 = r'''# One page per analyzed latent, saved under pages/ (PAGES = 'all' | 'above_bar' | 'none').
if PAGES != 'none':
    made = pg.make_pages(an, only_above_bar=(PAGES == 'above_bar'), show=False)
    print('{} pages written to {}'.format(len(made), an.path('pages')))
# Show a few pages here (the latents with the highest MI):
for j in res7.sort_values('top_mi', ascending=False).latent.head(SHOW_PAGES):
    pg.latent_page(an, int(j), save=False)
'''

EXPLORE = r'''# Manual look: any latent, against its best property or ANY other property (names: an.ps_lab.meta.index).
LATENT = int(res7.sort_values('top_mi', ascending=False).latent.iloc[0]) if len(res7) else int(an.first_round[0])
PROP = None            # e.g. 'slope[acc_norm,medium]' or 'band_3-8Hz[body_acc_x,long]'; None = the latent's best
pg.latent_page(an, LATENT, prop=PROP, save=PROP is not None)
if LATENT in an.results:
    r = an.results[LATENT]
    print(pd.DataFrame(dict(property=r['names'], mi=r['real'], auroc=r['auroc'], mi_all=r['mi_all'])
                       ).sort_values('mi', ascending=False).head(15).to_string(index=False))
'''

STEP10 = r'''labels = an.step10_labels()
cols = ['latent', 'path', 'label', 'feature', 'type', 'confidence', 'best', 'mi', 'bar', 'auroc', 'best_bin_auroc', 'runner_up',
        'tied', 'event_or_state', 'main_class', 'top_units']
display(labels[[c for c in cols if c in labels]])
'''

MANUAL = r'''# Step 10 decisions from the pages (a label needs a score above the bar AND a pattern you can see).
# plots_agree: True | 'mostly' | False.  type: token signal / sample-level signal / class / unit / position /
# channel / mixed / unclear.  Anything you give overrides the draft; confidence is recomputed.
MANUAL = {
    # 17: dict(plots_agree=True, event_or_state='event', notes='clear rising edge in acc_norm'),
    # 23: dict(plots_agree='mostly', type='mixed', notes='middle examples look different'),
}
if MANUAL:
    an.set_manual(MANUAL)
display(an.labels[[c for c in cols + ['plots_agree'] if c in an.labels]])
'''

ADDED = r'''# Optional (Step 10 "added"): a pattern that no property measures -> add a property and re-score. Exploratory:
# a label on an added property must pass on the checking split.
# def my_prop(split, ps):                         # returns [n_samples, n_pos] (NaN where invalid)
#     y = ps.channels['acc_norm']
#     out = np.full(y.shape, np.nan); out[:, 16:-16] = ...
#     return out
# an.add_property('my_prop', 'acc_norm', 'medium', my_prop, half=17)
# labels = an.step10_labels()
'''

STEP11 = r'''st11 = an.step11_checks(checking=RUN_CHECKING)
display(st11.drop(columns=[c for c in ('window_mi',) if c in st11]))
if len(st11) and 'check_auroc' in st11:
    pg.summary_scatter(an)
display(an.labels[[c for c in ['latent', 'label', 'confidence', 'check_ok', 'mv_ok', 'class_ok', 'unit_ok', 'pos_ok',
                                'edge_ok', 'best_window', 'mv_group'] if c in an.labels]])
'''

STEP11_PILOT = r'''# Pilot: the labeling-split checks of Step 11 only (the checking split is never touched before freezing).
st11 = an.step11_checks(checking=False)
display(st11.drop(columns=[c for c in ('window_mi',) if c in st11]))
'''

SECOND = r'''# Second person: pages without any score + a CSV template (pages_blind/). They fill it in; then compare.
lab_ok = an.labels[an.labels.best.notna()].latent.tolist()
if lab_ok:
    print('blind pages + template:', pg.blind_export(an, lab_ok, n=20))
# their_csv = '/kaggle/input/<their-dataset>/second_person_labels.csv'
# display(pg.compare_second_person(an, their_csv))
'''

QUIZ = r'''# "Too vague" check: from the label alone, guess which of 20 checking-split tokens fire (1) or not (0).
QUIZ_LATENT = lab_ok[0] if lab_ok else None
if QUIZ_LATENT is not None and an.chk is not None:
    quiz = pg.make_quiz(an, QUIZ_LATENT)
# then:  print(pg.score_quiz(an, quiz, guesses=[1, 0, 0, 1, ...]))
'''

STEP12 = r'''# Step 12 (and the optional Step 5 ablation) re-run the trained classifier: they need the model checkpoint and its code
# as inputs (see the first cell). Without them this cell says so and the rest of the notebook is unaffected.
runner = None
if RUN_EDITS or RUN_ABLATION:
    try:
        runner = se.ModelRunner.from_kaggle(an.site)
        runner.verify(an)
    except Exception as err:
        print('Step 12 / ablation skipped - model not available:', repr(err)[:300])
if runner is not None and RUN_EDITS:
    edit_tab, edit_summary = se.edit_tests(an, runner)     # latents labeled clear or partial
    display(edit_summary)
if runner is not None and RUN_ABLATION:
    abl = se.ablation_effect(an, runner, [int(j) for j in an.labels[an.labels.best.notna()].latent])
    display(abl.sort_values('mean_abs_dlogit', ascending=False))
'''

LATER = r'''# Later rounds: Steps 6-7 on every other usable token-level latent, against the frozen pool bars.
if RUN_LATER_ROUNDS:
    later = an.later_rounds(max_latents=LATER_MAX)
    display(later[later.above_bar].sort_values('top_mi', ascending=False))
    above = later[later.above_bar].latent.tolist()
    print('{} of {} later-round latents clear the bar'.format(len(above), len(later)))
    # pages only for those (Step 9 for later rounds): needs their full scoring first
    # an.step7_score(latents=sorted(set(an.first_round) | set(above[:100]))); pg.make_pages(an, above[:100], show=False)
'''

FINAL = r'''an.save()
final_cols = ['latent', 'site', 'label', 'feature', 'type', 'confidence', 'best', 'window', 'channel', 'added', 'mi', 'mi_lo',
              'mi_hi', 'bar', 'auroc', 'auroc_lo', 'auroc_hi', 'best_bin_auroc', 'mi_all', 'runner_up',
              'event_or_state', 'icc', 'main_class', 'top_units', 'check_ok', 'mv_ok', 'edit_result',
              'ablation_effect', 'second_person', 'quiz', 'notes']
display(an.labels[[c for c in final_cols if c in an.labels]])
display(an.checklist())
for r, _, fs in os.walk(an.out):
    if r == an.out:
        print('\n'.join(sorted(fs)))
print('folders:', sorted(d for d in os.listdir(an.out) if os.path.isdir(os.path.join(an.out, d))))
'''

PILOT_REPORT = r'''rep = an.pilot_report(n_own=5)
for k, v in rep.items():
    if k != 'pooled_vs_own_bars':
        print('{:<34} {}'.format(k, v))
print('\npooled bars vs bars from 200 runs of the latent on its own (pooled should be neither far above nor below):')
display(rep['pooled_vs_own_bars'])
'''

FREEZE = r'''# Adjust ONCE, record why, freeze. Examples of adjustments the pilot can justify:
#   n_null_runs (bars unstable), first_round (run time), windows / channels (degenerate properties),
#   state_sample_share / min_eligible_off (too many or too few cross-matched latents).
ADJUST = {
    # 'n_null_runs': 300,
}
REASONS = [
    # 'n_null_runs 200 -> 300: pooled bars varied by >10% between halves of the runs',
]
settings.changed(**ADJUST)
settings.pilot_changes = list(REASONS) + ['centring = {} (within-sample ranks; mean centring leaves between-sample '
                                          'spread differences that survive every null)'.format(settings.centring)]
settings.frozen = True
path = '/kaggle/working/frozen_settings.json' if os.path.isdir('/kaggle/working') else os.path.join(OUTPUT_DIR,
                                                                                                    'frozen_settings.json')
settings.save(path)
print('frozen settings written to', path, '-> attach this notebook\'s output to every site notebook')
'''


def run_cell(s, pilot):
    return '''# ===================== RUN: the only cell that differs between site notebooks =====================
import os
MODEL = {model!r}            # vanilla | gtn | tst-sup | tst-ft
DATASET = {dataset!r}         # UCIHAR | PEMS-SF
LAYER = {layer!r}                  # captured block (1-based; 0 = input of block 1 for the 1-layer TST)
TOWER = {tower!r}              # GTN: 'step' | 'channel'; other models: None
PILOT = {pilot!r}               # Part B (pilot) or Parts C + D (full run)

SAE_CHOICE = 'auto'     # 'auto' | 'final' | 'best' | a path to a .pt (one SAE per site; recorded in scope.json)
N_FIRST_ROUND = {nfr}     # None = settings.first_round (200); the pilot uses 20
MUST_INCLUDE = []       # latent ids to add to the first round
RUN_CHECKING = {chk!r}     # Step 11 on the checking split (MI-test)
RUN_EDITS = {edits!r}        # Step 12: needs the model run + code inputs (skipped with a message if missing)
RUN_ABLATION = {edits!r}     # optional Step 5 ablation (same inputs)
RUN_LATER_ROUNDS = False  # Steps 6-7 on every other usable latent (long for 8,192-latent SAEs)
LATER_MAX = None        # cap for the later rounds
PAGES = 'all'           # Step 9 pages: 'all' | 'above_bar' | 'none'
SHOW_PAGES = 3          # pages displayed in the notebook (all are saved)
SETTINGS_OVERRIDE = {{}}  # quick tests only, e.g. {{'n_null_runs': 20}}; keep empty for the real analysis

INPUT_ROOT = os.environ.get('SAE_INPUT_ROOT', '/kaggle/input')
OUTPUT_DIR = os.environ.get('SAE_OUTPUT_DIR', '/kaggle/working/analysis')
'''.format(model=s['model'], dataset=s['dataset'], layer=s['layer'], tower=s['tower'], pilot=pilot,
           nfr='20  ' if pilot else 'None', chk=not pilot, edits=not pilot)


def header(s, pilot):
    name = site_name(s)
    title = ('# Pilot (Part B): signal properties of ReLU-SAE latents, {}'.format(name) if pilot else
             '# Signal properties of ReLU-SAE latents: {} {}, layer {}{}'.format(
                 MODEL_NAME[s['model']], s['dataset'], s['layer'], ', {} tower'.format(s['tower']) if s['tower']
                 else ''))
    if pilot:
        body = '''Runs Steps 4-10 and the labeling-split checks of Step 11 on about **20 latents** of this site
(high-enrichment, frequent and random ones), on the **labeling split only** (MI-train). It answers the pilot
questions (how many latents are sample-level, whether the long window survives the centring, whether the pooled bars
are too strict or too loose compared with latents run on their own and with neurons / random directions, run time),
then lets you **adjust the settings once, record why, and freeze them** in `frozen_settings.json`.

Attach the output of this notebook to every site notebook. The pilot never touches the checking split.'''
    else:
        body = '''Parts C and D of the plan for **one trained ReLU SAE**: Steps 1-12, from the capture checks to the
edit tests, with the frozen settings of the pilot. {}

Runtime: {}.'''.format(kind_note(s), runtime_note(s))
    inputs = '''**Kaggle inputs** (*Add Input*; every file is found anywhere under `/kaggle/input`):
1. the capture output `capture-{m}-{d}` with `{m}_{ds}.h5`, `{m}_{ds}_capture_report.json` and `mi_io.py`;
2. the output of the SAE training notebook `train_sae_{n}` (`sae_out/sae_final.pt`, `sae_best.pt`, `log.jsonl`);
3. the code dataset with `sae.py`, `sae_props.py`, `sae_scoring.py`, `sae_analysis.py`, `sae_pages.py`, `sae_edits.py`;
{pilot_in}5. for Step 12 and the ablation only: {code}.

**Settings:** GPU T4, Internet off. Outputs: `/kaggle/working/analysis/{n}{suf}/` (label table, scores, Step 11 and
12 tables, overview plots, one page per latent). Then *Save Version -> Save & Run All*.'''.format(
        m=s['model'], d=SLUG[s['dataset']], ds=s['dataset'], n=name, code=CODE_INPUT[s['model']],
        pilot_in='' if pilot else '4. the output of the pilot notebook (`frozen_settings.json`);\n',
        suf='_pilot' if pilot else '')
    return '\n\n'.join([title, body, inputs])


def build(s, pilot=False):
    nb = new_notebook()
    C = nb.cells
    C.append(new_markdown_cell(header(s, pilot)))
    C.append(new_markdown_cell('## Run'))
    C.append(new_code_cell(run_cell(s, pilot)))
    C.append(new_code_cell(IMPORT_CELL))
    C.append(new_markdown_cell('## Settings (Step 3 rules, fixed before any result)'))
    C.append(new_code_cell(SETTINGS_PILOT if pilot else SETTINGS_SITE))
    C.append(new_markdown_cell('## Step 1: scope, capture checks, one SAE, variance explained\n'
                               'Reads data, labels, units, splits and normalization from the HDF5 file (the dataset is '
                               'not reloaded), confirms checks 1-6 of the capture, finds the ReLU SAEs trained on this '
                               'array, recomputes their validation variance explained on the exact validation samples '
                               'of training and compares it with the training log, and picks one SAE.'))
    C.append(new_code_cell(STEP1))
    C.append(new_markdown_cell('## Step 2: windows and channels\nHow the raw signal around each token is described. '
                               'A token is skipped for a window that would run past the series.'))
    C.append(new_code_cell(STEP2))
    C.append(new_markdown_cell('## Step 3: the rules (split, minimum evidence, nulls, bars, thresholds, confidence)'))
    C.append(new_code_cell(STEP3))
    C.append(new_markdown_cell('## Step 4: encode every token; recording chains; token table\nReLU values (sparse) and '
                               'pre-activations; nothing is reconstructed. UCI HAR windows overlap by 50%: the chains '
                               'are rebuilt from the overlaps (used for examples and shuffle partners).'))
    C.append(new_code_cell(STEP4))
    C.append(new_markdown_cell('## Step 5: describe and sort the latents; first round\nFiring rate, strength, units, '
                               'class enrichment, position entropy, ICC. Categories in order: dead, too rare, dense, '
                               'sample-level, token-level; position-preferring is a flag.'))
    C.append(new_code_cell(STEP5))
    C.append(new_markdown_cell('## Step 6: measure the signal properties on x_raw'))
    C.append(new_code_cell(STEP6))
    C.append(new_markdown_cell('## Step 7: score every latent against every property\nMatched off-tokens, centring '
                               '(within-sample ranks; position mean removed for cross-sample matching), MI on 10 '
                               'equal-count bins, matched / best-bin AUROC, Spearman, strength per bin, all-token MI, '
                               'unit-bootstrap intervals, pooled null bars, step-down. Sample-level latents go '
                               'through the sample-level path.'))
    C.append(new_code_cell(STEP7))
    C.append(new_markdown_cell('## Step 8: overview plots'))
    C.append(new_code_cell(STEP8))
    C.append(new_markdown_cell('## Step 9: one page per latent\nTop / middle / matched-off examples (at most 3 per '
                               'unit, 1 per recording chain), overlay, spectrum, MI chart with the bar, strength per '
                               'bin, pre-activation vs property, and the six questions with automatic hints.'))
    C.append(new_code_cell(STEP9))
    C.append(new_markdown_cell('### Manual inspection: any latent, any property'))
    C.append(new_code_cell(EXPLORE))
    C.append(new_markdown_cell('## Step 10: labels'))
    C.append(new_code_cell(STEP10))
    C.append(new_code_cell(MANUAL))
    C.append(new_code_cell(ADDED))
    if pilot:
        C.append(new_markdown_cell('## Step 11 (labeling split only)'))
        C.append(new_code_cell(STEP11_PILOT))
        C.append(new_markdown_cell('## Pilot report'))
        C.append(new_code_cell(PILOT_REPORT))
        C.append(new_markdown_cell('## Adjust once, record, freeze'))
        C.append(new_code_cell(FREEZE))
    else:
        C.append(new_markdown_cell('## Step 11: rule out the traps; checking split\nChance, class, unit, position, '
                                   'edges, off regime, correlated property (conditional logistic regression, 5-fold '
                                   'by unit), window size, luck (checking split, single-property bar), second person, '
                                   'too vague.'))
        C.append(new_code_cell(STEP11))
        C.append(new_code_cell(SECOND))
        C.append(new_code_cell(QUIZ))
        C.append(new_markdown_cell('## Step 12: confirm by editing real inputs (and the optional ablation)'))
        C.append(new_code_cell(STEP12))
        C.append(new_markdown_cell('## Later rounds (optional)'))
        C.append(new_code_cell(LATER))
    C.append(new_markdown_cell('## Label table, checklist, outputs'))
    C.append(new_code_cell(FINAL))
    nb.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    nb.metadata['language_info'] = {'name': 'python'}
    nb.metadata['kaggle'] = {'accelerator': 'gpu', 'isGpuEnabled': True, 'isInternetEnabled': False}
    return nb


def main():
    os.makedirs(OUT, exist_ok=True)
    paths = []
    pilot_site = dict(model='vanilla', dataset='UCIHAR', layer=2, tower=None)
    p = os.path.join(OUT, 'pilot_{}.ipynb'.format(site_name(pilot_site)))
    nbformat.write(build(pilot_site, pilot=True), p)
    paths.append(p)
    for s in sites():
        p = os.path.join(OUT, 'analyze_{}.ipynb'.format(site_name(s)))
        nbformat.write(build(s), p)
        paths.append(p)
    print('{} notebooks:'.format(len(paths)))
    print('\n'.join(os.path.basename(p) for p in paths))


if __name__ == '__main__':
    main()
