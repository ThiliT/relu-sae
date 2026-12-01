"""
Generates the analysis notebooks for the CENTRED ReLU SAEs (v2), one per site:

    notebooks_centred/analyze_<model>_<dataset>_layer<L>[_<tower>]_centred.ipynb

They are the notebooks of make_analysis_notebooks.py (same Steps 1-12, same frozen pilot settings) with these changes:
  * Step 1 keeps only SAEs trained with SAE_CENTER (default 'both', the setting of the centred training notebooks),
    so the old and the new SAE of a site can be attached together; the table shows the centring and the variance
    explained of the full (uncentred) activations next to that of the SAE input
  * a bottom-up section after Step 9: activation-triggered averages of the first-round token-level latents
    (sae_discover.triggered_table / triggered_average), as naming hints for patterns the property list misses
  * a latent-families section after Step 12: near-duplicate groups, the family label, and whole-family ablation
  * sae_discover.py is part of the code inputs; outputs go to /kaggle/working/analysis_centred/

Every patch asserts that its target text is found, so a change of make_analysis_notebooks.py that breaks a patch stops
this generator instead of writing a wrong notebook.

    python make_centred_analysis_notebooks.py
"""
import os

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell

import make_analysis_notebooks as man

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'notebooks_centred')

V2_NOTE = '''**v2: centred SAE.** The SAE analysed here was trained by the `train_sae_<site>_centred` notebook on
*double-centred* activations: each sample's mean over its tokens and the MI-train mean of each token index (time step,
or channel for the channel tower) are removed before the SAE sees a token, with a smaller dictionary (512 latents for
most sites) and a pre-encoder bias. The first SAEs spent almost all their latents on those two parts (per-window
activity / orientation, time-of-day, channel identity), so very few latents described what happens *within* a series.
The centring map is stored in the checkpoint and applied in every step here (encoding, baselines, edits, ablation), so
nothing else changes in how the steps work. Sample-level information is no longer in these latents by construction:
labels here are about how tokens of a series differ from each other.

Two sections are new: **bottom-up triggered averages** after Step 9 (what the raw signal looks like where a latent
fires, without a property list) and **latent families** after Step 12 (near-duplicates grouped, labelled and ablated
together).'''

TRIGGER_MD = '''## Bottom-up: what the raw signal looks like where a latent fires
No property list needed. For each first-round token-level latent: the derived channels around the moments it peaks
(channel tower: the whole channel series it fires on), against matched moments where it is off (same class, same
position or channel, another unit when possible). The table gives, per latent, the channels with the largest
difference in baseline standard deviations and where it is. **A naming hint, not a label:** when a clear pattern shows
up that no property measures, add it as a property in the Step 10 "added" cell and re-score it.'''

TRIGGER = r'''tok = an.summary[an.summary.first_round & (an.summary.category == 'token-level')].latent.tolist()
trig = sd.triggered_table(an, tok)                    # saved as discover/triggered_table.csv
print('{} first-round token-level latents'.format(len(tok)))
display(trig.head(40))
for j in trig.latent.head(SHOW_PAGES):                # figures for all of them: sd.triggered_average(an, j, show=False)
    sd.triggered_average(an, int(j))                  # saved under discover/
'''

FAMILY_MD = '''## Latent families: near-duplicates labelled and ablated together
Latents whose decoder directions are near copies (cosine > 0.9, average-linkage clusters) do the same job: switching
one off leaves its copies in place, which is why single-latent ablations change almost nothing. A family takes the
label of its best-scoring labelled member and is ablated as a whole (needs the model, like Step 12).'''

FAMILY = r'''fam = sd.latent_families(an, thr=0.9)                 # families.csv; an.family = family id per latent (-1 = alone)
if len(fam):
    display(fam.head(30))
if runner is not None and RUN_ABLATION and len(fam):
    fam_abl = sd.family_ablation(an, runner, fam)    # ablation_families.csv
    display(fam_abl.sort_values('mean_abs_dlogit', ascending=False).head(30))
'''


def patch(src, old, new, count=1):
    assert src.count(old) == count, 'patch target not found {} time(s): {!r}'.format(count, old[:90])
    return src.replace(old, new)


def find(nb, start):
    hits = [i for i, c in enumerate(nb.cells) if c.source.startswith(start)]
    assert len(hits) == 1, 'cell starting with {!r}: {} hits'.format(start, len(hits))
    return hits[0]


def build(s):
    nb = man.build(s, pilot=False)
    name = man.site_name(s)
    C = nb.cells

    h = C[0].source
    h = patch(h, '# Signal properties of ReLU-SAE latents:', '# Signal properties of centred ReLU-SAE latents (v2):')
    h = patch(h, '\n\nRuntime:', '\n\n' + V2_NOTE + '\n\nRuntime (the SAEs are smaller than before, so this is an upper '
                 'bound):')
    h = patch(h, 'the output of the SAE training notebook `train_sae_{}`'.format(name),
              'the output of the centred SAE training notebook `train_sae_{}_centred`'.format(name))
    h = patch(h, '`sae_pages.py`, `sae_edits.py`;', '`sae_pages.py`, `sae_edits.py`, `sae_discover.py` (all updated '
                 'for centring: re-upload the code dataset);')
    h = patch(h, '`/kaggle/working/analysis/{}/`'.format(name), '`/kaggle/working/analysis_centred/{}/`'.format(name))
    h = patch(h, 'overview plots, one page per latent)', 'overview plots, one page per latent, discover/ '
                 'triggered averages, families.csv)')
    C[0].source = h

    i = find(nb, '# ===================== RUN:')
    r = C[i].source
    r = patch(r, "SAE_CHOICE = 'auto'     # 'auto' | 'final' | 'best' | a path to a .pt (one SAE per site; recorded in "
                 "scope.json)\n",
              "SAE_CHOICE = 'auto'     # 'auto' | 'final' | 'best' | a path to a .pt (one SAE per site; recorded in "
              "scope.json)\nSAE_CENTER = 'both'     # keep only SAEs trained with this centring: 'both' (the centred "
              "notebooks) | 'none' (the first SAEs) | None (any)\n")
    r = patch(r, "'/kaggle/working/analysis')", "'/kaggle/working/analysis_centred')")
    C[i].source = r

    i = find(nb, '# Make the analysis code importable')
    m = C[i].source
    m = patch(m, "'sae_pages.py', 'sae_edits.py']", "'sae_pages.py', 'sae_edits.py', 'sae_discover.py']")
    m = patch(m, 'sae_pages as pg, sae_edits as se\n', 'sae_pages as pg, sae_edits as se, sae_discover as sd\n')
    m = patch(m, 'for m in (sp, sc, sa, pg, se):', 'for m in (sp, sc, sa, pg, se, sd):')
    m += ("assert hasattr(sae, 'Centering') and hasattr(sp.SAEWrap, 'center'), \\\n"
          "    'the attached sae.py / sae_props.py are the old ones: re-upload the code dataset'\n")
    C[i].source = m

    i = find(nb, 'an = sa.Analysis(')
    st = C[i].source
    st = patch(st, 'r1 = an.step1_scope(sae_choice=SAE_CHOICE)', 'r1 = an.step1_scope(sae_choice=SAE_CHOICE, '
                   'center=SAE_CENTER)')
    st = patch(st, "display(r1['sae_table'][['kind', 'path', 'd_sae', 'val_var_explained', 'logged_val_var_explained', "
                   "'ve_matches_log',\n                         'val_l0', 'dead_frac', 'near_duplicates']])",
               "display(r1['sae_table'][['kind', 'path', 'center', 'd_sae', 'val_var_explained', "
               "'logged_val_var_explained',\n                         've_matches_log', 'val_var_explained_full', "
               "'val_l0', 'dead_frac', 'near_duplicates']])\n"
               "print('val_var_explained = of the SAE input (centred); val_var_explained_full = of the uncentred "
               "activations,\\n'\n      'counting the part centring removes as kept exactly (it is added back "
               "unchanged in edits and ablation)')")
    C[i].source = st

    i = find(nb, '# Manual look: any latent')
    C[i].source = patch(C[i].source, "# e.g. 'slope[acc_norm,medium]' or 'band_3-8Hz[body_acc_x,long]'",
                        "# e.g. 'trend_slope[acc_norm,medium]' or 'band_power_3-8Hz[body_acc_x,long]'")
    C.insert(i + 1, new_markdown_cell(TRIGGER_MD))
    C.insert(i + 2, new_code_cell(TRIGGER))

    i = find(nb, '# Step 12 (and the optional Step 5 ablation)')
    C.insert(i + 1, new_markdown_cell(FAMILY_MD))
    C.insert(i + 2, new_code_cell(FAMILY))
    standard_properties(nb)
    C[find(nb, '# Make the analysis code importable')].source = IMPORT_V2
    return nb


# The code files are searched for everywhere under INPUT_ROOT. Old copies are often attached too (an earlier version
# of the code dataset, or the output of a training notebook, which saves the sae.py it copied to /kaggle/working),
# so taking the first hit can pick an old file. This cell takes, for every file, a copy that contains a marker of
# the current version (the newest such copy if there are several), says which one, and lists the old ones it skipped.
IMPORT_V2 = r'''# Make the analysis code importable: sae.py (training code, for load_sae) + sae_props / sae_scoring / sae_analysis /
# sae_pages / sae_edits / sae_discover / sae_standard, found anywhere under INPUT_ROOT and copied to CODE_DIR.
# Old copies are often attached too (an earlier code-dataset version, or a training notebook's output, which keeps the
# sae.py it used): every file is taken from a copy that has a marker of the CURRENT version, never just the first hit.
import glob, os, shutil, sys, time
NEEDED = {                                   # file -> text only the current version contains
    'sae.py': 'class Centering', 'sae_props.py': "property_set: str = 'classic'",
    'sae_scoring.py': "'trend_slope'", 'sae_analysis.py': 'import sae_standard as st',
    'sae_pages.py': 'def latent_page', 'sae_edits.py': 'n_latents=len(ids)',
    'sae_discover.py': 'def latent_families', 'sae_standard.py': 'def annotate_scores'}
CODE_DIR = '/kaggle/working/sae_code' if os.path.isdir('/kaggle/working') else os.path.abspath('sae_code')
shutil.rmtree(CODE_DIR, ignore_errors=True)  # no stale copies from an earlier run of this cell
os.makedirs(CODE_DIR, exist_ok=True)
problems = []
for name, marker in NEEDED.items():
    hits = sorted(set(glob.glob(os.path.join(INPUT_ROOT, '**', name), recursive=True)
                      + glob.glob('/kaggle/usr/lib/**/' + name, recursive=True)))
    good = [h for h in hits if marker in open(h, encoding='utf-8', errors='ignore').read()]
    if not good:
        problems.append('{}: {}'.format(name, 'not found under ' + INPUT_ROOT if not hits else
                                        'only OLD copies found: ' + ', '.join(hits)))
        continue
    src = max(good, key=os.path.getmtime)
    shutil.copy(src, os.path.join(CODE_DIR, name))
    old = [h for h in hits if h not in good]
    print('{:<16} <- {}{}'.format(name, src, '   (skipped {} old cop{}: {})'.format(
        len(old), 'y' if len(old) == 1 else 'ies', ', '.join(old)) if old else ''))
if problems:
    raise FileNotFoundError('the current code files are missing - attach (the latest version of) the code dataset:\n  '
                            + '\n  '.join(problems))
for mod in [m for m in sys.modules if m in ('sae',) or m.startswith('sae_')]:
    del sys.modules[mod]                     # a re-run of this cell must not keep modules imported from old files
sys.path.insert(0, CODE_DIR)
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
import sae, sae_props as sp, sae_scoring as sc, sae_analysis as sa, sae_pages as pg, sae_edits as se, sae_discover as sd, sae_standard as st
assert os.path.dirname(os.path.abspath(sae.__file__)) == os.path.abspath(CODE_DIR), sae.__file__
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 90)
pd.set_option('display.max_rows', None)      # show every row (all latents), not just the first and last five
from IPython.display import display
print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)')
'''


STD_NOTE = '''**Standard time-series properties.** With `PROPERTY_SET = 'standard'` (the default here) Step 6 measures the
well-known properties of a time series under their usual names (module `sae_standard`): level, local peak / trough;
amplitude (standard deviation), peak-to-peak amplitude, amplitude envelope; rate of change, trend (slope), trend
strength, curvature; level shift (step change), steepest change, spike / outlier, variance change; dominant frequency,
spectral centroid, band power, zero-crossing rate, spectral entropy; phase of the dominant oscillation; phase shift
(lag); periodicity strength, seasonality strength, seasonal amplitude, deviation from the seasonal pattern; roughness,
lag-1 autocorrelation; skewness, kurtosis; permutation entropy; cross-axis correlation. Each is measured in the
windows that suit it (Step 2 lists the properties of every window; frequencies need the long / spec window), and every
table has a **`label`** column in plain words, e.g. *"Rising trend - Trend (slope) of acc_norm, medium window
(33 steps = 0.66 s)"*, with `property`, `category`, `window` and `window_span` next to it. A latent below its bar
gets *"unclear (closest: ...)"*.'''

STEP6_STD = r'''info6 = an.step6_properties(check=not PILOT)
print(info6)
print('Standard properties measured at this site (definition, windows, the label words for high / low values):')
display(st.catalogue_table(an))                      # also: an.ps_lab.meta = the full property list
an.ps_lab.meta.to_csv(an.path('property_list.csv'), index=False)
'''

STEP7_STD = r'''t0 = time.time()
res7 = an.step7_score()
print('Step 7: {:.0f} s'.format(time.time() - t0))
print('pooled best-property bars:', {('|'.join(map(str, k))): round(v, 5) for k, v in an.bars.items()})
if getattr(an, 'sample_bars', None):
    print('sample-level bars:', an.sample_bars)
res7 = st.annotate_scores(an, res7)                  # + label, property, category, window, window_span
res7.to_csv(an.path('step7_scores_labeled.csv'), index=False)
display(res7.sort_values('top_mi', ascending=False))
if an.site.kind == 'layer0':
    display(an.layer0['table'])
print('baselines (comparison only):')
display(an.baselines.groupby('kind').best_mi.describe())
'''


def standard_properties(nb):
    """Patches for the standard property set (sae_standard)."""
    C = nb.cells
    C[0].source = patch(C[0].source, '\n\nTwo sections are new:', '\n\n' + STD_NOTE + '\n\nTwo sections are new:')
    C[0].source = patch(C[0].source, '`sae_edits.py`, `sae_discover.py`', '`sae_edits.py`, `sae_discover.py`, '
                                                                         '`sae_standard.py`')
    i = find(nb, '# ===================== RUN:')
    C[i].source = patch(C[i].source, "SAE_CENTER = 'both'", "PROPERTY_SET = 'standard'   # 'standard' (well-known "
                        "time-series properties, plain-word labels) | 'classic' (the first property set)\n"
                        "SAE_CENTER = 'both'")
    i = find(nb, '# Step 3 settings: the FROZEN settings')
    C[i].source = patch(C[i].source, 'for k, v in SETTINGS_OVERRIDE.items():',
                        "settings.property_set = PROPERTY_SET          # a measurement choice of these notebooks\n"
                        "if PROPERTY_SET != 'classic':\n"
                        "    settings.pilot_changes = list(settings.pilot_changes) + ['property_set = {} (centred v2 "
                        "notebooks)'.format(PROPERTY_SET)]\n"
                        "print('property set:', settings.property_set)\n"
                        'for k, v in SETTINGS_OVERRIDE.items():')
    i = find(nb, '# Make the analysis code importable')
    m = C[i].source
    m = patch(m, "'sae_discover.py']", "'sae_discover.py', 'sae_standard.py']")
    m = patch(m, 'sae_discover as sd\n', 'sae_discover as sd, sae_standard as st\n')
    m = patch(m, 'for m in (sp, sc, sa, pg, se, sd):', 'for m in (sp, sc, sa, pg, se, sd, st):')
    C[i].source = m
    i = find(nb, 'info6 = an.step6_properties(')
    C[i].source = STEP6_STD
    C[i - 1].source = patch(C[i - 1].source, '## Step 6: measure the signal properties on x_raw',
                            '## Step 6: measure the standard time-series properties on x_raw\nThe table lists every '
                            'property measured here, what it is, the windows it is measured in (with their length) '
                            'and the words its label uses for high and low values.')
    i = find(nb, 't0 = time.time()\nres7 = an.step7_score()')
    C[i].source = STEP7_STD
    C[i - 1].source += ('\n\nThe table has a **`label`** column (plain words, with the property, channel and window) '
                        'and `property`, `category`, `window`, `window_span`; saved as `step7_scores_labeled.csv`.')
    i = find(nb, 'labels = an.step10_labels()')
    C[i].source = patch(C[i].source, "cols = ['latent', 'path', 'label', 'feature',",
                        "cols = ['latent', 'path', 'label', 'property', 'category', 'window', 'window_span', 'feature',")
    i = find(nb, 'an.save()')
    C[i].source = patch(C[i].source, "final_cols = ['latent', 'site', 'label', 'feature',",
                        "final_cols = ['latent', 'site', 'label', 'property', 'category', 'window_span', 'feature',")


def main():
    os.makedirs(OUT, exist_ok=True)
    paths = []
    for s in man.sites():
        p = os.path.join(OUT, 'analyze_{}_centred.ipynb'.format(man.site_name(s)))
        nbformat.write(build(s), p)
        paths.append(p)
    print('{} notebooks in {}:'.format(len(paths), OUT))
    print('\n'.join(os.path.basename(p) for p in paths))


if __name__ == '__main__':
    main()
