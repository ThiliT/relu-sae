"""
Generates the CENTRED (v2) ReLU-SAE training notebooks, one per captured site:

    notebooks_centred/train_sae_<model>_<dataset>_layer<L>[_<tower>]_centred.ipynb

Each one is made from the site's existing training notebook (notebooks/train_sae_*.ipynb, or the hand-made template
train_sae_vanilla_UCIHAR_layer2.ipynb), so every site-specific patch of make_sae_notebooks.py is kept (Run cell,
validation share of PEMS-SF, class wording, channel-tower axis). On top of it:

  * center="both"   double centring (sae.Centering): each sample's mean over its tokens and the MI-train mean of each
                    token index are removed before the SAE. The first SAEs spent their latents on exactly these parts
                    (85-99% near-duplicate latents, almost all of them constant through a window).
  * pre_bias=True   encode (x - b_dec), b_dec started at the data mean (saved in the plain form, see sae.py)
  * expansion       a smaller dictionary: 512 latents for every site, 1,024 for the GTN UCI HAR step tower (941k
                    training rows); before it was 1,024-8,192
  * tests           + the centring test; synthetic recovery with the pre-encoder bias
  * metrics / plots the variance explained of the full (uncentred) activations and the near-duplicate count; the
                    diagnostic plots say that they show the SAE's (centred) input, and pool the RAW activations for
                    the latent-space map (centred activations average to zero over a sample)

Every patch asserts that its target text is found once, so a template change that breaks a patch stops the generator.

    python make_centred_train_notebooks.py
"""
import glob
import os
import re

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, 'train_sae_vanilla_UCIHAR_layer2.ipynb')
SOURCES = os.path.join(HERE, 'notebooks')
OUT = os.path.join(HERE, 'notebooks_centred')

D_MODEL = {('vanilla', 'UCIHAR'): 128, ('vanilla', 'PEMS-SF'): 128,
           ('gtn', 'UCIHAR'): 512, ('gtn', 'PEMS-SF'): 512,
           ('tst-sup', 'UCIHAR'): 64, ('tst-sup', 'PEMS-SF'): 256,
           ('tst-ft', 'UCIHAR'): 64, ('tst-ft', 'PEMS-SF'): 64}
D_SAE = {('gtn', 'UCIHAR', 'step'): 1024}         # every other site: 512
CENTER = 'both'

V2_MD = '''**v2: centred SAE.** This version trains the SAE on *double-centred* activations
(`center="both"`): before a token reaches the SAE, the sample's own mean over its tokens and the MI-train mean of
that token index (time step, or channel for the GTN channel tower) are removed. The first SAEs of this project spent
nearly all their latents on those two parts (per-window activity / orientation, time of day, channel identity): 85-99%
of latents had a near-copy and almost all were constant through a window, so few latents described what happens
*within* a series. The dictionary is also smaller ({d_sae} latents instead of {old}), and the encoder uses a
pre-encoder bias (`pre_bias=True`). The centring map is fitted on the training samples only and saved in
`sae_final.pt` / `sae_best.pt`; `sae.encode` applies it to whole samples `[n, T, d]`, and the analysis notebooks
(`analyze_<site>_centred`) apply it everywhere. `val_var_explained` is of the SAE's (centred) input;
`val_var_explained_full` is of the uncentred activations, counting the removed part as kept exactly.

Attach the **updated `sae.py`** (it has `sae.Centering`); the old one stops at the import check.'''

USE_MD = '''## Using the trained SAE

`load_sae` returns the model and `act_scale`; `model.centering` is the centring map. `encode` on whole raw samples
`[n, T, d]` applies the centring first; on rows `[m, d]` it expects rows that already are the SAE's input (what
`data.read` returns). `reconstruct` gives the full reconstruction of raw samples (removed part + SAE part).'''

USE = '''# needs sae_final.pt, which is written once total_steps is reached
sae_model, act_scale = sae.load_sae(os.path.join(cfg.out_dir, "sae_final.pt"), device="cpu")
print("centring:", sae_model.centering)
x_win = data.read_raw(data.val_idx[:4])                # raw token matrices of 4 validation samples [4, T, d_in]
f = sae.encode(sae_model, x_win, act_scale)            # centring applied inside -> features [4, T, d_sae]
x_rec = sae.reconstruct(sae_model, x_win, act_scale)   # full reconstruction (removed part + SAE part) [4, T, d_in]
x_c = data.read(data.val_idx[:4])                      # the SAE's own input rows (centred) [4 * T, d_in]
assert torch.allclose(f.reshape(-1, f.shape[-1]), sae.encode(sae_model, x_c, act_scale), atol=1e-4)
print(x_win.shape, f.shape, x_rec.shape, "act_scale =", act_scale)
'''


IMPORT_V2 = '''# make the CURRENT sae.py importable. Old copies are often attached too (an earlier dataset version, or the output of
# a training notebook, which keeps the sae.py it copied to /kaggle/working), so the first hit is not good enough:
# use a copy that has the centring code (the newest such copy), and say which one.
import glob, os, shutil, sys

MARKER = "class Centering"
hits = sorted(set(glob.glob("/kaggle/input/**/sae.py", recursive=True)
                  + glob.glob("/kaggle/usr/lib/**/sae.py", recursive=True)))
good = [h for h in hits if MARKER in open(h, encoding="utf-8", errors="ignore").read()]
if not good:
    raise FileNotFoundError("no current sae.py (with centring) under /kaggle/input: attach the latest version of the "
                            "code dataset. sae.py files found (all old): {}".format(hits or "none"))
src = max(good, key=os.path.getmtime)
old = [h for h in hits if h not in good]
CODE_DIR = "/kaggle/working/sae_code"
os.makedirs(CODE_DIR, exist_ok=True)
shutil.copy(src, os.path.join(CODE_DIR, "sae.py"))
sys.modules.pop("sae", None)                  # a re-run must not keep an sae module imported from an old file
sys.path.insert(0, CODE_DIR)
import sae

import torch
assert hasattr(sae, "Centering"), sae.__file__
print("sae.py:", src, "->", sae.__file__)
if old:
    print("skipped {} old sae.py: {}".format(len(old), ", ".join(old)))
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)")
'''


def patch(src, old, new, count=1):
    assert src.count(old) == count, 'patch target found {} times (want {}): {!r}'.format(src.count(old), count,
                                                                                         old[:100])
    return src.replace(old, new)


def run_values(nb):
    src = nb.cells[2].source
    get = lambda k: re.search(r'^{} = (.+?)\s*(#|$)'.format(k), src, re.M).group(1).strip()   # noqa: E731
    tower = get('TOWER')
    return dict(model=get('MODEL').strip('"\''), dataset=get('DATASET').strip('"\''), layer=int(get('LAYER')),
                tower=None if tower == 'None' else tower.strip('"\''))


def site_name(s):
    return '{}_{}_layer{}'.format(s['model'], s['dataset'], s['layer']) + ('_' + s['tower'] if s['tower'] else '')


def build(path):
    nb = nbformat.read(path, as_version=4)
    s = run_values(nb)
    d = D_MODEL[(s['model'], s['dataset'])]
    d_sae = D_SAE.get((s['model'], s['dataset'], s['tower']), 512)
    expansion = max(1, d_sae // d)
    C = nb.cells
    for c in C:
        if c.cell_type == 'code':
            c.outputs, c.execution_count = [], None

    # intro
    h = C[0].source
    old_exp = int(re.search(r'expansion=(\d+),', C[7].source).group(1))
    h = patch(h, '# SAE training on one captured layer', '# Centred SAE training (v2) on one captured layer')
    first, rest = h.split('\n', 1)
    C[0].source = first + '\n\n' + V2_MD.format(d_sae=expansion * d, old='{:,}'.format(old_exp * d)) + '\n' + rest

    # import: the CURRENT sae.py (old copies are often attached too, e.g. inside earlier notebook outputs)
    assert C[3].source.startswith('# make sae.py importable')
    C[3].source = IMPORT_V2

    # config
    c = C[7].source
    c = re.sub(r'expansion=\d+,( *)#', lambda m: 'expansion={},{}#'.format(expansion, m.group(1)), c, count=1)
    assert 'expansion={},'.format(expansion) in c
    c = patch(c, '    ram_limit_gb=16.0,          # larger data is read from disk in shuffled chunks\n',
              '    ram_limit_gb=16.0,          # larger data is read from disk in shuffled chunks\n'
              '    center="{}",              # remove each sample\'s mean over its tokens and each token index\'s '
              'MI-train mean\n'.format(CENTER))
    c = patch(c, '    dec_init_norm=0.1,\n', '    dec_init_norm=0.1,\n'
              '    pre_bias=True,              # encode (x - b_dec); b_dec starts at the mean of the training rows\n')
    c = patch(c, 'd_in {d_in} -> d_sae = {cfg.expansion * d_in}")',
              'd_in {d_in} -> d_sae = {cfg.expansion * d_in}, center={cfg.center}, pre_bias={cfg.pre_bias}")')
    C[7].source = c

    # tests
    C[8].source = patch(C[8].source, '* **Synthetic recovery:**',
                        '* **Centring:** after double centring every training sample has zero mean over its tokens '
                        'and every token index zero mean over the training samples; `encode` on raw samples equals '
                        'the SAE on the centred rows; the map survives saving and loading.\n* **Synthetic recovery:**')
    t = C[9].source
    t = patch(t, '    sae.smoke_test(cfg, steps=200)\n', '    sae.test_centering()\n    sae.smoke_test(cfg, steps=200)\n')
    t = patch(t, 'sae.synthetic_recovery_test(device=cfg.device)',
              'sae.synthetic_recovery_test(device=cfg.device, pre_bias=cfg.pre_bias)')
    C[9].source = t

    # final metrics
    C[13].source = patch(C[13].source, 'print(f"val var_explained      {final[\'val_var_explained\']:.4f}")\n',
                         'print(f"val var_explained      {final[\'val_var_explained\']:.4f}   (of the SAE input: the '
                         'centred activations)")\n'
                         'if "val_var_explained_full" in final:\n'
                         '    print(f"val var_explained full {final[\'val_var_explained_full\']:.4f}   (of the '
                         'uncentred activations; the removed part is kept exactly)")\n'
                         'if "near_duplicates" in final:\n'
                         '    print(f"near-duplicate latents {final[\'near_duplicates\']} of {len(final[\'feature_freq\'])}'
                         '   (decoder cosine > 0.9 with another alive latent; the first SAEs had 28-99%)")\n')

    # using the trained SAE
    assert C[16].source.startswith('## Using the trained SAE')
    C[16].source = USE_MD
    assert C[17].source.startswith('# needs sae_final.pt')
    C[17].source = USE

    # diagnostics
    g = C[18].source
    g = patch(g, '# Uses only the held-out VALIDATION samples (not seen in training; MI-test is not touched).\n',
              '# Uses only the held-out VALIDATION samples (not seen in training; MI-test is not touched).\n'
              '# Centred SAE: "activations" below are the SAE\'s input (centred); the latent-space map pools the RAW '
              'activations,\n# because centred ones average to zero over a sample.\n')
    g, n = re.subn(r'^    pool_x\.append\(x\.view\(len\(sel\), T, d_in\)\.mean\(1\)\.cpu\(\)\)[^\n]*$',
                   '    pool_x.append(data.read_raw(sel).mean(1))           # one vector per sample: RAW activations, '
                   'mean over tokens', g, flags=re.M)
    assert n == 1, 'pool_x line found {} times'.format(n)
    g = patch(g, '("1. original activations", "2. SAE reconstruction", "3. error = original - reconstruction")',
              '("1. SAE input (centred activations)", "2. SAE reconstruction", "3. error = input - reconstruction")')
    g = patch(g, '[SAE close to model]")',
              '[centred SAE: lower is expected, the per-sample mean that carries the activity is removed by design]")')
    C[18].source = g
    nb.metadata.setdefault('kaggle', {}).update({'accelerator': 'gpu', 'isGpuEnabled': True,
                                                 'isInternetEnabled': False})
    return s, nb, expansion * d, old_exp * d


def main():
    os.makedirs(OUT, exist_ok=True)
    paths = [TEMPLATE] + sorted(glob.glob(os.path.join(SOURCES, 'train_sae_*.ipynb')))
    rows = []
    for p in paths:
        s, nb, d_sae, old = build(p)
        out = os.path.join(OUT, 'train_sae_{}_centred.ipynb'.format(site_name(s)))
        nbformat.write(nb, out)
        rows.append((os.path.basename(out), old, d_sae))
    print('{} notebooks in {}'.format(len(rows), OUT))
    for name, old, new in rows:
        print('  {:<58} d_sae {:>5,} -> {:>5,}'.format(name, old, new))


if __name__ == '__main__':
    main()
