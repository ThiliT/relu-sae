"""
Generates the four FordA SAE notebooks that capture their activations ON THE FLY (no activation file):

    notebooks_online/train_sae_online_<model>_FordA_layer<L>[_step]_centred.ipynb      model = vanilla | tst-sup | tst-ft | gtn

Each notebook loads the trained model (frozen), runs the capture checks, hooks one middle block, keeps its MI-train
activations in RAM, trains the centred ReLU SAE (sae.py, unchanged training code), and finishes with the 2 x 2 splice
test on TEST (online_acts.splice_eval). The cells from "Final metrics" on are taken from the centred template
notebooks_centred/train_sae_vanilla_UCIHAR_layer2_centred.ipynb; only the label source (no .h5 file) and the class
wording of the diagnostic cell are patched, and every patch asserts that its target text is found.

It also copies the updated capture module E:/models/mi_capture/mi_io.py (>= 1.1, knows FordA) next to sae.py, so the
code dataset to upload is this folder: sae.py, mi_io.py, online_acts.py. Edit mi_io.py in E:/models/mi_capture, not here.

    python make_online_forda_notebooks.py
"""
import copy
import os
import shutil
import sys

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "notebooks_centred", "train_sae_vanilla_UCIHAR_layer2_centred.ipynb")
OUT = os.path.join(HERE, "notebooks_online")
MI_IO_SRC = os.environ.get("MI_IO_SRC", r"E:\models\mi_capture\mi_io.py")

sys.path.insert(0, HERE)
import online_acts  # noqa: E402  (FORDA_RUNS, FORDA_SITES: one source of truth)

MODEL_NAME = {"vanilla": "Vanilla Transformer", "gtn": "GTN (Gated Transformer Network)",
              "tst-sup": "TST supervised (\"v1\", a2)", "tst-ft": "TST pretrained + fine-tuned (\"v2\", b3)"}
SITE_TEXT = {
    "vanilla": "block 2 of 3, `encoder.layers[1].hook_resid_post`: the residual stream after block 2 (pre-LN, before "
               "the final LayerNorm). 501 tokens per sample; the `[CLS]` token (position 0) is dropped, so the SAE sees "
               "the 500 time-step tokens.",
    "tst-ft": "block 2 of 3, output of `transformer_encoder.layers[1]` (after its 2nd BatchNorm; TST is post-norm, so "
              "this is what travels between blocks). 500 tokens per sample.",
    "tst-sup": "block 1 of 1, output of `transformer_encoder.layers[0]` (the model has no middle block; its input, "
               "\"block 0\", is W x_t + b + pe_t of a 1-channel series, i.e. one input-dependent direction, so the "
               "output is used). This model reaches only 57% test accuracy (majority class 51.6%): treat this SAE as "
               "a control and run it last.",
    "gtn": "block 4 of 8 of the step-wise tower, `encoder_list_1[3]` output (after its 2nd LayerNorm). 500 tokens per "
           "sample. The channel-wise tower has one token per sample (C = 1) and is not used.",
}
INPUTS = {
    "vanilla": "the FordA Vanilla training output (`FordA-vanilla-transformer/` or its zip: `mi/seed_<s>/checkpoints/"
               "last_epoch.pt`, `mi/seed_<s>/reports/last_epoch_test_predictions.csv` for seeds 0, 1, 2, and the "
               "`vtsc/` code folder inside it)",
    "gtn": "the FordA GTN training output (`FordA/` or `GTN_FordA_results.zip`: `best_train_loss_model.pt`, "
           "`best_model.pt`, `metrics.json`, `test_predictions.csv`) and `gtn-custom` (the GTN code)",
    "tst-sup": "the FordA TST training output of the v2 session (it holds both runs; `FordA/supervised/a2_full_train/"
               "L1_H8_D64_F256/` with `checkpoints/model_last.pth`, `configuration.json`, `normalization.pickle`, "
               "`predictions_test_last.csv`, `results.json`) and `tst-custom-code`",
    "tst-ft": "the FordA TST training output of the v2 session (`FordA/pretrained/b3_finetune_full_train/"
              "L3_H16_D128_F256/` with `checkpoints/model_last.pth`, `configuration.json`, `normalization.pickle`, "
              "`predictions_test_last.csv`, `results.json`) and `tst-custom-code`",
}


def md(src):
    return nbformat.v4.new_markdown_cell(src)


def code(src):
    return nbformat.v4.new_code_cell(src)


def run_name(model):
    s = online_acts.FORDA_SITES[model]
    return "{}_FordA_layer{}".format(model, s["layer"]) + ("_{}".format(s["tower"]) if s["tower"] else "")


def intro(model):
    s = online_acts.FORDA_SITES[model]
    d_sae = s["expansion"] * s["d_model"]
    return md(f"""# Centred SAE (v2) on FordA, {MODEL_NAME[model]}: activations captured on the fly

**No activation file.** The UCI HAR / ECG5000 / PEMS-SF SAEs read an `.h5` file written by a capture notebook. For
FordA this notebook loads the trained model itself, freezes it (eval mode, no gradients: dropout off, TST BatchNorm on
its running statistics), hooks one block, and keeps that block's output for the MI-train samples (all 3601 TRAIN
series) in RAM as float16 `[3601, 500, d]`. The SAE trains on those tokens, one row per token, in shuffled batches of
4096 from many series. The validation set is 5% of the **series** (whole samples). TEST (1320 series) is never used for
training; it is used once at the end for the splice test.

**Site:** {SITE_TEXT[model]}

**SAE:** ReLU + L1, `center="both"` (each series' own mean over its tokens and each time step's MI-train mean are
removed before the SAE), `pre_bias=True`, `d_in = {s['d_model']}`, `expansion = {s['expansion']}` -> **{d_sae}
latents** (about {1710000 // d_sae:,} training rows per latent). Same settings as the centred UCI HAR / PEMS-SF SAEs.

**Before training, the capture checks gate the run** (from `mi_io.Capture`, nothing is written): the model is the
trained one (predictions == the ones saved during training), the input equals the stored normalisation formula, the
class index -> raw label map (-1 / 1) is consistent, the hook does not change the logits, and float16 is in range.

**Inputs to attach:**
1. {INPUTS[model]},
2. `tst-datasets` (has `FordA/FordA_TRAIN.ts`, `FordA_TEST.ts`),
3. the code dataset with the **updated** `sae.py`, `mi_io.py` (>= 1.1) and `online_acts.py` (`relu_sae/`).

GPU T4. Internet can stay off.

**Outputs** (`/kaggle/working/sae_out/`): `log.jsonl`, `ckpt.pt`, `sae_final.pt`, `sae_best.pt` (each with a `source`
record: checkpoint sha256, hook, block, token positions, class map, checks), `site.json` (the same record),
`splice.json` and `splice_per_sample.npz` (the splice test).

**Steps:** run settings -> code -> frozen model + checks -> capture -> config -> tests -> training -> metrics and
plots -> splice test (2 x 2, paired bootstrap).""")


def run_cell(model):
    s = online_acts.FORDA_SITES[model]
    tower = '"{}"'.format(s["tower"]) if s["tower"] else "None"
    return code(f"""# ===================== RUN: model and site (set by make_online_forda_notebooks.py) =====================
MODEL = "{model}"       # vanilla | gtn | tst-sup | tst-ft
DATASET = "FordA"
LAYER = {s['layer']}               # block (1-based) whose output is hooked: the FordA middle block of this model
TOWER = {tower}            # GTN: "step"; other models: None
EXPANSION = {s['expansion']}           # d_sae = EXPANSION * d_model = {s['expansion'] * s['d_model']}
VANILLA_SEED = None     # vanilla only: None = the seed with the median test accuracy of the attached seeds 0, 1, 2

INPUT_ROOT = "/kaggle/input"
WORK_DIR = "/kaggle/working"
DATA_DIR = None         # None = search INPUT_ROOT (tst-datasets preferred); GTN: set to its own data copy if Check 2a fails
DEVICE = None           # None = cuda if available
CAPTURE_BATCH = None    # None = the model's evaluation batch size (the batches of Check 2 are reused for Check 1)
RUN = None              # None = the FordA run of this model (online_acts.FORDA_RUNS); a dict to use another run
CHECK_SIZES = True      # check the real FordA sizes (3601 / 1320 series, 500 steps, 2 classes) and the architecture""")


CODE_CELL = code('''# make the CURRENT code importable: sae.py (with the source record), mi_io.py (>= 1.1, knows FordA) and
# online_acts.py. Old copies may be attached too (an earlier dataset version, a capture notebook output with mi_io 1.0),
# so each file is taken from the newest copy that has the needed code, and the skipped copies are listed.
import glob, json, os, shutil, sys

CODE_FILES = {"sae.py": 'source = getattr(data, "source", None)', "mi_io.py": "'FordA'", "online_acts.py": "class OnlineSite"}
CODE_DIR = os.path.join(WORK_DIR, "sae_code")
os.makedirs(CODE_DIR, exist_ok=True)
for name, marker in CODE_FILES.items():
    hits = sorted(set(glob.glob(os.path.join(INPUT_ROOT, "**", name), recursive=True)
                      + glob.glob("/kaggle/usr/lib/**/" + name, recursive=True)))
    good = [h for h in hits if marker in open(h, encoding="utf-8", errors="ignore").read()]
    if not good:
        raise FileNotFoundError("no current {} under {}: attach the latest code dataset (relu_sae/: sae.py, mi_io.py, "
                                "online_acts.py). Copies found (all old): {}".format(name, INPUT_ROOT, hits or "none"))
    src = max(good, key=os.path.getmtime)
    shutil.copy(src, os.path.join(CODE_DIR, name))
    print("{:<15} {}{}".format(name, src, "   (skipped {} old)".format(len(hits) - len(good)) if len(hits) > len(good) else ""))
for m in ("sae", "mi_io", "online_acts"):
    sys.modules.pop(m, None)                  # a re-run must not keep modules imported from old files
sys.path.insert(0, CODE_DIR)
import sae, mi_io, online_acts

import numpy as np
import torch
assert hasattr(sae, "Centering") and DATASET in mi_io.DATASETS
print("mi_io", mi_io.__version__, "| online_acts", online_acts.__version__, "| torch", torch.__version__,
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)")''')

MODEL_MD = md("""## Frozen model and capture checks

`OnlineSite.prepare()` runs the capture pipeline up to its first pass (`mi_io.Capture`: locate the run, load it in eval
mode, build the input with the model's own pipeline, predict every sample) and stops there: **no file is written**.
Checks: **2** (GTN: 2a and 2b) the predictions equal those saved during training, **5** the input equals the stored
normalisation formula, **6** counts, shapes, class index -> raw label (-1 / 1) and the MI split (MI-train = TRAIN).
A failed check stops the notebook. Vanilla: the seed is the one with the median test accuracy of the attached seeds.""")

MODEL_CELL = code("""site = online_acts.OnlineSite(mi_io, MODEL, DATASET, LAYER, TOWER, run=RUN, input_root=INPUT_ROOT, data_dir=DATA_DIR,
                              vanilla_seed=VANILLA_SEED, batch_size=CAPTURE_BATCH, device=DEVICE,
                              expected="auto" if CHECK_SIZES else None, expected_arch="auto" if CHECK_SIZES else None)
site.prepare()
print("classes:", ", ".join("{} = {} (raw {})".format(i, n, r) for i, (n, r) in
                            enumerate(zip(site.class_names, site.class_to_raw))))""")

CAPTURE_MD = md("""## Capture (in memory)

One pass over the MI-train samples with a read-only hook on the chosen block, in the same batches as the prediction
pass above. Each batch goes to the CPU as float16 right away. Checks **1** (the hook does not change the logits) and
**4** (float16 finite and in range). The array stays in RAM for the whole session; nothing is written to disk.""")

CAPTURE_CELL = code("""ACTS = site.capture(mi=0)                      # float16 [n_MI-train, tokens, d]; MI-train = all TRAIN series
Y_ACTS = site.y                                # class index of each captured series (same order as ACTS)
CLASS_NAMES = ["{} (raw {})".format(n, r) for n, r in zip(site.class_names, site.class_to_raw)]
SOURCE = site.source()                         # provenance record, stored in every SAE checkpoint
RUN_NAME = f"{MODEL}_{DATASET}_layer{LAYER}" + (f"_{TOWER}" if TOWER else "")
print(f"run {RUN_NAME}: ACTS {ACTS.shape} {ACTS.dtype} ({ACTS.nbytes / 1e9:.2f} GB in RAM), hook {SOURCE['hook_name']}")
print("class counts:", dict(zip(CLASS_NAMES, np.bincount(Y_ACTS).tolist())))
print("test accuracy: reported {} | recomputed {}".format(SOURCE["reported_test_acc"], SOURCE["recomputed_test_acc"]))""")

CONFIG_MD = md("""## Config

Same settings as the centred UCI HAR / PEMS-SF SAEs. The data come from `ACTS` (no `data_path`); `[CLS]` is already
dropped. For a short first run set `total_steps=2000`. To continue a run, set `resume_from` to its `ckpt.pt`: the
capture is repeated (identical activations: the model is frozen and the batches are the same), and the centring map of
the checkpoint must match.""")

CONFIG_CELL = code("""# ===================== CONFIG =====================
cfg = sae.Config(
    # data: captured above (ACTS); validation = val_frac of the SERIES, split by sample
    data_path="",               # no activation file
    acts_key=site.spec["key"],  # recorded only
    mi_split=None,              # ACTS holds only MI-train series already
    drop_cls=False,             # [CLS] already dropped by the capture
    val_frac=0.05,              # share of the MI-train series held out for validation (180 of 3601)
    ram_limit_gb=16.0,
    center="both",              # remove each series' mean over its tokens and each time step's MI-train mean
    # model
    expansion=EXPANSION,        # d_sae = expansion * d_in
    dec_init_norm=0.1,
    pre_bias=True,              # encode (x - b_dec); b_dec starts at the mean of the training rows
    # optimisation
    lr=5e-5,
    lr_decay_frac=0.2,
    l1_coeff=5.0,
    l1_warmup_frac=0.05,
    batch_size=4096,
    total_steps=50_000,
    grad_clip=1.0,
    seed=0,
    device="cuda:0",
    # logging and checkpoints
    log_every=100,
    eval_every=5_000,
    ckpt_every=5_000,
    dead_window=1_000_000,
    out_dir=os.path.join(WORK_DIR, "sae_out"),
    resume_from=None,           # e.g. "/kaggle/input/<previous-version>/sae_out/ckpt.pt"
    max_hours=11.5,
)
RUN_TESTS = True

n_samples, n_tokens, d_in = ACTS.shape
n_train_rows = (n_samples - max(1, round(cfg.val_frac * n_samples))) * n_tokens
print(f"{RUN_NAME}: {n_samples} MI-train series x {n_tokens} tokens = {n_samples * n_tokens:,} rows "
      f"(about {n_train_rows:,} for training), d_in {d_in} -> d_sae = {cfg.expansion * d_in} "
      f"({n_train_rows // (cfg.expansion * d_in):,} training rows per latent), "
      f"{cfg.total_steps * cfg.batch_size / n_train_rows:.0f} epochs, center={cfg.center}, pre_bias={cfg.pre_bias}")""")

TESTS_MD = md("""## Tests

* **Rescaling:** `x_hat` stays the same after the decoder rows are rescaled to unit norm.
* **Centring:** after double centring every training sample has zero mean over its tokens and every token index zero
  mean over the training samples; `encode` on raw samples equals the SAE on the centred rows; save / load keeps the map.
* **Smoke test:** 200 steps on random data with the real shape (tokens, d_in); the loss must decrease; resume from the
  checkpoint while reading from disk in chunks.
* **Synthetic recovery:** sparse non-negative combinations of 256 known directions in 64 dimensions; nearly all should
  match a decoder row (cosine > 0.9).""")

TESTS_CELL = code("""if RUN_TESTS:
    sae.test_rescale_equivalence()
    sae.test_centering()
    sae.smoke_test(cfg, steps=200, shape=ACTS.shape[1:])
    n_found = sae.synthetic_recovery_test(device=cfg.device, pre_bias=cfg.pre_bias)
    assert n_found >= 0.9 * 256, f"only {n_found}/256 directions recovered\"""")

TRAIN_MD = md("""## Full training

`sae.ActivationData` takes the in-memory array: it splits by **series** (5% held out), fits the centring map on the
training series only, and keeps both the float16 array (for raw reads) and a float32 copy of the rows (moved to the GPU
when it uses under 30% of its memory). Peak RAM for GTN is about 1.8 GB (float16) + 3.7 GB (float32 rows).""")

TRAIN_CELL = code("""data = sae.ActivationData(ACTS, cfg)           # validation split by series, as for the .h5 files
data.source = SOURCE                           # stored in ckpt.pt / sae_best.pt / sae_final.pt
os.makedirs(cfg.out_dir, exist_ok=True)
with open(os.path.join(cfg.out_dir, "site.json"), "w") as fh:
    json.dump(SOURCE, fh, indent=1)
assert len(set(data.val_idx) & set(data.train_idx)) == 0
print(data)
model, final = sae.train(cfg, data)""")

SPLICE_MD = md("""## Splice test: does the model still work with the SAE inside? (TEST, 2 x 2)

The block output is replaced inside the frozen model on the 1320 TEST series (vanilla: `[CLS]` passes unchanged).
With `center="both"` each token splits exactly into the series' own mean `m_n`, a fixed positional offset `off_t`,
and the deviation `x_c` that the SAE models. Each pass keeps or swaps the series mean and keeps or drops the
deviations:

| | latents on (deviations kept) | latents = 0 (deviations dropped) |
|---|---|---|
| **own series mean** | spliced = `sae.reconstruct(x)` | zero-latent = `m_n + off_t + b_dec/s` |
| **MI-train mean swapped in** | mean-swapped | corner = `token_mean[t] + b_dec/s` (exact) |

plus the clean model, an identity pass (`m_n + off_t + x_c`, must equal clean: a self-check) and the literature's
per-position mean ablation (`token_mean[t]`).

* **Zero-latent vs clean** (a result in its own right): is the per-series mean (+ offset) enough for the rest of the
  model? If it is already close to clean, the latents are not needed here and the per-position-mean score proves little.
* **Primary score** `(CE_zero - CE_spliced) / (CE_zero - CE_clean)`: the share of that gap the dictionary closes.
* **Mean-swapped vs spliced / corner vs zero-latent:** does the model *need* the per-series means?

Per-series cross-entropies are saved for every pass, and a **paired bootstrap** (1000 draws, the same series for
every pass) gives 95% intervals. A ratio is reported only when its denominator's interval is above 0; otherwise the
conclusion comes from the raw CEs.""")

SPLICE_CELL = code("""SPLICE_SAE = None   # None = sae_final.pt in cfg.out_dir; or os.path.join(cfg.out_dir, "sae_best.pt")
path = SPLICE_SAE or os.path.join(cfg.out_dir, "sae_final.pt")
if not os.path.exists(path):
    raise FileNotFoundError(f"{path} not found: finish training (resume from ckpt.pt) or set SPLICE_SAE")
sae_splice, scale_splice = sae.load_sae(path, device=str(site.cap.device))
SPLICE = online_acts.splice_eval(site, sae_splice, scale_splice, mi=1, n_boot=1000, seed=0, out_dir=cfg.out_dir,
                                 sae_lib=sae)
print("written:", os.path.join(cfg.out_dir, "splice.json"), "and splice_per_sample.npz")""")


def patch(src, old, new, count=1):
    n = src.count(old)
    assert n == count, "patch target found {} times (expected {}): {!r}".format(n, count, old[:80])
    return src.replace(old, new)


def template_cells():
    """Cells 12-18 of the centred template: final metrics, curves, firing histogram, using the SAE, diagnostics."""
    nb = nbformat.read(TEMPLATE, as_version=4)
    cells = nb.cells
    starts = {12: "## Final metrics", 13: "import numpy as np", 14: "# training curves", 15: "# histogram of log10",
              16: "## Using the trained SAE", 17: "# needs sae_final.pt", 18: "# ===================== Diagnostic plots"}
    for i, s in starts.items():
        assert cells[i].source.startswith(s), "template cell {} changed: {!r}".format(i, cells[i].source[:60])
    out = [copy.deepcopy(cells[i]) for i in range(12, 19)]
    for c in out:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
        c.pop("id", None)
    diag = out[-1]
    src = diag.source
    src = patch(src, 'if "data" not in globals():\n    data = sae.load_data(cfg)',
                'if "data" not in globals():\n    raise RuntimeError("run the capture and training cells first: the '
                'activations live in memory (ACTS)")')
    a = src.index("# ---- class labels (one per sample), if the .h5 file stores them ----")
    b = src.index("lab_key, lab, other = read_labels()") + len("lab_key, lab, other = read_labels()")
    src = (src[:a] + "# ---- class labels (one per sample): from the model's own data pipeline, in the order of ACTS ----\n"
           'lab_key, lab, other = "site.y (MI-train, class index)", (Y_ACTS, CLASS_NAMES), None' + src[b:])
    src = patch(src, 'names = UCIHAR_NAMES if (DATASET == "UCIHAR" and len(uniq) == 6) else [f"class {u}" for u in uniq]',
                'names = [f"class {u}" for u in uniq]')
    src = patch(src, 'LABEL_KEY = None       # class labels: auto-detected in the .h5 file; set e.g. "data/y" if that fails\n',
                '')
    src = patch(src, '    print("no class labels found in the .h5 file" + (f" (1-D arrays seen: {other})" if other else "")\n'
                     '          + ": the latent space is coloured by time step instead. Set LABEL_KEY to use labels.")',
                '    print("no class labels: the latent space is coloured by time step instead")')
    src = patch(src, "After a kernel restart you only need the Run, sae.py, activation-file and Config cells; training is "
                     "not re-run.",
                "Needs the capture and training cells of this session (the activations are in memory).")
    for old, new in (("activities", "classes"), ("activity", "class")):
        src = src.replace(old, new)
    assert "h5py.File" not in src and "read_labels" not in src and "UCIHAR" not in src, "diagnostic cell still reads h5"
    diag.source = src
    return out


def build(model, tcells):
    cells = [intro(model), md("## Run settings"), run_cell(model), CODE_CELL, MODEL_MD, MODEL_CELL, CAPTURE_MD,
             CAPTURE_CELL, CONFIG_MD, CONFIG_CELL, TESTS_MD, TESTS_CELL, TRAIN_MD, TRAIN_CELL]
    cells += copy.deepcopy(tcells)
    cells += [SPLICE_MD, SPLICE_CELL]
    cells = copy.deepcopy(cells)
    for i, c in enumerate(cells):                  # unique, stable cell ids
        c["id"] = "{}-{:02d}".format(model, i)
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata.update({"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                        "language_info": {"name": "python"}})
    return nb


def sync_mi_io():
    dst = os.path.join(HERE, "mi_io.py")
    if not os.path.isfile(MI_IO_SRC):
        assert os.path.isfile(dst), "mi_io.py not found at {} and no copy in {}".format(MI_IO_SRC, HERE)
        print("mi_io.py: source {} not found, keeping the existing copy".format(MI_IO_SRC))
        return
    shutil.copyfile(MI_IO_SRC, dst)
    text = open(dst, encoding="utf-8").read()
    assert "'FordA'" in text, "mi_io.py has no FordA support"
    print("mi_io.py: copied from", MI_IO_SRC)


def main():
    sync_mi_io()
    os.makedirs(OUT, exist_ok=True)
    tcells = template_cells()
    paths = []
    for model in ("vanilla", "tst-sup", "tst-ft", "gtn"):
        nb = build(model, tcells)
        path = os.path.join(OUT, "train_sae_online_{}_centred.ipynb".format(run_name(model)))
        nbformat.validate(nb)
        nbformat.write(nb, path)
        paths.append(path)
        print("wrote", os.path.relpath(path, HERE))
    return paths


if __name__ == "__main__":
    main()
