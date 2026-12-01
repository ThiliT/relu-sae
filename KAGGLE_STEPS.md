# Running the SAE training on Kaggle

> **FordA:** no activation files. The notebooks in `notebooks_online/` capture the activations from the frozen model in
> the session and end with a splice test. See [`ONLINE_FORDA.md`](ONLINE_FORDA.md).

> **v2 (centred SAEs):** `notebooks_centred/` holds the centred versions of these notebooks (double-centred activations, smaller dictionaries, bottom-up triggered averages, latent families). What changed, why, and how to run them: [`CENTRED_SAE_V2.md`](CENTRED_SAE_V2.md). Re-upload the code dataset first: `sae_discover.py` and `sae_standard.py` are new, and `sae.py` / `sae_props.py` / `sae_scoring.py` / `sae_analysis.py` / `sae_edits.py` changed (old runs reproduce unchanged).

The files you need:

| File | What it is |
|---|---|
| `sae.py` | model, data loading, training, metrics, saving and loading, tests |
| `train_sae.ipynb` | the Kaggle notebook (config, tests, training, plots) |
| activation file | `{model}_{dataset}.h5` written by a `capture-*` notebook |

Kaggle's menu names change from time to time. If a button below is named a little differently,
look for the closest match.

## 1. Attach the activation files

Each `capture-<model>-<dataset>` notebook saves one file, `{model}_{dataset}.h5` (for example
`tst-sup_UCIHAR.h5`), in its output. These files are already on Kaggle. You can attach them in
either of two ways:

* **As notebook output (no upload).** In the training notebook, choose **Add Input** → *Your
  Work* → *Notebooks* → the capture notebook. Its output is mounted read-only under
  `/kaggle/input/`.
* **As a Dataset.** Open the capture notebook's version → **Output** tab → **New Dataset**, or
  download the `.h5` files and upload them with **Create** → **New Dataset**. Leave the dataset
  **Private**.

Inside each file:

| Array | Shape | Meaning |
|---|---|---|
| `acts/start`, `acts/middle`, `acts/end` | [N, T_tok, d] float16 | block outputs; TST with 1 layer has no `middle` |
| `acts/step/<pos>`, `acts/channel/<pos>` | [N, T, d] and [N, C, d] | GTN: step-wise and channel-wise tower |
| `data/mi_split` | [N] | 0 = MI-train, 1 = MI-test |

Train one SAE per array: pick it with `acts_key` in the config. The SAE trains only on MI-train
samples (`mi_split=0`), and 5% of those samples are held out for validation. MI-test is never
used, so it stays clean for later analysis.

For Vanilla files, token 0 is `[CLS]`. Its distribution differs from the time-step tokens, so it
is dropped by default (`drop_cls=True`). The files have no padding: the capture checks confirm
that every sample has full length.

**Finding the path.** In the notebook editor, open the **Input** panel on the right, hover over
a file and click the copy-path icon. The second code cell of the notebook lists every attached
`.h5` file with its activation arrays and their shapes.

## 2. Upload `sae.py`

Pick one of these two options.

**Option A: inside a Dataset (simplest).** Add `sae.py` to the activation dataset, or make a
small separate dataset (for example `sae-code`) that holds only `sae.py`. The first notebook cell
finds `sae.py` under `/kaggle/input/`, copies it to `/kaggle/working/` and adds that folder to
`sys.path`.

To update the code later, upload a new version of that dataset. In the notebook, the Input
panel offers to update the attached input to the new version.

**Option B: as a Utility Script.**

1. Go to **Create** → **New Notebook**.
2. Under **File** → **Editor type**, choose **Script**.
3. Paste the contents of `sae.py` and name the script `sae`. The module name comes from the
   script name.
4. Choose **File** → **Set as Utility Script**, then **Save Version**.
5. In the training notebook, choose **File** → **Add utility script** (or **Add Input** → *Your
   Work* → the `sae` script).

Kaggle puts utility scripts on `sys.path`, so `import sae` works directly.

## 3. Create the notebook and set it up

1. Go to **Create** → **New Notebook**, then **File** → **Import Notebook** and upload
   `train_sae.ipynb`.
2. **Add Input** → attach the capture output (or activation dataset), and the `sae.py` dataset or
   utility script.
3. **Settings** (right panel or **Session options**) → **Accelerator** → **GPU T4** (T4 x2 is
   fine; the code uses one GPU) or **GPU P100**.
4. **Internet** can stay **off**. Everything used (torch, numpy, h5py, matplotlib) is preinstalled.
   Turn it on only if you need a `pip install`.

## 4. Test first, then a short run, then the full run

1. Set the **Run** cell at the top of the notebook. It is the only cell that changes between
   SAEs; `sae.py` stays the same. As shipped, it is set to GTN / UCI HAR / layer 4 / step-wise
   tower:

   ```python
   MODEL = "gtn"          # vanilla | gtn | tst-sup | tst-ft
   DATASET = "UCIHAR"     # UCIHAR | ECG5000 | PEMS-SF
   LAYER = 4              # block number (1-based) of a captured block
   TOWER = "step"         # GTN: "step" or "channel"; other models: None
   ```

   The "Activation file" cell finds `{MODEL}_{DATASET}.h5` anywhere under `/kaggle/input`. It
   then picks the array whose `block_number` equals `LAYER` (in `TOWER` for GTN) and prints what
   it chose. Only the captured blocks exist: the first block, the lower-middle block (L+1)//2
   and the last block L. For GTN with 8 layers, these are 1, 4 and 8. For a 1-layer TST, use
   `LAYER=0` for the input of block 1 and `LAYER=1` for its output.

   If the file is missing, the block was not captured, or `TOWER` doesn't fit the model, the
   cell stops with an error that lists the captured blocks. `d_in`, the number of tokens per
   sample and the Vanilla `[CLS]` token are all handled from the file itself.

   For each new SAE, make a copy of the notebook (**File** → **Save a copy**, or import
   `train_sae.ipynb` again). Change the Run cell, attach that model's activation dataset, and
   commit. You can tune `l1_coeff`, `expansion` and `total_steps` per SAE in the config cell.
2. Click **Run All** with `RUN_TESTS = True`. The test cell must pass:
   * `rescale test passed`
   * `smoke test passed`
   * `synthetic recovery: N/256 directions found`, with N of at least 230
3. **Short run:** set `total_steps=2000` and run the training cells. Check that the loss goes
   down, that `l0` and `var_explained` look sensible, and note the speed (`it/s`) in the log.
   Use the speed to work out how many steps fit in about 11 hours.

   The log header also prints how many epochs `total_steps` makes. The datasets are small, so
   the default 50,000 × 4096 can be a lot. UCI HAR has about 0.94M MI-train tokens, which makes
   about 220 epochs. PEMS-SF has only about 38k tokens per array (267 × 144), which makes
   thousands of epochs. Lower `total_steps` (or `batch_size`) for the small arrays, and watch
   `val_var_explained` against the training value for overfitting.
4. **Full run:** set `total_steps` to the real value. You can set `RUN_TESTS = False` to save a
   few minutes. Then click **Save Version** → **Save & Run All (Commit)** → **Save**.

A committed version runs on Kaggle's servers and keeps running after you close the browser.
You can watch its progress from the notebook's **Versions** list.

Sessions are limited to **12 hours**, and GPU time counts against your weekly quota. With
`max_hours=11.5`, training stops cleanly before the limit and saves `ckpt.pt`, so the run can be
resumed (step 7).

## 5. Where the outputs are

Everything is written to `/kaggle/working/sae_out/`:

| File | Contents |
|---|---|
| `log.jsonl` | one JSON line every `log_every` steps, plus a validation line every `eval_every` steps |
| `ckpt.pt` | SAE state, optimizer state, step, dead-feature counters, `act_scale`, config |
| `sae_final.pt` | SAE with unit-norm decoder rows, config, `d_in`, `d_sae`, `act_scale` (written when `total_steps` is reached) |
| `sae_best.pt` | the same, for the evaluation with the lowest validation objective (recon + `l1_coeff` × sparsity, counted after the L1 warm-up); `best` holds its step and metrics. It is carried over on resume. It is chosen on the validation samples, so its validation metrics are slightly optimistic |

To get the files, open the notebook's viewer page, pick the version, and open the **Output**
tab. You can download single files or all of them.

Outputs are small. For `d_in=512` and `expansion=16`, `ckpt.pt` is about 0.1 GB, well under the
20 GB limit of `/kaggle/working`. The final-metrics cell prints the total size.

To use the model elsewhere:

```python
import sae
model, act_scale = sae.load_sae("sae_final.pt")
f = sae.encode(model, x_raw, act_scale)      # raw activations [n, d_in] -> features [n, d_sae]
x_rec = sae.decode(model, f, act_scale)      # back to the raw activation space
```

## 6. Reading the metrics

| Metric | Meaning |
|---|---|
| `l0` | mean number of active features per input |
| `var_explained` | 1 − recon_loss / variance of the inputs (1.0 is perfect) |
| `dead_frac` | fraction of features that did not fire on the last `dead_window` (1M) training inputs |
| `val_*` | the same, on the full validation set |

What to change:

* **`l0` too high** (features not sparse enough): raise `l1_coeff`.
* **`var_explained` too low** (poor reconstructions): lower `l1_coeff`.
* **`dead_frac` high**: lower `expansion`, or raise `lr` slightly.

`dead_frac` stays at 0 until the model has seen `dead_window` training inputs. On a small
dataset that can take several epochs, which is expected.

Change one setting at a time and compare short runs before committing a long one.

## 7. Resuming after the session limit

1. Open the notebook in the editor. **Add Input** → *Your Work* → *Notebooks* → pick this
   notebook. Its latest version's output is mounted read-only under `/kaggle/input/`. Use the
   Input panel to copy the path to `sae_out/ckpt.pt`.

   If Kaggle won't attach the notebook's own output, open the version's **Output** tab, create a
   new Dataset from it, and attach that dataset instead.
2. In the config cell, set `resume_from` to that path, for example
   `resume_from="/kaggle/input/<notebook-slug>/sae_out/ckpt.pt"`.
   Keep `total_steps` and the other settings the same, so the learning-rate and `l1_coeff`
   schedules continue where they stopped.
3. **Save Version** → **Save & Run All (Commit)** again. Training continues from the saved step,
   and the earlier lines of `log.jsonl` are copied over so the plots show the whole run. Repeat
   until the log reaches `total_steps` and `sae_final.pt` appears in the output.

## 8. Per-layer notebooks (UCI HAR and PEMS-SF)

[notebooks/](notebooks/) holds one ready-made copy of `train_sae_vanilla_UCIHAR_layer2.ipynb` per captured layer:
`train_sae_<model>_<dataset>_layer<L>[_<tower>].ipynb`. Only the Run cell, its description, the size note of the
Config cell and (PEMS-SF) the validation share and the class wording differ. They are generated by
`../../make_sae_notebooks.py`, which also writes the matching Top-K notebooks; re-run it after editing the template.

| Model | UCI HAR blocks | PEMS-SF blocks | Notes |
|---|---|---|---|
| `vanilla` | 1, 3 (2 = the template) | 1, 2, 3 | `[CLS]` dropped |
| `gtn` | 1, 4, 8 × `step` / `channel` | 1, 4, 8 × `step` / `channel` | channel tower: one token per input channel (9 / 963) |
| `tst-sup` | 1, 2, 4 (`L4`) | 1, 2, 3 (`L3`) | |
| `tst-ft` | 1, 2, 4 (`L4`) | 0, 1 (`L1`: 0 = input of block 1) | |

PEMS-SF uses `val_frac=0.15` (40 of the 267 MI-train samples), because 5% would hold out only 13 samples for 7
classes. The Top-K notebook of the same layer uses the same value, so the two share the validation samples. The
Config cell of each notebook states its expected number of training rows, latents and epochs.

**Smaller dictionaries for the small arrays.** With `expansion=16` some arrays would have only 4–16 training rows
per latent, so latents could fit individual tokens instead of reusable patterns. These arrays use a lower
`expansion`, chosen for roughly 30 or more rows per latent (a rule of thumb). Every PEMS-SF time-step array then
has 1,024 latents. All layers of a model, dataset and tower share the value, as do the ReLU and Top-K notebooks of a
layer:

| Array | Training rows | `expansion` | `d_sae` | Rows per latent |
|---|---|---|---|---|
| vanilla PEMS-SF | 33k | 8 | 1,024 | 32 |
| tst-sup PEMS-SF | 33k | 4 | 1,024 | 32 |
| gtn PEMS-SF, step | 33k | 2 | 1,024 | 32 |
| gtn UCI HAR, channel | 63k | 4 | 2,048 | 31 |
| tst-ft PEMS-SF | 33k | 16 (unchanged) | 1,024 | 32 |
| gtn PEMS-SF, channel | 219k | 16 (unchanged) | 8,192 | 27 |
| all UCI HAR time-step arrays | 894k | 16 (unchanged) | 1,024–8,192 | 109–873 |

`total_steps` stays at 50,000, which is thousands of epochs for the 33k-row arrays. Compare training and validation
variance explained. `sae_best.pt` keeps the best validation state if the run overfits late. If the gap grows, lower
`total_steps` (step 4.3).

## 9. Next: what the latents encode

[signal_analysis/](signal_analysis/) names the signal properties of the trained SAEs' latents (pilot, then one
notebook per SAE: capture checks, encoding, properties, matched scores with null bars, pages, labels, checks and edit
tests). See [signal_analysis/KAGGLE_ANALYSIS_STEPS.md](signal_analysis/KAGGLE_ANALYSIS_STEPS.md). Attach this
notebook's output (`sae_out/`) to the analysis notebook of the same layer.
