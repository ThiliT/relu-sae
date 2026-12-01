# FordA SAEs with activations captured on the fly

For FordA there are no `{model}_FordA.h5` activation files. Each notebook in [notebooks_online/](notebooks_online/)
loads the trained model, freezes it, hooks one middle block, and keeps that block's MI-train activations in RAM for
the session. It then trains the centred ReLU SAE (v2 settings) and finishes with a splice test on TEST.

| Notebook | Model | Site (hooked block output) | d | Latents |
|---|---|---|---|---|
| `train_sae_online_vanilla_FordA_layer2_centred` | Vanilla (3 blocks) | block 2, `encoder.layers[1].hook_resid_post`, `[CLS]` dropped | 128 | 512 |
| `train_sae_online_tst-sup_FordA_layer1_centred` | TST supervised, "v1" (1 block) | block 1 output (no middle block); a control, 57% test acc | 64 | 512 |
| `train_sae_online_tst-ft_FordA_layer2_centred` | TST pretrained + fine-tuned, "v2" (3 blocks) | block 2, `transformer_encoder.layers[1]` | 128 | 512 |
| `train_sae_online_gtn_FordA_layer4_step_centred` | GTN (8 blocks per tower) | block 4 of the step tower, `encoder_list_1[3]` | 512 | 1,024 |

Every site has 3601 × 500 ≈ 1.8M token rows; 5% of the series (180) are held out for validation. TEST (1320 series) is
used only by the splice test.

## Files

| File | What it is |
|---|---|
| [online_acts.py](online_acts.py) | `OnlineSite` (frozen model, checks, in-memory capture, provenance record), `pick_vanilla_seed`, `splice_eval` (2 × 2, paired bootstrap) |
| [sae.py](sae.py) | unchanged training; now stores a `source` record in its checkpoints, and `smoke_test(..., shape=)` |
| [mi_io.py](mi_io.py) | copy of `E:/models/mi_capture/mi_io.py` 1.1 (FordA added). Edit the original; the generator copies it |
| [make_online_forda_notebooks.py](make_online_forda_notebooks.py) | writes the 4 notebooks (cells from "Final metrics" on come from the centred template) |
| [tests_online/dryrun_online_forda.py](tests_online/dryrun_online_forda.py) | local end-to-end test on synthetic FordA-shaped data |

## Running on Kaggle

1. **Code dataset:** upload `sae.py`, `mi_io.py` and `online_acts.py` from this folder as a new version of the code
   dataset. Each notebook takes the newest copy of each file that contains the new code, and lists the old copies it
   skipped (for example the `mi_io.py` 1.0 inside a capture notebook's output).
2. **Inputs per notebook:**
   * every notebook: `tst-datasets` (it contains `FordA/`) and the code dataset;
   * vanilla: the FordA Vanilla training output (`FordA-vanilla-transformer/`, or its zip), with seeds 0, 1 and 2. The
     seed with the median `last_epoch` test accuracy is used, and the table is printed;
   * GTN: the FordA GTN output (`best_train_loss_model.pt`, `best_model.pt`, `metrics.json`, `test_predictions.csv`)
     and `gtn-custom`. If Check 2a fails, attach the data copy GTN was trained on (`gtn-forda`) and set `DATA_DIR`;
   * tst-sup / tst-ft: the FordA TST output of the **v2** session (it holds `supervised/a2_full_train/L1_H8_D64_F256`
     and `pretrained/b3_finetune_full_train/L3_H16_D128_F256`) and `tst-custom-code`.
3. **GPU T4.** Run All once with `total_steps=2000` (Config cell) to check speed and metrics, then commit the full run.
4. **Order:** vanilla (pilot), tst-ft, gtn, tst-sup.

Every capture check must pass before training starts:
* **2 / 2a / 2b:** the model's predictions equal those saved during training.
* **5:** the model input equals the stored normalisation formula.
* **6:** the counts and shapes are right, and the class index to raw label (-1 / 1) map is consistent.
* **1:** the hook does not change the logits.
* **4:** the float16 values are finite and in range.

A failed check stops the notebook.

**Resuming:** set `resume_from` in the Config cell. The capture is repeated: the model is frozen and the batches are
the same, so the activations are identical, and the centring map must match the checkpoint's.

## Outputs (`/kaggle/working/sae_out/`)

`log.jsonl`, `ckpt.pt`, `sae_best.pt` and `sae_final.pt` are as before. The `.pt` files now also hold `source`: the
checkpoint sha256, hook, block, token positions, class map, checks, and the vanilla seed table. `site.json` holds the
same record. `splice.json` and `splice_per_sample.npz` hold the splice test.

## The splice test

With `center="both"`, each token of the block output splits exactly into three parts:
* `m_n`: the series' own mean over its tokens;
* `off_t`: a fixed positional offset;
* `x_c`: the deviation that the SAE models.

Each pass replaces the block output inside the frozen model on TEST. Vanilla `[CLS]` passes through unchanged, so the
SAE's effect reaches the readout only through block 3's attention into `[CLS]`.

| | latents on (deviations kept) | latents = 0 (deviations dropped) |
|---|---|---|
| **own series mean** | spliced = `sae.reconstruct(x)` | zero-latent = `m_n + off_t + b_dec/s` |
| **MI-train mean swapped in** | mean-swapped = `mbar + off_t + SAE(x_c)` | corner = `token_mean[t] + b_dec/s` (exact) |

Three more passes:
* **clean:** no replacement.
* **identity:** `m_n + off_t + x_c`. It must give the clean logits; this is a self-check.
* **per-position mean:** `token_mean[t]`, the literature's mean ablation.

What gets reported:
* **zero-latent − clean:** what the per-series means and offset alone leave unexplained. This is a result in its own
  right.
* **Primary score:** `(CE_zero − CE_spliced) / (CE_zero − CE_clean)`.
* **Necessity of the series means:** mean-swapped − spliced, and corner − zero-latent.
* **Secondary score:** per-position-mean, for comparison with the literature.

The per-series CEs of every pass are saved. A paired bootstrap (1000 draws, the same series for every pass) gives 95%
intervals. A ratio is reported only when its denominator's interval is above 0. Otherwise the result says, from the
raw CEs, that the latents at this site are not needed for the model's performance.

## Local test

```
python make_online_forda_notebooks.py
python tests_online/dryrun_online_forda.py --work_dir <empty folder>
```

The test trains tiny models with each project's own training code on synthetic FordA-shaped data. It checks that:
* the online capture equals the `.h5` capture of `mi_io.Capture`, byte for byte, for all 4 models;
* the median-seed rule picks the right seed;
* the validation split is by series;
* the `source` record reaches every checkpoint;
* the splice self-checks pass, and vanilla `[CLS]` is never changed;
* an uncentred SAE is refused;
* all 4 notebooks run end to end.

## Not done yet

* A random-init control from vanilla's `init.pt`.
* Top-K SAEs: `online_acts` can feed them unchanged.
* The `signal_analysis` notebooks for FordA: they read `.h5` files, so they will need `OnlineSite.capture(mi=1)`.
