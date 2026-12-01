# Trained SAEs: results summary (13 notebooks, 2026-11-30)

All results are from the notebook outputs in [Trained SAE notebooks/](Trained%20SAE%20notebooks/). Every notebook ran to
the end without errors. All runs used a T4 GPU. Metrics are on the validation series (held out by series).

**Not all of these are the same kind of SAE.** 7 are the centred v2 SAEs (`center="both"`, `pre_bias=True`).
The other 6 (all 4 GTN UCI HAR / PEMS-SF runs and both TST-supervised runs) are **old uncentred SAEs** from the
first template ("SAE training on one captured layer"), with 1,024-8,192 latents. Do not compare their variance
explained with the centred runs: theirs includes the easy per-sample-mean part.

Naming: `tst-v1` = TST supervised (`tst-sup`), `tst-v2` = TST pretrained + fine-tuned (`tst-ft`).

## 1. Centred v2 SAEs

| Site | d → latents | Rows (train) | Var. expl. centred / full | L0 | Tokens with no latent | Median token cos | Near-duplicates | Dead | kNN class acc. model / SAE |
|---|---|---|---|---|---|---|---|---|---|
| vanilla UCI HAR L2 | 128 → 512 | 894k | **0.859** / 0.981 | 17.6 | 34.2% | 0.874 | 92 (18%) | 0 | 0.967 / 0.883 |
| vanilla PEMS-SF L2 | 128 → 512 | 33k | **0.571** / 0.890 | 5.3 | 2.5% | 0.780 | 16 (3%) | 0 | 0.875 / 0.450 |
| tst-ft UCI HAR L2 | 64 → 512 | 894k | **0.699** / 0.883 | 9.2 | 40.3% | 0.826 | 62 (12%) | 0 | 0.938 / 0.913 |
| tst-ft PEMS-SF L1 (only block) | 64 → 512 | 33k | **0.784** / 0.891 | 4.0 | 10.3% | 0.914 | 219 (43%) | 6 | 0.375 / 0.250 |
| GTN FordA L4 step | 512 → 1,024 | 1.71M | **0.981** / 0.991 | 26.9 | 0.5% | 0.996 | 996 (97%) | 0 | 0.578 / 0.656 |
| tst-sup FordA L1 (only block) | 64 → 512 | 1.71M | **0.820** / 0.838 | 18.5 | 0.2% | 0.976 | 419 (82%) | 0 | 0.461 / 0.539 |
| tst-ft FordA L2 | 128 → 512 | 1.71M | **0.821** / 0.921 | 19.5 | 0.1% | 0.947 | 149 (29%) | 0 | 0.639 / 0.783 |

All runs: 50,000 steps, synthetic-recovery test 256/256, rescale check passed. The best checkpoint was the last step
in all runs except tst-ft PEMS-SF (step 40,000).

What these show:

* **Reconstruction.** Only vanilla UCI HAR and GTN FordA reach 0.85 or more on the centred input. Both PEMS-SF SAEs are
  weak (0.57 and 0.78), with very low L0 (4-5). PEMS-SF has only 267 series (33k rows, about 64 rows per latent), so
  the L1 penalty probably wins over reconstruction there. tst-ft UCI HAR is also below 0.8.
* **Near-duplicates.** Centring fixed them for vanilla PEMS-SF (3%), tst-ft UCI HAR (12%) and vanilla UCI HAR (18%).
  It did not fix them for GTN FordA (97%), tst-sup FordA (82%) or tst-ft PEMS-SF (43%). GTN FordA reconstructs 98% of
  the centred variance with almost all latents duplicated, so the centred activations there are probably very
  low-rank.
* **Silent tokens.** On UCI HAR, 34% (vanilla) and 40% (tst-ft) of tokens have no active latent. These tokens are
  rebuilt only from the sample mean, the positional offset and `b_dec`.
* **kNN class accuracy.** The SAE scores below the model on UCI HAR and PEMS-SF, as expected after centring. On all 3
  FordA sites the SAE scores higher than the raw activations. Even so, the raw activations at the GTN and tst-sup
  sites are close to chance (0.58 and 0.46).

## 2. FordA splice test (TEST, 1,320 series, 1,000 paired bootstrap draws)

All self-checks passed in all 3 runs (clean = pass A, exact decomposition, spliced = `sae.reconstruct`, corner).
All 6 capture checks passed: the recomputed test accuracy matched the saved accuracy exactly (GTN 82.05%,
tst-sup 57.05%, tst-ft 88.79%), and the hooks left the logits unchanged (max diff 0.0).

| Pass | tst-ft L2: CE / acc | tst-sup L1: CE / acc | GTN L4 step: CE / acc |
|---|---|---|---|
| clean | 0.865 / 88.8% | 2.646 / 57.0% | 0.748 / 82.05% |
| spliced (SAE) | 1.269 / 79.8% | 1.871 / 55.2% | 0.748 / 82.05% |
| zero-latent | 2.985 / 51.6% | 1.062 / 51.7% | 0.748 / 82.05% |
| mean-swapped | 1.232 / 78.9% | 1.789 / 54.5% | 0.748 / 82.05% |
| corner | 3.070 / 51.6% | 0.898 / 48.4% | 0.748 / 82.05% |
| per-position mean | 3.140 / 51.6% | 0.725 / 48.4% | 0.748 / 82.05% |
| KL(clean ‖ spliced) | 0.596 | 0.101 | 0.00000 |
| **Primary score** | **0.81 [0.75, 0.87]** | n/a | n/a |

* **tst-ft L2 (the main result).** With all latents at 0, the model drops to chance (CE +2.12 nats). So the
  token-level deviations carry what the model uses at this block. The SAE recovers 81% of that gap (secondary score
  0.82). However, the spliced model still loses 9 accuracy points (88.8% → 79.8%), and KL 0.60 is large. The
  per-sample means are not needed when latents are on (−0.036 [−0.091, 0.017]). They are slightly needed when latents
  are off (+0.086 [0.019, 0.146]).
* **tst-sup L1 (control).** The clean model is overconfident and near chance (CE 2.65 at 57%). Every ablation
  *lowers* CE, because it pushes predictions toward 50/50, so the CE-based scores are undefined. Accuracy tells a
  different story: 57.0% clean, 55.2% spliced, 51.7% zero-latent, 48.4% mean-ablated. So the latents carry the
  little signal this model has. The printed conclusion text is also wrong for this case. It says "the 95% interval
  reaches 0", but the interval is [−1.80, −1.38]. `online_acts._conclusions` handles only the cases gap > 0 and
  "reaches 0". It does not handle a gap that is significantly below 0.
* **GTN L4 step tower.** All 7 passes give *exactly* the same CE (0.7481) and accuracy, and KL is 0.00000. This
  includes replacing the whole tower output with per-position means. The replace hook is correct: `forward` loops
  over `encoder_list_1`, and the hook returns the `(x, score)` tuple. So the step tower has no effect at all on the
  output. The most likely cause is that **the gate is saturated at (0, 1)**: the gate input is 512 × 500 + 512 values
  wide, so a large logit gap can make the softmax exactly 0 in float32. The near-chance kNN accuracy at this site
  (0.58) fits this explanation. Check `gate` (the last output of `forward`) on TEST. If it is saturated, the FordA
  GTN SAE should be trained on the **channel tower**.

## 3. Old uncentred SAEs (first template)

| Site | d → latents | Steps | Var. expl. | L0 | Median token cos | Near-duplicates | Dead | kNN model / SAE |
|---|---|---|---|---|---|---|---|---|
| GTN UCI HAR L4 channel | 512 → 2,048 | 50k | 0.919 | 83.4 | 0.987 | 2,021 (99%) | 25 (1.2%) | 0.728 / 0.761 |
| GTN UCI HAR L4 step | 512 → 8,192 | 50k | 0.918 | 16.7 | 0.993 | 6,712 (82%) | 725 (8.9%) | 0.698 / 0.742 |
| GTN PEMS-SF L4 channel | 512 → 1,024 | 100k | 0.871 | 29.5 | 0.999 | 315 (31%) | **435 (42.5%)** | 0.500 / 0.450 |
| GTN PEMS-SF L4 step | 512 → 1,024 | 50k | 0.968 | 17.9 | 0.996 | 1,006 (98%) | 8 (0.8%) | 0.500 / 0.675 |
| tst-sup UCI HAR L2 | 64 → 1,024 | 50k | 0.853 | 16.8 | 0.956 | 848 (83%) | 0 | 0.954 / 0.932 |
| tst-sup PEMS-SF L2 | 256 → 1,024 | **15k** | 0.816 | 44.1 | 0.912 | 19 (2%) | 0 | 0.375 / 0.275 |

These show the problem that led to v2: very many near-duplicates (82-99% at 4 of the 6 sites). GTN PEMS-SF channel
also has 42% dead latents, and tst-sup PEMS-SF ran only 15k steps. The centred versions of these sites are in
[notebooks_centred/](notebooks_centred/) but are not among the uploaded runs.

## 4. Training health of the 10 SAEs in notebooks/

This section covers the 10 trained notebooks in [notebooks/](notebooks/). All 10 are uncentred SAEs. 6 of them are
byte-identical to notebooks in section 3. It asks only whether training worked. It does not ask whether the latents
are interpretable; see the duplicate counts in section 3 for that.

**Pass bar:**
* validation variance explained ≥ 0.8.
* L0 (mean active latents per token) between 5 and 50.
* dead latents (never fire on validation) < 10%.
* converged: validation variance explained changes by < 0.01 over the last 20% of steps.
* no overfitting: training minus validation variance explained < 0.03. The training value comes from the last
  logged batch of 4,096 rows, so it is noisy by about ±0.01.

All 10 completed their planned steps without errors. All passed the synthetic-recovery test (256/256) and the rescale
check (max diff ≤ 1.1e-5). Values are for `sae_final.pt`, from each notebook's "Final metrics" cell.

| SAE (notebook) | Latents | Steps | Val VE | L0 | Dead | ΔVE last 20% | Train − val VE | Verdict |
|---|---|---|---|---|---|---|---|---|
| Vanilla PEMS-SF L2 (new) | 1,024 | **15k** | 0.837 | 25.3 | 0% | −0.005 (peak at 5k) | **0.077** | ⚠️ passes the bar, but overfits |
| TST-ft (v2) UCI HAR L2 (new) | 1,024 | 50k | 0.889 | 16.1 | 0% | 0.000 | 0.006 | ✅ trained well |
| GTN PEMS-SF L4 channel (new) | 1,024 | 100k | 0.871 | 29.5 | **42.5%** | +0.010 | 0.000 | ❌ too many dead latents |
| TST-sup (v1) PEMS-SF L2 (new) | 1,024 | **15k** | 0.816 | 44.1 | 0% | −0.003 | **0.076** | ⚠️ passes the bar, but overfits |
| TST-ft (v2) PEMS-SF L1 (new) | 1,024 | 50k | 0.835 | 7.6 | 2.3% | −0.001 (peak at 30k) | **0.043** | ⚠️ passes the bar, mild overfit |
| GTN UCI HAR L4 channel (new) | 2,048 | 50k | 0.919 | **83.4** | 1.2% | −0.002 | 0.000 | ❌ L0 too high |
| Vanilla UCI HAR L2 (new) | 2,048 | 50k | 0.903 | 42.9 | 0.2% | +0.001 | 0.010 | ✅ trained well |
| GTN PEMS-SF L4 step | 1,024 | 50k | 0.968 | 17.9 | 0.8% | +0.001 | 0.003 | ✅ trained well |
| GTN UCI HAR L4 step | 8,192 | 50k | 0.918 | 16.7 | 8.9% | 0.000 | 0.001 | ✅ trained well (dead close to the limit) |
| TST-sup (v1) UCI HAR L2 | 1,024 | 50k | 0.853 | 16.8 | 0% | +0.001 | 0.004 | ✅ trained well |

**Totals:** 5 trained well, 3 pass the bar but overfit, 2 fail.

* **Overfitting on PEMS-SF.** The 3 overfitting SAEs are all PEMS-SF sites trained on only 227 series. Validation
  variance explained peaked early (5k-30k steps) and then fell. The fix is fewer steps or fewer latents. GTN PEMS-SF
  channel does not overfit: its 963 tokens per series give 219k training rows.
* **Two SAEs have a different best checkpoint.** For these, the notebook's diagnostic SUMMARY reports the best
  checkpoint (`sae_best.pt`):
  * Vanilla PEMS-SF L2: best at step 10k, with VE 0.841, L0 32.2.
  * TST-ft PEMS-SF L1: best at step 20k, with VE 0.835, L0 11.9, 1.4% dead.
  Both checkpoints pass the same bar.
* **Corrections to the earlier "all 10 good" table.** GTN PEMS-SF L4 channel is listed there as 0.877 / L0 39 /
  50% dead. Its notebook shows 0.871 / 29.5 / 42.5%. Either way, it fails the dead-latent target. GTN UCI HAR L4
  channel (L0 83) fails the L0 target. That table passed both anyway.

## 5. What is missing or to do next

1. **Vanilla FordA** (planned as the pilot) is not in the folder.
2. **Centred re-runs** of the 4 GTN sites and the 2 tst-sup sites from `notebooks_centred/`.
3. **GTN FordA:** check the gate. If the step tower is ignored, move the SAE to the channel tower.
4. **PEMS-SF centred SAEs:** lower the L1 coefficient or use fewer latents. Variance explained is 0.57-0.78 with
   L0 4-5.
5. **tst-ft FordA:** this is the most usable site (primary score 0.81). It needs a better dictionary before analysis,
   because it loses 9 accuracy points when spliced. Try a larger L0 or Top-K.
6. Fix the conclusion text of `_conclusions` for a gap significantly below 0. For overconfident models, also report
   the accuracy gaps.
