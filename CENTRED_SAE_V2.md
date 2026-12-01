# Centred ReLU SAEs (v2): what changed and how to run them

## Why

The first ReLU SAEs gave almost no usable signal labels. In the three analysed sites:

| | Vanilla UCI HAR L2 | Vanilla PEMS-SF L2 | GTN UCI HAR L4 channel |
|---|---|---|---|
| near-duplicate latents (decoder cosine > 0.9) | 85% | 28% | 99% |
| token-level / sample-level latents | 2 / 1,886 | 875 / 63 | 1,293 / 730 |
| what most labels followed | gravity direction (whole window) | time of day / day of week | a channel's mean level |
| best SAE latent vs model neurons / random directions | no better | no better | no better |

At those layers the activations are dominated by two parts that carry no token-level signal: **each sample's own
mean over its tokens** (activity, orientation, how busy the day was) and **the mean of each token index across
samples** (positional encoding and time of day, or channel identity in the GTN channel tower). A ReLU+L1 SAE
minimises squared error, so it spent its latents rebuilding those parts. With 2,048-8,192 latents for only a few
thousand windows, it also split them into many near-copies. The time-local signal was left in the 10-15% the SAE did
not explain. The neurons and random directions show the information is in the layer, but no SAE latent was cleaner
than them.

## What changed

**Training (`sae.py`, backward compatible: defaults reproduce the old runs exactly)**

* `Config.center = "none" | "window" | "token" | "both"`. With `"both"` (double centring), the SAE sees
  `x_c[n,t] = x[n,t] - mean_t x[n] - mu[t] + mean_t mu[t]`, where `mu[t]` is the MI-train mean of token index `t`,
  fitted on the SAE's training samples only. The map (`sae.Centering`) is saved in `sae_final.pt` / `sae_best.pt`
  and `ckpt.pt`.
* `Config.pre_bias = True` encodes `(x - b_dec)` with `b_dec` started at the data mean. Final checkpoints store the
  equivalent plain form (`b_enc - b_dec @ W_enc`), so every reader of `W_enc` / `b_enc` keeps working.
* `sae.encode(sae, x, scale)` on whole raw samples `[n, T, d]` applies the centring first. On rows `[m, d]` it
  expects rows that already are the SAE input (what `ActivationData.read` returns).
* `sae.reconstruct` gives the full reconstruction (removed part + SAE part). `ActivationData.read_raw` gives
  uncentred samples. `sae.near_duplicates` counts near-copies.
* Validation logs `val_var_explained` (of the SAE input) and `val_var_explained_full` (of the uncentred
  activations, counting the removed part as kept exactly).
* New test: `sae.test_centering()`. The rescale test covers the pre-encoder bias and its folding, and the smoke test
  checks the centred reading paths.

**Training notebooks (`notebooks_centred/train_sae_<site>_centred.ipynb`, 29, from `make_centred_train_notebooks.py`)**

* `center="both"`, `pre_bias=True`.
* A smaller dictionary: **512 latents** for every site, **1,024** for the GTN UCI HAR step tower (it was
  1,024-8,192).
* The diagnostic plots say they show the SAE's (centred) input. The latent-space map pools the *raw*
  activations, because centred ones average to zero over a sample. A lower SAE kNN class accuracy is now expected,
  because the per-sample mean is removed by design.

**Analysis (`signal_analysis/`)**

* Centring is applied in every step: Step 1 variance explained, Step 4 encoding, the neuron / random-direction
  baselines (same centred space), Step 12 edits, the ablation (the latent's value comes from the centred
  activations, and only its decoder contribution is removed) and the layer-0 decomposition. An SAE that centres
  refuses row input, so nothing can silently skip the centring.
* `step1_scope(center=...)` keeps one kind of SAE, so the old and the new SAE of a site can be attached together. If
  two SAEs of the same kind fit, Step 1 stops and asks.
* New `sae_discover.py`:
  * `triggered_average` / `triggered_table`: the raw signal where a latent fires against matched moments where it
    is off (same class, same position or channel, another unit). It works without a property list. Use it to name
    patterns the list misses, then add them with `add_property`.
  * `latent_families`: near-copies grouped. A family takes the label of its best-scoring labelled member.
  * `family_ablation`: whole families switched off at once, plus `ablation_effect` accepting lists of latents.
* Analysis notebooks (`signal_analysis/notebooks_centred/analyze_<site>_centred.ipynb`, 29, from
  `make_centred_analysis_notebooks.py`): `SAE_CENTER = 'both'`, a bottom-up section after Step 9, a families section
  after Step 12, and outputs under `/kaggle/working/analysis_centred/`.

## Standard time-series properties and plain labels

The centred analysis notebooks set `PROPERTY_SET = 'standard'`, so Step 6 measures the well-known properties of a time
series under their usual names (module `signal_analysis/sae_standard.py`). The first property set
(`'classic'`) is still the default everywhere else.

| Category | Properties (windows) |
|---|---|
| level | Value (point), Level / mean (short, medium, whole), Local peak / trough (short, medium) |
| amplitude | Amplitude = standard deviation (short, medium, long, whole), Peak-to-peak amplitude (medium, whole), Amplitude envelope = \|Hilbert\| (point) |
| trend | Rate of change (point), Trend slope and Trend strength R² (medium, long, whole), Curvature (medium, whole) |
| sharp transition | Level shift / step change, Steepest change, Spike / outlier, Variance change (short or medium, whole) |
| frequency | Dominant frequency, Spectral centroid, Band power per band, Spectral entropy (UCI HAR long, PEMS-SF spec, whole), Zero-crossing rate (medium, long, whole) |
| phase | Phase of the dominant oscillation (point; label says peak / falling / trough / rising) |
| phase shift | Lag of gyro_norm vs acc_norm (UCI HAR), of a sensor cluster vs occ_mean or of a channel vs its average day (PEMS-SF) |
| seasonality / periodicity | Periodicity strength = autocorrelation peak (long / spec, whole); Seasonality strength and Deviation from the seasonal pattern (gait cycle on UCI HAR, average day on PEMS-SF); Seasonal amplitude (PEMS-SF) |
| noise / smoothness | Roughness = std of differences (short, medium, whole), Lag-1 autocorrelation (medium, long, whole) |
| distribution shape | Skewness, Kurtosis (medium, whole) |
| complexity | Permutation entropy (medium, long, whole) |
| coupling | Cross-axis correlation of body_acc x/y/z (UCI HAR: medium, long, whole) |

The windows are the same as before. UCI HAR: short 9 steps = 0.18 s, medium 33 = 0.66 s, long 65 = 1.30 s.
PEMS-SF: short 7 ≈ 1.2 h, medium 19 ≈ 3.2 h, long 37 ≈ 6.2 h, spec 73 ≈ 12 h. Both also have point and whole.
The GTN step tower also has the past-only windows of 9 and 33 steps. Step 2 lists the properties of every window,
and Step 6 shows the full catalogue: definition, windows with lengths, and the words for high and low values.

Every table (Step 7 scores, Step 10 labels, the final label table) has a **`label`** column in plain words, plus
`property`, `category`, `window` and `window_span`. Some examples:

* *Rising trend - Trend (slope) of acc_norm, medium window (33 steps = 0.66 s)*
* *Sharp upward transition (step up) - Level shift (step change) of occ_mean, medium window (19 steps = ~3.2 h)*
* *Strong 3-8 Hz oscillation - Band power 3-8 Hz of body_acc_x, long window (65 steps = 1.30 s)*
* *Oscillation rising through the mean (phase 252-288 deg) - Phase of the dominant oscillation of body_acc_x, at the token*

The direction (high / low) comes from the matched AUROC on the token path, or from the Spearman sign on the sample
path. When neither is decisive, the label names the preferred value range. A latent below its bar is shown as
*unclear (closest: ...)*, so it is never presented as a label. The scoring, bars and checks of Steps 7-12 are
unchanged.

## How to run on Kaggle

1. **Update the code dataset.** Upload a new version with the updated `sae.py`, `sae_props.py`, `sae_scoring.py`,
   `sae_analysis.py`, `sae_pages.py`, `sae_edits.py` and the new `sae_discover.py` and `sae_standard.py`. Both kinds
   of notebooks stop with a clear message if they get the old files.
2. **Train.** Run `train_sae_<site>_centred.ipynb` with the same inputs as before (the capture output and the code).
   Check the final metrics: near-duplicates should now be a small share, not 28-99%. `val_var_explained` (centred)
   is usually lower than before, because the easy part is no longer counted.
3. **Analyse.** Run `analyze_<site>_centred.ipynb` with the capture output, the code dataset, the centred training
   output and the pilot's `frozen_settings.json` (the existing one is fine: the rules don't depend on the SAE).
   Step 12, the ablation and the family ablation also need the model run, as before.

**Suggested first sites**

* `vanilla_UCIHAR_layer1` and `vanilla_UCIHAR_layer2`: the earlier layer is less mixed by attention.
* `gtn_UCIHAR_layer4_step`: the step tower is where time-local features can exist.
* `vanilla_PEMS-SF_layer2`: the token mean removes the time-of-day "phase" latents.
* `tst-ft_PEMS-SF_layer0`: a sanity check. The block input is affine in the input, so its latents have to be
  signal latents.

## What centring does not do

Sample-level information (activity, orientation, how busy a day was) is not in these latents by construction. The
first SAEs and their labels (mostly gravity direction on UCI HAR, Mondays on PEMS-SF) remain the record of that part.
If a centred SAE at an earlier layer still finds nothing time-local, then "the model classifies from coarse
per-window statistics" is the finding.

## Tests (local, no Kaggle)

```
python signal_analysis/tests/make_fixture.py --out <fx> --small
python signal_analysis/tests/test_pipeline.py --fx <fx>          # the original checks (uncentred SAEs)
python signal_analysis/tests/test_centering.py --fx <fx>         # trains a centred SAE on the fixture; 17 checks
python signal_analysis/tests/test_standard.py --fx <fx>          # standard properties: known signals + labels; 21 checks
python signal_analysis/tests/run_notebooks.py --fx <fx> --centred --sites pilot vanilla_UCIHAR_layer2
```

`test_centering.py` checks the following:

* On the fixture, the planted token-level latents are found (decoder cosine 1.00).
* The planted sample-level and position-only latents are gone (cosine ≈ 0.02).
* Encoding equals the training rows exactly.
* Ablation removes exactly the decoder contribution.
* The layer-0 decomposition still reproduces the pre-activations.
