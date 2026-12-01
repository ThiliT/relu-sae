*SAE signal-property analysis · results report*

# What the layer-2 SAE of the vanilla UCI HAR transformer encodes

A sparse autoencoder (SAE) with 2,048 ReLU latents was trained on the middle layer of a 3-block transformer that classifies 2.56-second windows of smartphone motion data into six activities. This report explains what its latents respond to, using the full analysis run (Steps 1 to 12) on Kaggle.

| Item | Value |
| --- | --- |
| Model | Vanilla transformer, 3 blocks, d_model 128, 399,878 parameters |
| Layer analysed | Output of block 2 of 3 (`encoder.layers.1.hook_resid_post`) |
| SAE | ReLU, 2,048 latents (16×), `sae_final.pt` |
| Data | UCI HAR: 10,299 windows of 128 steps at 50 Hz, 9 sensor channels, 30 subjects |
| Settings | Version 1.2, frozen by the pilot, 200 null runs, 1,000 bootstrap resamples |
| Run time | 15 min on a Kaggle T4 GPU |

## Summary

- **The SAE reconstructs the layer well, but its dictionary is very redundant.** It explains 90.3% of the activation variance with about 43 active latents per token, and only 0.2% of latents are dead. However, 1,750 of the 2,048 latents (85%) have a near-copy: another latent whose decoder direction has cosine similarity above 0.9.
- **Almost every latent is a per-window, per-activity detector, not a detector of a moment in the signal.** 2,046 of 2,048 latents hold nearly the same value through a whole 2.56 s window (ICC above 0.6; median ICC 0.91). Half of all latents put at least 98% of their activity into a single activity class. Only 2 latents vary within the window enough to count as token-level.
- **Within an activity, the latents mostly track how the phone is tilted.** Of the 199 sample-level latents analysed, 38 relate to a measured property beyond the shuffle bar. For 29 of them, the property is the direction of gravity in the phone (roll or pitch); for the other 9, it is the average rotation rate (6), the gravity level on one axis (2) or the size of the rotation swings (1). All 38 relationships repeat, with the same sign, on 9 subjects the analysis had not seen.
- **No time-local signal feature was found.** The one token-level latent analysed (578, walking downstairs) visibly rises and falls with the steps, but its best property, MI 0.0686 bits, sits just below its bar of 0.0690. The new gait-cycle properties (`cycle_dev`, `lag_vs_acc`) scored near zero for it. By contrast, 8 of 64 model neurons and random directions do clear that bar, so time-local information is present in the layer, but the SAE has not given it its own latents.
- **Switching off any single latent changes almost nothing.** Removing each of the 199 sample-level latents from the model changed the logits by at most 0.004 on average, with no changed predictions on 512 training windows.
- **Two problems in the run affect the label table.** The confidence column was not updated after the held-out check (fixed in the code; this report shows the corrected values: 26 clear, 7 partial, 5 unclear, all pending the manual plot review). One gravity periodicity property is probably degenerate and may set the token-level bar. Details are in section 11.

## 1. What was analysed

The classifier reads a window of 128 time steps (2.56 s at 50 Hz) from 9 sensor channels: body acceleration (x, y, z), body rotation rate from the gyroscope (x, y, z) and total acceleration (x, y, z). A [CLS] token is added in front, so each layer holds 129 vectors of 128 numbers. The [CLS] position is dropped in this analysis, so token *p* is time step *p* of the window.

The activations were captured at the output of block 2 of 3. The SAE was trained on these activations and maps each 128-number vector to 2,048 non-negative latent values, most of them zero.

### Splits

The analysis uses the same subject split as the classifier. Labels are built on one split and checked on the other, so a label has to hold for people the analysis never looked at.

| Split | Windows | Subjects | Subject ids | Classifier accuracy |
| --- | ---: | ---: | --- | --- |
| Labeling (MI-train) | 7,352 | 21 | 1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30 | 99.97% |
| Checking (MI-test) | 2,947 | 9 | 2, 4, 9, 10, 12, 13, 18, 20, 24 | 89.72% |

The classifier is close to perfect on the subjects it was trained on and 89.7% accurate on new subjects. On new subjects, sitting is the weakest class (76.8%), then walking upstairs (83.2%); laying is 100%. Consecutive windows overlap by 50%. The analysis rebuilt 600 continuous recordings ("chains") in the labeling split and 257 in the checking split from these overlaps, and never takes two examples from the same chain.

## 2. How the analysis works

The goal is to give each latent a plain-language label in terms of the signal, such as "rises when the acceleration peaks", and to test that label against chance, against confounds and on new subjects. The run follows 12 steps.

1. **Scope.** Read the captured activations, confirm the capture is faithful, pick the SAE and recompute its quality.
2. **Windows and channels.** Describe the signal around each token over 4 window lengths: a single step, short (9 steps, 0.18 s), medium (33 steps, 0.66 s), long (65 steps, 1.30 s), plus the whole window (128 steps) for sample-level properties. Five channels are used: acceleration magnitude, rotation-rate magnitude, raw body acceleration x, raw body rotation x, and gravity x.
3. **Rules.** Fix every threshold before seeing results. A pilot run on 20 latents set them, and they were then frozen.
4. **Encode.** Run every token through the SAE: 941,056 labeling tokens and 377,216 checking tokens.
5. **Sort the latents.** Measure how often each latent fires, in which activity, at which positions, and how constant it is within a window (ICC). Pick 200 latents for the first round.
6. **Measure signal properties** on the raw sensor data: 177 token-level and 87 whole-window properties.
7. **Score** every first-round latent against every property and compare with a null distribution (the "bar").
8. **Overview plots** across latents.
9. **One page per latent** with examples and score charts, saved for manual review.
10. **Draft labels** from the scores; a person then confirms them from the pages.
11. **Rule out traps** (class, subject, position, window edges, correlated properties) and repeat the test on held-out subjects.
12. **Causal tests:** edit the input along the labeled property and check that the latent responds; also switch each latent off and measure the change in the model's output.

### Two kinds of latent, two kinds of test

**Token-level latents** change within a window. For these, the score compares tokens where the latent is on with matched tokens where it is off, either in the same window ("within" matching) or at the same position in a window of the same activity ("cross" matching). Properties are converted to ranks within each window first. The score is mutual information (MI) on 10 equal-size bins. The bar is the 95th percentile of the best MI over all properties in 200 shuffled runs.

**Sample-level latents** hold nearly the same value for the whole window. For these, each window becomes one data point: the latent's mean pre-activation against a whole-window property, both ranked within the activity class. This removes the trivial "fires for laying" effect and asks what the latent tracks *among* windows of the same activity. A latent clears the bar when both its MI and its Spearman correlation beat the 95th percentile of shuffled runs.

## 3. Data and SAE checks

> **All passed:** All 7 capture checks passed. The hooks do not change the model output (difference 0.0). The stored model reproduces its saved predictions with 0 mismatches. The float16 storage error is about 2×10^-4 and flips no prediction. The input normalization formula matches. Counts, labels and splits match the dataset. In Step 12 the model was re-run and reproduced the stored activations to a relative error of 2.1×10^-4.

| SAE measure | Value | Meaning |
| --- | --- | --- |
| Variance explained (validation) | 0.9033 | recomputed on the exact validation windows of training; matches the training log (0.9033) |
| Active latents per token (L0) | 42.9 validation, 42.6 labeling, 40.1 checking | about 2% of the 2,048 latents |
| Dead latents | 0.24% (5) on validation; 0 on the labeling split | a dead latent never fires |
| Near-duplicate latents | 1,750 of 2,048 (85%) | decoder cosine above 0.9 with at least one other latent |

The near-duplicate count is unusually high. It means most latents come in groups that write almost the same direction into the model. This matters for the ablation result in section 10: removing one latent leaves its near-copies in place.

## 4. The 2,048 latents (Step 5)

**Latent categories** (Number of latents in each category, all 2,048 latents, labeling split)

| Category | Latents |
| --- | ---: |
| Sample-level | 1,886 |
| Too rare | 160 |
| Token-level | 2 |
| Dead / dense | 0 |

Categories are assigned in a fixed order. A latent is **too rare** if it fires in fewer than 10 of the 21 labeling subjects; these 160 latents fire in a median of 7 subjects, so they are specific to a few people, mostly in the laying (73) and sitting (69) classes. Of the rest, a latent is **sample-level** if its ICC is above 0.6, meaning more than 60% of its variance is between windows rather than within them. Only 2 latents (578 and 1503) are below that line. No latent is dense (the most frequent fires in 8.1% of tokens) and none prefers particular positions.

![Three histograms: firing rate, ICC and position entropy of all latents](report_vanilla_UCIHAR_layer2_files/overview_01.png)

*Figure: Left: firing rate per latent on a log scale, coloured by category; the dotted line is the 20% dense limit. Middle: ICC, the share of a latent's variance that lies between windows; 2,046 latents are above the 0.6 line. Right: how evenly a latent's on-tokens spread over the 128 positions (1 = perfectly even); all latents are far above the 0.7 limit, so none is tied to a position.*

**Main activity of each latent** (Activity in which a latent fires most, relative to how common that activity is; all 2,048 latents)

| Category | Latents |
| --- | ---: |
| Sitting | 511 |
| Laying | 400 |
| Standing | 332 |
| Downstairs | 318 |
| Walking | 256 |
| Upstairs | 231 |

Latents are strongly tied to one activity. "Class purity" is the share of a latent's on-tokens that fall in its main activity. The median purity is 98.5%; 82% of latents exceed 90% and 45% exceed 99%. The static activities (sitting, laying, standing) account for 61% of latents, although they are 55% of the windows.

### First round: which 200 latents were analysed

The first round takes 70 latents with the highest class enrichment, 70 of the most frequent and 60 at random. This produced a skewed set, which is worth knowing when reading the results:

| Selected as | Latents | Main activity |
| --- | ---: | --- |
| High enrichment | 70 | all 70 walking downstairs |
| Most frequent | 70 | 39 standing, 31 sitting |
| Random | 60 | 14 standing, 13 laying, 12 walking, 9 downstairs, 7 sitting, 5 upstairs |
| Total | 200 | 78 downstairs, 53 standing, 38 sitting, 13 laying, 12 walking, 5 upstairs; 199 sample-level, 1 token-level |

The enrichment ranking favours walking downstairs because it is the smallest class (13.4% of windows), so a latent that fires only in that class reaches the highest possible enrichment (7.5×, against 5.2× for laying). Walking and walking upstairs are therefore under-represented. The second token-level latent, 1503, was not selected.

![Heatmap of class enrichment for 200 latents across 6 activities](report_vanilla_UCIHAR_layer2_files/overview_08.png)

*Figure: Class enrichment of the 200 first-round latents (rows) in each activity (columns), on a log_2 scale: red = fires more than the activity's share of windows, blue = less. Almost every row has one red cell, so almost every latent belongs to one activity.*

## 5. Signal properties measured (Step 6)

177 token-level properties were measured on the raw sensor data (162 ranked and 15 helper properties), plus 87 whole-window properties. Each property is a feature on a channel and a window, written `feature[channel,window]`; for example `slope[acc_norm,medium]` is the slope of the acceleration magnitude over the 33 steps around the token. Each property is tagged with the signal feature it measures:

| Signal feature | Token-level properties | Examples |
| --- | ---: | --- |
| amplitude | 25 | p2p, spread |
| trend | 25 | curvature, line_r2, slope |
| level | 20 | level, value |
| sharp transition | 20 | deriv, spike, step |
| frequency | 20 | band_1.5-3Hz, band_3-8Hz, band_8-20Hz, dom_freq |
| roughness | 15 | roughness |
| periodicity | 10 | acf_peak, spec_entropy |
| orientation | 6 | dom_axis, grav_pitch, grav_roll |
| axis coupling | 6 | axis_corr_xy, axis_corr_xz, axis_corr_yz |
| shape | 5 | peak_pos |
| phase | 5 | phase |
| seasonality | 4 | cycle_dev |
| phase shift | 1 | lag_vs_acc |

Settings version 1.2 added two gait-cycle properties for UCI HAR, and this run is their first use on real data. `cycle_dev` is how far the signal at a token sits from the window's own typical step cycle (seasonality), measured on the four movement channels. `lag_vs_acc` is how many steps the rotation pattern runs behind the acceleration pattern (phase shift). Whole-window versions were added too (`cycle_strength`, `lag_vs_acc`).

Gravity orientation is measured as two angles of the gravity vector in the phone's frame: `grav_roll` (rotation about the phone's x axis, from −π to π) and `grav_pitch` (tilt of the x axis). Because the phone is worn at the waist, these mostly reflect body posture and how the phone sits on the body.

![Grid of 60 histograms of signal properties](report_vanilla_UCIHAR_layer2_files/overview_03.png)

*Figure: Distribution of the first 60 token-level properties on the labeling split. Many have a tall bar at 0: in the static activities the dynamic signals are almost flat. The new `cycle_dev` panels are centred on 0 with long tails, as intended.*

![Correlation matrix of all signal properties](report_vanilla_UCIHAR_layer2_files/overview_04.png)

*Figure: Spearman correlation between all ranked properties. Dark red or blue cells mark pairs that are hard to tell apart (for example the same feature in neighbouring windows), which is why the analysis reports a runner-up and a "tied" flag.*

## 6. Sample-level latents: 38 labels (Steps 7 and 10)

199 of the 200 first-round latents took the sample-level path. The shuffle bars were MI 0.0883 bits and |Spearman| 0.259. **38 latents cleared both.** All 38 have a 95% subject-bootstrap interval for Spearman that excludes zero; |Spearman| ranges from 0.26 to 0.52 (median 0.33).

**Best property of the 38 labeled latents** (Number of latents whose best whole-window property is each one)

| Category | Latents |
| --- | ---: |
| grav_roll[gravity,whole] | 25 |
| level[body_gyro_x,whole] | 6 |
| grav_pitch[gravity,whole] | 4 |
| level[grav_x,whole] | 2 |
| p2p[gyro_norm,whole] | 1 |

Gravity orientation dominates: 25 latents follow `grav_roll` and 4 `grav_pitch`. Six follow the mean rotation rate about the x axis (`level[body_gyro_x,whole]`), two the mean gravity on x and one the peak-to-peak rotation magnitude. Across all 199 sample-level latents, including the 161 below the bar, the top property was `grav_roll` for 146, so orientation is the main thing these latents vary with inside an activity.

By activity, the 38 labeled latents are 19 downstairs, 11 standing, 3 laying, 2 sitting, 2 upstairs and 1 walking. This partly reflects the first-round mix above.

### All 38 labeled latents

"Direction" says whether the latent is higher or lower when the property is higher, among windows of the same activity. "Confidence" is the corrected value (see section 11).

| Latent | Activity | Fires in | Best whole-window property | Direction | MI (bits) | Spearman [95% CI] | Runner-up | Tied | Held-out subjects | Confidence | Top subjects |
| ---: | --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| 1898 | Laying | 2.8% of tokens | grav_roll[gravity,whole] | lower | 0.395 | -0.52 [-0.60, -0.40] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 21:36%, 14:15%, 17:14% |
| 580 | Sitting | 2.9% of tokens | grav_roll[gravity,whole] | higher | 0.327 | +0.27 [+0.12, +0.43] | grav_pitch[gravity,whole] |  | pass | partial (pending plots) | 19:23%, 27:14%, 26:13% |
| 1652 | Standing | 2.8% of tokens | grav_roll[gravity,whole] | lower | 0.293 | -0.32 [-0.45, -0.20] | level[grav_x,whole] |  | pass | clear (pending plots) | 14:27%, 23:21%, 17:21% |
| 2008 | Downstairs | 0.9% of tokens | grav_roll[gravity,whole] | higher | 0.268 | +0.45 [+0.32, +0.55] | level[grav_x,whole] |  | pass | clear (pending plots) | 25:10%, 29:9%, 26:8% |
| 1837 | Downstairs | 0.4% of tokens | grav_roll[gravity,whole] | higher | 0.262 | +0.43 [+0.30, +0.52] | level[grav_x,whole] | yes | pass | unclear | 26:18%, 30:16%, 25:13% |
| 1589 | Laying | 4.1% of tokens | grav_roll[gravity,whole] | lower | 0.257 | -0.42 [-0.54, -0.28] | level[grav_x,whole] |  | pass | clear (pending plots) | 27:22%, 23:22%, 7:12% |
| 1721 | Downstairs | 0.6% of tokens | grav_pitch[gravity,whole] | higher | 0.253 | +0.49 [+0.38, +0.58] | grav_roll[gravity,whole] |  | pass | clear (pending plots) | 29:14%, 5:12%, 25:12% |
| 758 | Downstairs | 0.7% of tokens | grav_roll[gravity,whole] | higher | 0.247 | +0.40 [+0.31, +0.47] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 25:32%, 26:11%, 29:9% |
| 1571 | Standing | 7.2% of tokens | grav_roll[gravity,whole] | lower | 0.229 | -0.44 [-0.50, -0.36] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 27:12%, 16:8%, 23:7% |
| 265 | Standing | 6.9% of tokens | grav_roll[gravity,whole] | lower | 0.223 | -0.35 [-0.50, -0.20] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 21:16%, 27:13%, 17:9% |
| 1703 | Standing | 6.7% of tokens | grav_roll[gravity,whole] | lower | 0.214 | -0.36 [-0.44, -0.26] | level[grav_x,whole] |  | pass | clear (pending plots) | 27:12%, 17:8%, 16:8% |
| 141 | Standing | 6.7% of tokens | grav_roll[gravity,whole] | lower | 0.211 | -0.34 [-0.49, -0.18] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 21:17%, 27:13%, 17:10% |
| 1028 | Downstairs | 0.9% of tokens | grav_roll[gravity,whole] | higher | 0.202 | +0.35 [+0.26, +0.41] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 29:12%, 26:11%, 30:9% |
| 1221 | Standing | 6.7% of tokens | grav_roll[gravity,whole] | lower | 0.195 | -0.39 [-0.46, -0.30] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 27:12%, 16:9%, 14:8% |
| 1914 | Standing | 0.6% of tokens | grav_roll[gravity,whole] | higher | 0.180 | +0.31 [+0.22, +0.40] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 5:29%, 26:20%, 29:17% |
| 244 | Downstairs | 0.4% of tokens | level[body_gyro_x,whole] | higher | 0.178 | +0.35 [+0.32, +0.38] | grav_roll[gravity,whole] |  | pass | clear (pending plots) | 29:12%, 17:11%, 11:9% |
| 1079 | Downstairs | 0.6% of tokens | grav_pitch[gravity,whole] | higher | 0.177 | +0.40 [+0.30, +0.48] | level[grav_x,whole] |  | pass | clear (pending plots) | 26:11%, 23:11%, 5:10% |
| 1233 | Downstairs | 0.8% of tokens | grav_roll[gravity,whole] | higher | 0.177 | +0.33 [+0.22, +0.42] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 5:12%, 23:8%, 15:7% |
| 723 | Downstairs | 1.3% of tokens | grav_roll[gravity,whole] | higher | 0.176 | +0.31 [+0.22, +0.38] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 26:11%, 25:10%, 30:7% |
| 809 | Downstairs | 0.9% of tokens | grav_roll[gravity,whole] | higher | 0.173 | +0.32 [+0.17, +0.44] | level[grav_x,whole] |  | pass | clear (pending plots) | 29:10%, 11:9%, 5:8% |
| 13 | Standing | 7.2% of tokens | grav_roll[gravity,whole] | lower | 0.169 | -0.26 [-0.45, -0.11] | grav_pitch[gravity,whole] |  | pass | partial (pending plots) | 21:16%, 27:12%, 17:10% |
| 1178 | Standing | 6.9% of tokens | grav_roll[gravity,whole] | lower | 0.169 | -0.31 [-0.48, -0.15] | level[grav_x,whole] |  | pass | clear (pending plots) | 27:13%, 26:8%, 16:7% |
| 1542 | Downstairs | 0.5% of tokens | grav_pitch[gravity,whole] | higher | 0.168 | +0.39 [+0.29, +0.46] | level[grav_x,whole] |  | pass | clear (pending plots) | 29:13%, 30:10%, 5:10% |
| 1103 | Sitting | 0.8% of tokens | grav_roll[gravity,whole] | higher | 0.164 | +0.35 [+0.23, +0.45] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 5:23%, 26:21%, 29:11% |
| 1231 | Downstairs | 0.8% of tokens | grav_roll[gravity,whole] | higher | 0.164 | +0.29 [+0.17, +0.39] | grav_pitch[gravity,whole] |  | pass | partial (pending plots) | 29:10%, 5:10%, 26:9% |
| 1063 | Standing | 7.8% of tokens | grav_roll[gravity,whole] | lower | 0.163 | -0.31 [-0.40, -0.23] | level[grav_x,whole] |  | pass | clear (pending plots) | 27:11%, 16:9%, 29:8% |
| 429 | Laying | 1.5% of tokens | grav_roll[gravity,whole] | lower | 0.156 | -0.27 [-0.36, -0.16] | level[grav_x,whole] |  | pass | partial (pending plots) | 21:42%, 17:19%, 1:10% |
| 1558 | Downstairs | 0.5% of tokens | level[body_gyro_x,whole] | higher | 0.154 | +0.32 [+0.29, +0.36] | level[gyro_norm,whole] | yes | pass | unclear | 29:13%, 30:10%, 14:9% |
| 220 | Standing | 8.1% of tokens | grav_roll[gravity,whole] | lower | 0.153 | -0.29 [-0.39, -0.18] | grav_pitch[gravity,whole] |  | pass | partial (pending plots) | 27:10%, 26:9%, 16:7% |
| 619 | Downstairs | 0.6% of tokens | level[grav_x,whole] | higher | 0.152 | +0.33 [+0.23, +0.41] | grav_pitch[gravity,whole] | yes | pass | unclear | 5:14%, 15:10%, 26:9% |
| 4 | Downstairs | 0.4% of tokens | grav_roll[gravity,whole] | higher | 0.138 | +0.33 [+0.24, +0.41] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 29:9%, 19:8%, 5:8% |
| 1310 | Upstairs | 0.3% of tokens | level[body_gyro_x,whole] | lower | 0.136 | -0.30 [-0.34, -0.27] | grav_roll[gravity,whole] |  | pass | clear (pending plots) | 27:22%, 26:16%, 11:9% |
| 1338 | Walking | 0.8% of tokens | level[grav_x,whole] | higher | 0.125 | +0.33 [+0.26, +0.40] | grav_pitch[gravity,whole] |  | pass | clear (pending plots) | 28:12%, 26:12%, 11:11% |
| 1145 | Downstairs | 0.6% of tokens | level[body_gyro_x,whole] | higher | 0.117 | +0.32 [+0.29, +0.35] | level[grav_x,whole] |  | pass | clear (pending plots) | 29:14%, 1:13%, 11:12% |
| 1021 | Upstairs | 0.1% of tokens | grav_pitch[gravity,whole] | higher | 0.116 | +0.29 [+0.19, +0.39] | level[body_gyro_x,whole] | yes | pass | unclear | 23:26%, 14:25%, 8:22% |
| 726 | Downstairs | 1.0% of tokens | level[body_gyro_x,whole] | higher | 0.108 | +0.28 [+0.26, +0.31] | level[grav_x,whole] |  | pass | partial (pending plots) | 1:8%, 25:8%, 6:8% |
| 1268 | Downstairs | 1.4% of tokens | p2p[gyro_norm,whole] | higher | 0.103 | +0.28 [+0.21, +0.34] | p2p[acc_norm,whole] | yes | pass | unclear | 23:12%, 29:8%, 27:7% |
| 15 | Downstairs | 1.0% of tokens | level[body_gyro_x,whole] | higher | 0.100 | +0.27 [+0.24, +0.31] | grav_roll[gravity,whole] |  | pass | partial (pending plots) | 29:14%, 26:11%, 30:8% |

### Example: latent 1898, laying

![Page for latent 1898](report_vanilla_UCIHAR_layer2_files/page_1898.png)

*Figure: Latent 1898 fires only in laying windows (top middle). Among laying windows, it is higher when the roll angle is lower (Spearman −0.52), which is the strongest relation in the run (MI 0.395 bits; bottom row). 36% of its activity comes from subject 21 and it fires in 14 of 21 subjects (top right), so it is partly tied to how particular people lie. It still passed on the 9 held-out subjects.*

### Example: latent 580, sitting

![Page for latent 580](report_vanilla_UCIHAR_layer2_files/page_580.png)

*Figure: Latent 580 fires almost only in sitting windows. Its MI with roll is high (0.327 bits) but its Spearman is only 0.27: in the scatter plot (bottom left) the red sitting points peak over a band of roll values near 0.5 to 1 rad rather than rising steadily. The latent responds to one range of phone tilt, which a single correlation understates.*

> **Caveat: roll wraps around:** `grav_roll` is an angle from −π to π, and the scatter plots show clusters at both ends (near −3 and +3 rad), which are physically close. The analysis ranks roll as an ordinary number, so it treats those two ends as far apart. Relations at the ends can be split or blurred. Measuring roll as its sine and cosine would remove this.

## 7. The token-level latent: 578 (Steps 7 and 9)

Latent 578 is the only first-round latent that changes within a window. It fires in 0.25% of tokens, 96% of them in walking downstairs, across 19 subjects. Its page shows a pre-activation that rises and falls at regular intervals, which looks like a step-by-step signal.

No property explained it. Its best property, `acf_peak[grav_x,long]`, reached MI 0.0686 bits (bootstrap interval 0.061 to 0.079) against a bar of 0.0690, with a matched AUROC of 0.47 (0.5 = no separation). The new gait-cycle properties scored near zero for it.

| Property | Feature | MI (bits) | Matched AUROC | All-token MI | Matching |
| --- | --- | ---: | ---: | ---: | --- |
| acf_peak[grav_x,long] | periodicity | 0.0686 | 0.47 | 0.000 | cross |
| dom_freq[grav_x,long] | frequency | 0.0395 | 0.49 | 0.000 | cross |
| grav_roll[gravity,medium] | orientation | 0.0222 | 0.47 | 0.144 | within |
| level[grav_x,medium] | level | 0.0219 | 0.46 | 0.164 | within |
| dom_axis[body_acc,long] | orientation | 0.0210 |  | 0.102 | cross |
| grav_pitch[gravity,medium] | orientation | 0.0208 | 0.44 | 0.166 | within |
| value[body_acc_x,point] | level | 0.0185 | 0.33 | 0.140 | within |
| grav_roll[gravity,long] | orientation | 0.0166 | 0.47 | 0.149 | cross |
| level[grav_x,long] | level | 0.0165 | 0.51 | 0.170 | cross |
| grav_pitch[gravity,long] | orientation | 0.0162 | 0.50 | 0.171 | cross |

### Best MI per signal feature for latent 578

| Signal feature | Best MI for latent 578 (bits) |
| --- | --- |
| periodicity | 0.0686 |
| frequency | 0.0395 |
| orientation | 0.0222 |
| level | 0.0219 |
| phase | 0.0143 |
| trend | 0.0121 |
| shape | 0.0119 |
| sharp transition | 0.0086 |
| roughness | 0.0080 |
| amplitude | 0.0072 |
| seasonality | 0.0056 |
| axis coupling | 0.0026 |
| phase shift | 0.0008 |

![Page for latent 578](report_vanilla_UCIHAR_layer2_files/page_578.png)

*Figure: Page for latent 578. Rows 2 to 4: top, middle and matched-off examples; the black trace is the latent's pre-activation, with periodic peaks. Panel 4 (top right) shows that many on-tokens sit in the first 32 steps, where the long window is not valid; those tokens are left out of every long-window score. Panel 10 shows that no property clears the red bar.*

Two things limit this result. First, the best property is probably degenerate (section 11), so the near miss is not evidence of a gravity-periodicity feature. Second, many of the latent's strongest tokens fall in the first 32 steps of the window, where long-window properties are undefined.

## 8. Neurons and random directions (comparison)

As a reference, 32 model neurons (dimensions of the layer) and 32 random directions were scored like latents, each switched "on" at the same rate as latent 578 (0.25% of tokens). They are not used to set any bar.

![Real latents vs null vs baselines](report_vanilla_UCIHAR_layer2_files/overview_06.png)

*Figure: Left: best within-window MI for latent 578, the null runs, neurons and random directions; the red line is the bar. Neurons have median 0.050 and random directions median 0.053, but 3 neurons and 5 random directions exceed the bar, up to 0.109. Right: latent 578's all-token MI against its within-window MI.*

| Baseline | Kind | Best MI (bits) | Best property |
| --- | --- | ---: | --- |
| random_8 | random | 0.109 | value[body_acc_x,point] |
| random_20 | random | 0.096 | value[body_gyro_x,point] |
| random_21 | random | 0.090 | value[body_acc_x,point] |
| random_29 | random | 0.084 | value[body_acc_x,point] |
| neuron_85 | neuron | 0.079 | value[body_gyro_x,point] |
| random_30 | random | 0.079 | phase[grav_x,point] |
| neuron_112 | neuron | 0.078 | value[body_gyro_x,point] |
| neuron_22 | neuron | 0.077 | acf_peak[grav_x,long] |

Several random directions relate more strongly to the signal at the token, such as the body acceleration on x, than any analysed SAE latent. So time-local information is present in this layer, but the SAE has spent its latents on per-window structure. Because only latent 578 set the pool, this comparison rests on a single latent.

## 9. Held-out subjects and trap checks (Step 11)

Token-level trap checks (class, subject, position, edges, correlated properties) need a token-level label; there is none, so that table is empty.

For the 38 sample-level labels, the test was repeated on the 9 checking subjects. A label passes if its Spearman correlation on those subjects beats that property's own shuffle bar, with the same sign. **All 38 passed.** The checking values themselves (Spearman and bar per latent) are not written to the output files; see section 13.

## 10. Switching latents off (Step 12)

**Edit tests** change the input along a labeled token-level property and check that the latent follows. They need a clear or partial token-level label, so none ran.

**Ablation** removed each of the 199 sample-level first-round latents from the model's activations at every token (subtracting its contribution) and re-ran the classifier on 512 labeling windows.

| Measure | Value |
| --- | --- |
| Mean \|change in logit\|, median over latents | 0.00024 |
| Mean \|change in logit\|, largest | 0.0040 (latent 1026) |
| Change in the true-class logit | -0.0021 to +0.0014 |
| Changed predictions | 0 for every latent |
| Accuracy on the 512 windows | 100% before and after, for every latent |

### The 10 latents with the largest effect

| Latent | Activity | Mean \|change in logit\| | Change in true-class logit | Prediction flips | Accuracy before / after |
| --- | --- | --- | --- | ---: | --- |
| 1026 | Downstairs | 0.0040 | -0.0003 | 0 | 100% / 100% |
| 874 | Downstairs | 0.0036 | +0.0004 | 0 | 100% / 100% |
| 1231 | Downstairs | 0.0034 | +0.0004 | 0 | 100% / 100% |
| 1667 | Downstairs | 0.0030 | +0.0002 | 0 | 100% / 100% |
| 1214 | Downstairs | 0.0029 | -0.0021 | 0 | 100% / 100% |
| 1439 | Downstairs | 0.0027 | -0.0003 | 0 | 100% / 100% |
| 1145 | Downstairs | 0.0025 | +0.0005 | 0 | 100% / 100% |
| 2037 | Downstairs | 0.0024 | -0.0003 | 0 | 100% / 100% |
| 852 | Downstairs | 0.0024 | -0.0004 | 0 | 100% / 100% |
| 619 | Downstairs | 0.0023 | +0.0007 | 0 | 100% / 100% |

No single latent is needed by the model. This fits the 85% near-duplicate rate: a removed latent's near-copies still carry the same direction. It does not show that the features are unused; removing a whole group of near-duplicates would test that.

## 11. Problems found in this run

> **Fixed in the code · affects the label table:** **Confidence was not updated after the held-out check.** When no token-level label exists, Step 11 skipped the step that recomputes confidence, so the saved table shows all 33 non-tied labels as "partial (pending plots)" even though all 38 passed on held-out subjects. Applying the stated rule gives **26 clear (pending plots)** (|Spearman| at least 0.3), **7 partial (pending plots)** (|Spearman| 0.2 to 0.3) and **5 unclear** (best property tied with its runner-up). This report uses the corrected values. `sae_analysis.py` is fixed, so future runs save them directly.

> **Suspected · needs a check:** **A gravity periodicity property is probably degenerate.** The top property for latent 578, `acf_peak[grav_x,long]`, has all-token MI of exactly 0, and two neuron baselines also land on it. Gravity changes too slowly to show an autocorrelation peak inside 1.3 s, so this property is probably 0 for most tokens. A property that is mostly one tied value gives biased MI, and the token bar of 0.069 may come from it. The fix would be to leave gravity out of the periodicity properties (`acf_peak`, `dom_freq`), as was already done for `cycle_dev`. Check the share of zeros first.

> **Design:** **The first round is skewed toward walking downstairs and the static classes** (section 4), and `grav_roll` wraps around at ±π (section 6). Neither invalidates a label, but both shape which latents were seen and how orientation relations are scored.

## 12. Interpretation

By the output of block 2, the transformer's representation is organised by window and by activity. The SAE reflects this: nearly every latent is constant through a window and specific to one activity. Inside an activity, what these latents distinguish is mainly the orientation of the phone, that is, posture and how the phone sits on the body, plus the average rotation rate. These relations are modest (|Spearman| about 0.3) but repeat on new subjects.

The fine time structure of the motion, such as individual steps, is not represented by its own SAE latents here. The random-direction baseline shows that this information is still in the layer. A likely reason is that per-window activity structure accounts for most of the activation variance, and the SAE is trained to reconstruct variance.

The orientation latents are partly subject-dependent: some take a large share of their activity from one or two people, such as latent 1898 with 36% from subject 21. The held-out check argues that they track orientation itself rather than identity, since the 9 checking subjects were never seen. The 160 "too rare" latents, which fire in only a few subjects, look more like person-specific features.

## 13. Open items and next steps

### Not done yet in this run

- **Manual plot review.** Every confidence is "pending plots": a person has to look at the 38 pages and record whether the plots agree. The confidence then becomes final.
- **Second-person labels.** Blind pages and a template for 20 latents were exported, but the template is empty.
- **"Too vague" quiz.** A quiz for latent 4 was generated, but not answered.
- **Later rounds** were switched off; the only remaining token-level latent is 1503.
- **Held-out details.** The per-latent held-out Spearman and bar should be saved to a file (a small code change).

### Recommended

- Check the share of zeros in `acf_peak[grav_x,long]` and remove gravity from the periodicity properties if it is degenerate; then re-run the pilot and this notebook.
- Measure roll as sine and cosine to remove the wrap-around.
- Balance the first round across activities, for example the top enrichment latents per class.
- Ablate whole near-duplicate groups to test whether the orientation features matter to the model.
- Compare with block 1 (`start`), where time-local features are more likely, and with the other model families.
- Add a sample-level causal test, such as rotating the gravity vector in the input, for the orientation labels.

## Glossary

- **Latent**: One of the SAE's 2,048 learned features; its value is 0 or positive at each token.
- **Token**: One time step of one window (128 per window after dropping [CLS]).
- **On**: A latent is on at a token when its value exceeds 5% of its 99th-percentile non-zero value.
- **Pre-activation**: The latent's value before the ReLU; it can be negative and varies even when the latent is off.
- **ICC**: Intraclass correlation: the share of a latent's variance that lies between windows. Near 1 means constant through each window.
- **Class purity**: Share of a latent's on-tokens that fall in its main activity.
- **Class enrichment**: A latent's share of on-tokens in an activity divided by that activity's share of windows.
- **MI**: Mutual information in bits between the latent and a property, on 10 equal-size bins.
- **Bar**: The 95th percentile of the best score across all properties in 200 shuffled runs. A score above the bar is unlikely by chance even after trying every property.
- **Spearman**: Rank correlation from −1 to 1. For sample-level latents, both sides are ranked within the activity.
- **Matched AUROC**: How well the property separates on-tokens from matched off-tokens; 0.5 means not at all.
- **Within / cross matching**: Off-tokens taken from the same window, or from the same position in another window of the same activity.
- **Runner-up, tied**: The second-best property; "tied" means its score is within 0.02 of the best, so the label cannot say which one applies.
- **Near-duplicate**: A latent whose decoder direction has cosine above 0.9 with another latent's.
- **Ablation**: Removing a latent's contribution from the activations and re-running the model.
- **Labeling / checking split**: Subjects used to build labels / subjects used only to test them.
- **grav_roll, grav_pitch**: Angles of the gravity vector in the phone's frame: phone orientation.
- **acc_norm, gyro_norm**: Magnitude of body acceleration (g) and of rotation rate (rad/s).

## Appendix

### All 200 first-round latents

Sorted by whether the latent cleared its bar, then by MI. For sample-level latents, MI, bar and Spearman are on the whole-window path; Confidence is the corrected value.

| Latent | Path | Activity | Class purity | Fires in | ICC | Subjects | Selected as | Top property | MI | Bar | Spearman | Above bar | Label | Confidence | Ablation \|dlogit\| |
| ---: | --- | --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: |
| 1898 | sample | Laying | 100% | 2.85% | 0.91 | 14 | random | grav_roll[gravity,whole] | 0.395 | 0.088 | -0.52 | yes | whole-series grav roll of gravity, low | clear (pending plots) | 0.00007 |
| 580 | sample | Sitting | 99% | 2.88% | 0.86 | 20 | random | grav_roll[gravity,whole] | 0.327 | 0.088 | +0.27 | yes | whole-series grav roll of gravity, high | partial (pending plots) | 0.00015 |
| 1652 | sample | Standing | 99% | 2.83% | 0.83 | 18 | random | grav_roll[gravity,whole] | 0.293 | 0.088 | -0.32 | yes | whole-series grav roll of gravity, low | clear (pending plots) | 0.00028 |
| 2008 | sample | Downstairs | 95% | 0.93% | 0.86 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.268 | 0.088 | +0.45 | yes | whole-series grav roll of gravity, high | clear (pending plots) | 0.00200 |
| 1837 | sample | Downstairs | 96% | 0.44% | 0.89 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.262 | 0.088 | +0.43 | yes | whole-series grav roll of gravity, high | unclear | 0.00066 |
| 1589 | sample | Laying | 100% | 4.13% | 0.96 | 15 | random | grav_roll[gravity,whole] | 0.257 | 0.088 | -0.42 | yes | whole-series grav roll of gravity, low | clear (pending plots) | 0.00008 |
| 1721 | sample | Downstairs | 96% | 0.62% | 0.90 | 21 | high-enrichment | grav_pitch[gravity,whole] | 0.253 | 0.088 | +0.49 | yes | whole-series grav pitch of gravity, high | clear (pending plots) | 0.00156 |
| 758 | sample | Downstairs | 96% | 0.65% | 0.89 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.247 | 0.088 | +0.40 | yes | whole-series grav roll of gravity, high | clear (pending plots) | 0.00027 |
| 1571 | sample | Standing | 98% | 7.19% | 0.87 | 21 | frequent | grav_roll[gravity,whole] | 0.229 | 0.088 | -0.44 | yes | whole-series grav roll of gravity, low | clear (pending plots) | 0.00020 |
| 265 | sample | Standing | 100% | 6.94% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.223 | 0.088 | -0.35 | yes | whole-series grav roll of gravity, low | clear (pending plots) | 0.00010 |
| 1703 | sample | Standing | 90% | 6.74% | 0.86 | 21 | frequent | grav_roll[gravity,whole] | 0.214 | 0.088 | -0.36 | yes | whole-series grav roll of gravity, low | clear (pending plots) | 0.00062 |
| 141 | sample | Standing | 100% | 6.72% | 0.93 | 21 | frequent | grav_roll[gravity,whole] | 0.211 | 0.088 | -0.34 | yes | whole-series grav roll of gravity, low | clear (pending plots) | 0.00010 |
| 1028 | sample | Downstairs | 99% | 0.86% | 0.68 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.202 | 0.088 | +0.35 | yes | whole-series grav roll of gravity, high | clear (pending plots) | 0.00031 |
| 1221 | sample | Standing | 98% | 6.70% | 0.88 | 21 | frequent | grav_roll[gravity,whole] | 0.195 | 0.088 | -0.39 | yes | whole-series grav roll of gravity, low | clear (pending plots) | 0.00019 |
| 1914 | sample | Standing | 55% | 0.59% | 0.83 | 17 | random | grav_roll[gravity,whole] | 0.180 | 0.088 | +0.31 | yes | whole-series grav roll of gravity, high | clear (pending plots) | 0.00002 |
| 244 | sample | Downstairs | 98% | 0.41% | 0.75 | 21 | high-enrichment | level[body_gyro_x,whole] | 0.178 | 0.088 | +0.35 | yes | whole-series level of body_gyro_x, high | clear (pending plots) | 0.00083 |
| 1079 | sample | Downstairs | 95% | 0.56% | 0.81 | 21 | high-enrichment | grav_pitch[gravity,whole] | 0.177 | 0.088 | +0.40 | yes | whole-series grav pitch of gravity, high | clear (pending plots) | 0.00181 |
| 1233 | sample | Downstairs | 97% | 0.77% | 0.74 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.177 | 0.088 | +0.33 | yes | whole-series grav roll of gravity, high | clear (pending plots) | 0.00202 |
| 723 | sample | Downstairs | 95% | 1.27% | 0.71 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.176 | 0.088 | +0.31 | yes | whole-series grav roll of gravity, high | clear (pending plots) | 0.00020 |
| 809 | sample | Downstairs | 98% | 0.85% | 0.87 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.173 | 0.088 | +0.32 | yes | whole-series grav roll of gravity, high | clear (pending plots) | 0.00192 |
| 13 | sample | Standing | 100% | 7.25% | 0.95 | 21 | frequent | grav_roll[gravity,whole] | 0.169 | 0.088 | -0.26 | yes | whole-series grav roll of gravity, low | partial (pending plots) | 0.00019 |
| 1178 | sample | Standing | 99% | 6.94% | 0.97 | 21 | frequent | grav_roll[gravity,whole] | 0.169 | 0.088 | -0.31 | yes | whole-series grav roll of gravity, low | clear (pending plots) | 0.00026 |
| 1542 | sample | Downstairs | 98% | 0.47% | 0.89 | 21 | high-enrichment | grav_pitch[gravity,whole] | 0.168 | 0.088 | +0.39 | yes | whole-series grav pitch of gravity, high | clear (pending plots) | 0.00019 |
| 1103 | sample | Sitting | 44% | 0.84% | 0.84 | 19 | random | grav_roll[gravity,whole] | 0.164 | 0.088 | +0.35 | yes | whole-series grav roll of gravity, high | clear (pending plots) | 0.00008 |
| 1231 | sample | Downstairs | 96% | 0.78% | 0.76 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.164 | 0.088 | +0.29 | yes | whole-series grav roll of gravity, high | partial (pending plots) | 0.00338 |
| 1063 | sample | Standing | 96% | 7.77% | 0.90 | 21 | frequent | grav_roll[gravity,whole] | 0.163 | 0.088 | -0.31 | yes | whole-series grav roll of gravity, low | clear (pending plots) | 0.00020 |
| 429 | sample | Laying | 99% | 1.45% | 0.88 | 16 | random | grav_roll[gravity,whole] | 0.156 | 0.088 | -0.27 | yes | whole-series grav roll of gravity, low | partial (pending plots) | 0.00024 |
| 1558 | sample | Downstairs | 95% | 0.53% | 0.92 | 21 | random | level[body_gyro_x,whole] | 0.154 | 0.088 | +0.32 | yes | whole-series level of body_gyro_x, high | unclear | 0.00009 |
| 220 | sample | Standing | 94% | 8.06% | 0.88 | 21 | frequent | grav_roll[gravity,whole] | 0.153 | 0.088 | -0.29 | yes | whole-series grav roll of gravity, low | partial (pending plots) | 0.00023 |
| 619 | sample | Downstairs | 96% | 0.59% | 0.65 | 21 | high-enrichment | level[grav_x,whole] | 0.152 | 0.088 | +0.33 | yes | whole-series level of grav_x, high | unclear | 0.00228 |
| 4 | sample | Downstairs | 96% | 0.44% | 0.89 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.138 | 0.088 | +0.33 | yes | whole-series grav roll of gravity, high | clear (pending plots) | 0.00067 |
| 1310 | sample | Upstairs | 91% | 0.26% | 0.90 | 21 | random | level[body_gyro_x,whole] | 0.136 | 0.088 | -0.30 | yes | whole-series level of body_gyro_x, low | clear (pending plots) | 0.00106 |
| 1338 | sample | Walking | 99% | 0.80% | 0.92 | 21 | random | level[grav_x,whole] | 0.125 | 0.088 | +0.33 | yes | whole-series level of grav_x, high | clear (pending plots) | 0.00160 |
| 1145 | sample | Downstairs | 98% | 0.60% | 0.89 | 21 | high-enrichment | level[body_gyro_x,whole] | 0.117 | 0.088 | +0.32 | yes | whole-series level of body_gyro_x, high | clear (pending plots) | 0.00247 |
| 1021 | sample | Upstairs | 86% | 0.13% | 0.85 | 21 | random | grav_pitch[gravity,whole] | 0.116 | 0.088 | +0.29 | yes | whole-series grav pitch of gravity, high | unclear | 0.00012 |
| 726 | sample | Downstairs | 86% | 0.98% | 0.89 | 21 | random | level[body_gyro_x,whole] | 0.108 | 0.088 | +0.28 | yes | whole-series level of body_gyro_x, high | partial (pending plots) | 0.00028 |
| 1268 | sample | Downstairs | 94% | 1.36% | 0.75 | 21 | random | p2p[gyro_norm,whole] | 0.103 | 0.088 | +0.28 | yes | whole-series p2p of gyro_norm, high | unclear | 0.00011 |
| 15 | sample | Downstairs | 97% | 0.96% | 0.93 | 21 | high-enrichment | level[body_gyro_x,whole] | 0.100 | 0.088 | +0.27 | yes | whole-series level of body_gyro_x, high | partial (pending plots) | 0.00014 |
| 1049 | sample | Laying | 100% | 1.19% | 0.90 | 19 | random | grav_roll[gravity,whole] | 0.261 | 0.088 | -0.18 | no | unclear (sample-level) | unclear | 0.00013 |
| 1740 | sample | Downstairs | 96% | 0.53% | 0.74 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.252 | 0.088 | -0.23 | no | unclear (sample-level) | unclear | 0.00208 |
| 513 | sample | Downstairs | 96% | 0.50% | 0.89 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.237 | 0.088 | +0.17 | no | unclear (sample-level) | unclear | 0.00017 |
| 1026 | sample | Downstairs | 97% | 0.55% | 0.84 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.204 | 0.088 | -0.09 | no | unclear (sample-level) | unclear | 0.00397 |
| 1858 | sample | Laying | 100% | 4.38% | 0.95 | 18 | random | grav_roll[gravity,whole] | 0.203 | 0.088 | +0.24 | no | unclear (sample-level) | unclear | 0.00030 |
| 1229 | sample | Downstairs | 97% | 0.34% | 0.80 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.185 | 0.088 | -0.03 | no | unclear (sample-level) | unclear | 0.00181 |
| 563 | sample | Downstairs | 95% | 0.91% | 0.91 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.181 | 0.088 | +0.23 | no | unclear (sample-level) | unclear | 0.00009 |
| 1469 | sample | Sitting | 100% | 3.37% | 0.89 | 18 | random | grav_roll[gravity,whole] | 0.181 | 0.088 | +0.19 | no | unclear (sample-level) | unclear | 0.00025 |
| 1565 | sample | Standing | 99% | 6.64% | 0.97 | 21 | frequent | grav_roll[gravity,whole] | 0.180 | 0.088 | -0.02 | no | unclear (sample-level) | unclear | 0.00021 |
| 94 | sample | Laying | 99% | 0.36% | 0.82 | 13 | random | grav_roll[gravity,whole] | 0.178 | 0.088 | +0.15 | no | unclear (sample-level) | unclear | 0.00068 |
| 825 | sample | Downstairs | 95% | 0.98% | 0.78 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.175 | 0.088 | -0.00 | no | unclear (sample-level) | unclear | 0.00202 |
| 1946 | sample | Standing | 99% | 8.05% | 0.97 | 21 | frequent | grav_roll[gravity,whole] | 0.171 | 0.088 | -0.23 | no | unclear (sample-level) | unclear | 0.00028 |
| 38 | sample | Standing | 98% | 8.13% | 0.97 | 21 | frequent | grav_roll[gravity,whole] | 0.167 | 0.088 | -0.26 | no | unclear (sample-level) | unclear | 0.00021 |
| 959 | sample | Laying | 100% | 0.71% | 0.92 | 11 | random | grav_roll[gravity,whole] | 0.158 | 0.088 | +0.17 | no | unclear (sample-level) | unclear | 0.00015 |
| 1724 | sample | Downstairs | 98% | 0.50% | 0.91 | 19 | high-enrichment | grav_roll[gravity,whole] | 0.156 | 0.088 | +0.12 | no | unclear (sample-level) | unclear | 0.00077 |
| 1681 | sample | Sitting | 97% | 0.45% | 0.87 | 20 | random | grav_roll[gravity,whole] | 0.153 | 0.088 | +0.10 | no | unclear (sample-level) | unclear | 0.00002 |
| 404 | sample | Downstairs | 95% | 1.23% | 0.72 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.152 | 0.088 | +0.01 | no | unclear (sample-level) | unclear | 0.00223 |
| 528 | sample | Standing | 82% | 0.60% | 0.92 | 16 | random | grav_roll[gravity,whole] | 0.151 | 0.088 | +0.22 | no | unclear (sample-level) | unclear | 0.00004 |
| 1255 | sample | Standing | 96% | 3.85% | 0.90 | 21 | random | grav_roll[gravity,whole] | 0.151 | 0.088 | -0.21 | no | unclear (sample-level) | unclear | 0.00027 |
| 475 | sample | Standing | 99% | 6.72% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.149 | 0.088 | -0.13 | no | unclear (sample-level) | unclear | 0.00030 |
| 2035 | sample | Downstairs | 97% | 0.43% | 0.87 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.149 | 0.088 | +0.20 | no | unclear (sample-level) | unclear | 0.00046 |
| 1323 | sample | Downstairs | 91% | 0.27% | 0.90 | 19 | random | grav_roll[gravity,whole] | 0.146 | 0.088 | -0.22 | no | unclear (sample-level) | unclear | 0.00028 |
| 795 | sample | Downstairs | 53% | 1.30% | 0.79 | 21 | random | grav_roll[gravity,whole] | 0.143 | 0.088 | -0.11 | no | unclear (sample-level) | unclear | 0.00009 |
| 1359 | sample | Sitting | 100% | 6.66% | 0.94 | 21 | frequent | grav_roll[gravity,whole] | 0.142 | 0.088 | +0.17 | no | unclear (sample-level) | unclear | 0.00010 |
| 66 | sample | Standing | 98% | 7.84% | 0.97 | 21 | frequent | level[grav_x,whole] | 0.139 | 0.088 | +0.23 | no | unclear (sample-level) | unclear | 0.00015 |
| 481 | sample | Standing | 99% | 6.98% | 0.95 | 21 | frequent | grav_roll[gravity,whole] | 0.136 | 0.088 | -0.17 | no | unclear (sample-level) | unclear | 0.00024 |
| 923 | sample | Standing | 99% | 7.11% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.135 | 0.088 | -0.21 | no | unclear (sample-level) | unclear | 0.00019 |
| 1439 | sample | Downstairs | 98% | 0.75% | 0.87 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.135 | 0.088 | -0.13 | no | unclear (sample-level) | unclear | 0.00269 |
| 222 | sample | Downstairs | 95% | 0.50% | 0.95 | 21 | high-enrichment | grav_pitch[gravity,whole] | 0.134 | 0.088 | -0.20 | no | unclear (sample-level) | unclear | 0.00122 |
| 997 | sample | Standing | 100% | 1.38% | 0.90 | 18 | random | grav_roll[gravity,whole] | 0.134 | 0.088 | -0.09 | no | unclear (sample-level) | unclear | 0.00027 |
| 1368 | sample | Downstairs | 96% | 0.30% | 0.86 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.134 | 0.088 | +0.15 | no | unclear (sample-level) | unclear | 0.00051 |
| 156 | sample | Standing | 99% | 6.85% | 0.89 | 21 | frequent | grav_roll[gravity,whole] | 0.132 | 0.088 | -0.20 | no | unclear (sample-level) | unclear | 0.00016 |
| 313 | sample | Downstairs | 98% | 0.36% | 0.83 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.132 | 0.088 | -0.11 | no | unclear (sample-level) | unclear | 0.00074 |
| 1150 | sample | Standing | 99% | 7.62% | 0.97 | 21 | frequent | grav_roll[gravity,whole] | 0.131 | 0.088 | -0.24 | no | unclear (sample-level) | unclear | 0.00019 |
| 1540 | sample | Standing | 45% | 0.74% | 0.77 | 21 | random | grav_roll[gravity,whole] | 0.131 | 0.088 | +0.08 | no | unclear (sample-level) | unclear | 0.00005 |
| 1383 | sample | Sitting | 100% | 6.67% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.130 | 0.088 | +0.06 | no | unclear (sample-level) | unclear | 0.00023 |
| 669 | sample | Walking | 97% | 0.38% | 0.94 | 21 | random | grav_roll[gravity,whole] | 0.129 | 0.088 | -0.25 | no | unclear (sample-level) | unclear | 0.00025 |
| 885 | sample | Standing | 99% | 6.93% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.129 | 0.088 | -0.14 | no | unclear (sample-level) | unclear | 0.00016 |
| 541 | sample | Sitting | 100% | 7.48% | 0.95 | 21 | frequent | grav_roll[gravity,whole] | 0.128 | 0.088 | +0.17 | no | unclear (sample-level) | unclear | 0.00014 |
| 1635 | sample | Standing | 99% | 7.46% | 0.98 | 21 | frequent | grav_roll[gravity,whole] | 0.127 | 0.088 | -0.22 | no | unclear (sample-level) | unclear | 0.00020 |
| 65 | sample | Sitting | 100% | 7.10% | 0.97 | 21 | frequent | grav_roll[gravity,whole] | 0.125 | 0.088 | +0.10 | no | unclear (sample-level) | unclear | 0.00015 |
| 380 | sample | Sitting | 100% | 6.88% | 0.94 | 21 | frequent | grav_roll[gravity,whole] | 0.125 | 0.088 | +0.04 | no | unclear (sample-level) | unclear | 0.00017 |
| 432 | sample | Sitting | 100% | 6.47% | 0.94 | 21 | frequent | grav_roll[gravity,whole] | 0.125 | 0.088 | +0.11 | no | unclear (sample-level) | unclear | 0.00020 |
| 1204 | sample | Standing | 93% | 0.48% | 0.93 | 19 | random | grav_roll[gravity,whole] | 0.125 | 0.088 | +0.20 | no | unclear (sample-level) | unclear | 0.00030 |
| 1682 | sample | Sitting | 100% | 6.59% | 0.95 | 21 | frequent | grav_roll[gravity,whole] | 0.125 | 0.088 | -0.09 | no | unclear (sample-level) | unclear | 0.00016 |
| 542 | sample | Sitting | 100% | 6.48% | 0.92 | 21 | frequent | grav_roll[gravity,whole] | 0.124 | 0.088 | +0.01 | no | unclear (sample-level) | unclear | 0.00009 |
| 1055 | sample | Sitting | 100% | 6.62% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.124 | 0.088 | +0.06 | no | unclear (sample-level) | unclear | 0.00028 |
| 1499 | sample | Sitting | 100% | 6.96% | 0.95 | 21 | frequent | grav_roll[gravity,whole] | 0.123 | 0.088 | +0.05 | no | unclear (sample-level) | unclear | 0.00023 |
| 1692 | sample | Downstairs | 96% | 0.35% | 0.94 | 20 | high-enrichment | grav_roll[gravity,whole] | 0.123 | 0.088 | -0.22 | no | unclear (sample-level) | unclear | 0.00111 |
| 1669 | sample | Downstairs | 98% | 0.84% | 0.70 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.122 | 0.088 | +0.20 | no | unclear (sample-level) | unclear | 0.00016 |
| 262 | sample | Standing | 99% | 6.74% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.121 | 0.088 | -0.19 | no | unclear (sample-level) | unclear | 0.00026 |
| 1766 | sample | Standing | 98% | 7.85% | 0.97 | 21 | frequent | grav_roll[gravity,whole] | 0.121 | 0.088 | -0.19 | no | unclear (sample-level) | unclear | 0.00027 |
| 1375 | sample | Sitting | 100% | 6.92% | 0.94 | 21 | frequent | grav_roll[gravity,whole] | 0.120 | 0.088 | +0.04 | no | unclear (sample-level) | unclear | 0.00018 |
| 1838 | sample | Upstairs | 98% | 0.44% | 0.93 | 21 | random | grav_pitch[gravity,whole] | 0.120 | 0.088 | -0.23 | no | unclear (sample-level) | unclear | 0.00066 |
| 1666 | sample | Downstairs | 98% | 0.40% | 0.67 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.119 | 0.088 | +0.13 | no | unclear (sample-level) | unclear | 0.00136 |
| 1969 | sample | Walking | 89% | 0.28% | 0.92 | 21 | random | grav_roll[gravity,whole] | 0.119 | 0.088 | -0.21 | no | unclear (sample-level) | unclear | 0.00001 |
| 2027 | sample | Sitting | 100% | 7.11% | 0.97 | 21 | frequent | grav_roll[gravity,whole] | 0.119 | 0.088 | +0.03 | no | unclear (sample-level) | unclear | 0.00018 |
| 761 | sample | Sitting | 100% | 7.25% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.118 | 0.088 | +0.05 | no | unclear (sample-level) | unclear | 0.00019 |
| 1029 | sample | Standing | 99% | 6.92% | 0.97 | 21 | frequent | grav_roll[gravity,whole] | 0.118 | 0.088 | -0.19 | no | unclear (sample-level) | unclear | 0.00015 |
| 922 | sample | Walking | 97% | 0.26% | 0.89 | 19 | random | grav_pitch[gravity,whole] | 0.117 | 0.088 | -0.26 | no | unclear (sample-level) | unclear | 0.00047 |
| 1470 | sample | Sitting | 100% | 7.03% | 0.97 | 21 | frequent | grav_roll[gravity,whole] | 0.116 | 0.088 | +0.08 | no | unclear (sample-level) | unclear | 0.00017 |
| 1975 | sample | Downstairs | 95% | 1.68% | 0.81 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.116 | 0.088 | +0.15 | no | unclear (sample-level) | unclear | 0.00035 |
| 1918 | sample | Sitting | 100% | 7.20% | 0.95 | 21 | frequent | grav_roll[gravity,whole] | 0.115 | 0.088 | +0.04 | no | unclear (sample-level) | unclear | 0.00017 |
| 303 | sample | Sitting | 100% | 6.97% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.114 | 0.088 | +0.02 | no | unclear (sample-level) | unclear | 0.00017 |
| 992 | sample | Sitting | 100% | 6.68% | 0.95 | 21 | frequent | grav_roll[gravity,whole] | 0.114 | 0.088 | +0.04 | no | unclear (sample-level) | unclear | 0.00022 |
| 1299 | sample | Standing | 98% | 8.00% | 0.98 | 21 | frequent | grav_roll[gravity,whole] | 0.114 | 0.088 | -0.12 | no | unclear (sample-level) | unclear | 0.00024 |
| 1393 | sample | Sitting | 100% | 6.48% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.114 | 0.088 | +0.08 | no | unclear (sample-level) | unclear | 0.00027 |
| 154 | sample | Walking | 98% | 0.71% | 0.90 | 21 | random | grav_roll[gravity,whole] | 0.113 | 0.088 | -0.18 | no | unclear (sample-level) | unclear | 0.00074 |
| 692 | sample | Upstairs | 88% | 0.62% | 0.87 | 21 | random | grav_roll[gravity,whole] | 0.113 | 0.088 | +0.09 | no | unclear (sample-level) | unclear | 0.00029 |
| 737 | sample | Sitting | 100% | 6.92% | 0.94 | 21 | frequent | grav_roll[gravity,whole] | 0.113 | 0.088 | +0.01 | no | unclear (sample-level) | unclear | 0.00019 |
| 874 | sample | Downstairs | 98% | 1.30% | 0.87 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.113 | 0.088 | +0.18 | no | unclear (sample-level) | unclear | 0.00355 |
| 43 | sample | Downstairs | 96% | 0.45% | 0.83 | 20 | high-enrichment | level[grav_x,whole] | 0.112 | 0.088 | +0.26 | no | unclear (sample-level) | unclear | 0.00169 |
| 1130 | sample | Downstairs | 97% | 0.28% | 0.87 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.111 | 0.088 | +0.12 | no | unclear (sample-level) | unclear | 0.00095 |
| 1210 | sample | Downstairs | 97% | 1.00% | 0.90 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.111 | 0.088 | -0.05 | no | unclear (sample-level) | unclear | 0.00197 |
| 1227 | sample | Standing | 98% | 7.07% | 0.97 | 21 | frequent | level[grav_x,whole] | 0.108 | 0.088 | +0.14 | no | unclear (sample-level) | unclear | 0.00012 |
| 1646 | sample | Downstairs | 96% | 1.30% | 0.87 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.108 | 0.088 | +0.18 | no | unclear (sample-level) | unclear | 0.00032 |
| 1011 | sample | Standing | 99% | 7.48% | 0.98 | 21 | frequent | grav_roll[gravity,whole] | 0.107 | 0.088 | -0.19 | no | unclear (sample-level) | unclear | 0.00016 |
| 1306 | sample | Downstairs | 96% | 0.56% | 0.93 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.107 | 0.088 | -0.07 | no | unclear (sample-level) | unclear | 0.00014 |
| 347 | sample | Downstairs | 99% | 0.97% | 0.87 | 21 | high-enrichment | level[grav_x,whole] | 0.106 | 0.088 | +0.18 | no | unclear (sample-level) | unclear | 0.00185 |
| 1125 | sample | Downstairs | 95% | 0.65% | 0.76 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.106 | 0.088 | +0.14 | no | unclear (sample-level) | unclear | 0.00127 |
| 185 | sample | Walking | 99% | 0.77% | 0.86 | 21 | random | grav_roll[gravity,whole] | 0.105 | 0.088 | +0.00 | no | unclear (sample-level) | unclear | 0.00052 |
| 234 | sample | Laying | 100% | 4.35% | 0.97 | 18 | random | grav_roll[gravity,whole] | 0.105 | 0.088 | +0.01 | no | unclear (sample-level) | unclear | 0.00005 |
| 728 | sample | Downstairs | 96% | 0.39% | 0.95 | 20 | high-enrichment | grav_roll[gravity,whole] | 0.105 | 0.088 | +0.15 | no | unclear (sample-level) | unclear | 0.00026 |
| 765 | sample | Sitting | 100% | 3.34% | 0.86 | 17 | random | level[grav_x,whole] | 0.105 | 0.088 | -0.08 | no | unclear (sample-level) | unclear | 0.00021 |
| 1069 | sample | Laying | 100% | 0.68% | 0.90 | 14 | random | grav_roll[gravity,whole] | 0.105 | 0.088 | -0.05 | no | unclear (sample-level) | unclear | 0.00004 |
| 996 | sample | Sitting | 100% | 7.22% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.104 | 0.088 | -0.01 | no | unclear (sample-level) | unclear | 0.00020 |
| 1438 | sample | Walking | 95% | 0.11% | 0.86 | 12 | random | grav_roll[gravity,whole] | 0.104 | 0.088 | +0.09 | no | unclear (sample-level) | unclear | 0.00004 |
| 969 | sample | Downstairs | 98% | 1.13% | 0.93 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.103 | 0.088 | +0.03 | no | unclear (sample-level) | unclear | 0.00027 |
| 1343 | sample | Standing | 99% | 4.24% | 0.98 | 19 | random | grav_roll[gravity,whole] | 0.103 | 0.088 | +0.02 | no | unclear (sample-level) | unclear | 0.00040 |
| 1447 | sample | Sitting | 100% | 6.43% | 0.95 | 21 | frequent | grav_roll[gravity,whole] | 0.101 | 0.088 | +0.14 | no | unclear (sample-level) | unclear | 0.00011 |
| 1840 | sample | Standing | 100% | 3.22% | 0.92 | 21 | random | grav_roll[gravity,whole] | 0.100 | 0.088 | -0.11 | no | unclear (sample-level) | unclear | 0.00037 |
| 212 | sample | Downstairs | 98% | 0.66% | 0.91 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.099 | 0.088 | +0.16 | no | unclear (sample-level) | unclear | 0.00153 |
| 461 | sample | Laying | 98% | 0.62% | 0.80 | 10 | random | grav_roll[gravity,whole] | 0.099 | 0.088 | +0.07 | no | unclear (sample-level) | unclear | 0.00006 |
| 246 | sample | Downstairs | 96% | 0.86% | 0.86 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.098 | 0.088 | +0.16 | no | unclear (sample-level) | unclear | 0.00128 |
| 1077 | sample | Downstairs | 97% | 1.36% | 0.90 | 21 | high-enrichment | level[grav_x,whole] | 0.098 | 0.088 | +0.12 | no | unclear (sample-level) | unclear | 0.00161 |
| 278 | sample | Sitting | 100% | 6.43% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.097 | 0.088 | +0.10 | no | unclear (sample-level) | unclear | 0.00013 |
| 510 | sample | Sitting | 100% | 6.88% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.095 | 0.088 | -0.03 | no | unclear (sample-level) | unclear | 0.00020 |
| 1328 | sample | Standing | 100% | 6.50% | 0.98 | 21 | frequent | level[grav_x,whole] | 0.095 | 0.088 | +0.23 | no | unclear (sample-level) | unclear | 0.00010 |
| 1238 | sample | Downstairs | 96% | 1.19% | 0.85 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.094 | 0.088 | -0.03 | no | unclear (sample-level) | unclear | 0.00012 |
| 1258 | sample | Sitting | 100% | 7.23% | 0.97 | 21 | frequent | grav_roll[gravity,whole] | 0.094 | 0.088 | +0.07 | no | unclear (sample-level) | unclear | 0.00012 |
| 1318 | sample | Sitting | 100% | 7.32% | 0.92 | 21 | frequent | grav_roll[gravity,whole] | 0.094 | 0.088 | +0.09 | no | unclear (sample-level) | unclear | 0.00016 |
| 1211 | sample | Downstairs | 96% | 0.98% | 0.95 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.093 | 0.088 | +0.09 | no | unclear (sample-level) | unclear | 0.00031 |
| 2025 | sample | Walking | 98% | 0.34% | 0.86 | 21 | random | grav_pitch[gravity,whole] | 0.093 | 0.088 | +0.21 | no | unclear (sample-level) | unclear | 0.00007 |
| 691 | sample | Standing | 100% | 6.51% | 0.92 | 21 | frequent | grav_roll[gravity,whole] | 0.092 | 0.088 | -0.11 | no | unclear (sample-level) | unclear | 0.00019 |
| 924 | sample | Sitting | 100% | 6.88% | 0.95 | 21 | frequent | grav_roll[gravity,whole] | 0.092 | 0.088 | +0.12 | no | unclear (sample-level) | unclear | 0.00010 |
| 1303 | sample | Downstairs | 97% | 0.61% | 0.71 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.092 | 0.088 | +0.25 | no | unclear (sample-level) | unclear | 0.00150 |
| 1633 | sample | Laying | 98% | 0.39% | 0.92 | 18 | random | grav_roll[gravity,whole] | 0.092 | 0.088 | +0.14 | no | unclear (sample-level) | unclear | 0.00027 |
| 1014 | sample | Standing | 99% | 7.42% | 0.98 | 21 | frequent | grav_roll[gravity,whole] | 0.091 | 0.088 | -0.03 | no | unclear (sample-level) | unclear | 0.00008 |
| 1905 | sample | Downstairs | 96% | 1.10% | 0.89 | 21 | high-enrichment | grav_pitch[gravity,whole] | 0.090 | 0.088 | -0.11 | no | unclear (sample-level) | unclear | 0.00197 |
| 131 | sample | Standing | 99% | 7.69% | 0.98 | 21 | frequent | level[grav_x,whole] | 0.089 | 0.088 | +0.21 | no | unclear (sample-level) | unclear | 0.00012 |
| 1089 | sample | Walking | 97% | 0.75% | 0.88 | 20 | random | grav_roll[gravity,whole] | 0.089 | 0.088 | +0.21 | no | unclear (sample-level) | unclear | 0.00079 |
| 1923 | sample | Downstairs | 98% | 0.37% | 0.91 | 21 | high-enrichment | grav_pitch[gravity,whole] | 0.089 | 0.088 | +0.23 | no | unclear (sample-level) | unclear | 0.00049 |
| 339 | sample | Standing | 99% | 7.39% | 0.97 | 21 | frequent | level[grav_x,whole] | 0.088 | 0.088 | +0.19 | no | unclear (sample-level) | unclear | 0.00010 |
| 1047 | sample | Sitting | 100% | 6.73% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.088 | 0.088 | +0.01 | no | unclear (sample-level) | unclear | 0.00012 |
| 1816 | sample | Standing | 100% | 2.25% | 0.95 | 18 | random | grav_roll[gravity,whole] | 0.088 | 0.088 | -0.10 | no | unclear (sample-level) | unclear | 0.00042 |
| 1214 | sample | Downstairs | 96% | 0.60% | 0.90 | 21 | high-enrichment | grav_pitch[gravity,whole] | 0.087 | 0.088 | -0.06 | no | unclear (sample-level) | unclear | 0.00287 |
| 739 | sample | Walking | 90% | 0.33% | 0.94 | 21 | random | grav_roll[gravity,whole] | 0.086 | 0.088 | -0.05 | no | unclear (sample-level) | unclear | 0.00048 |
| 1691 | sample | Sitting | 100% | 7.03% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.086 | 0.088 | -0.00 | no | unclear (sample-level) | unclear | 0.00014 |
| 1845 | sample | Walking | 86% | 0.73% | 0.81 | 21 | random | level[grav_x,whole] | 0.086 | 0.088 | -0.02 | no | unclear (sample-level) | unclear | 0.00013 |
| 342 | sample | Downstairs | 96% | 0.30% | 0.79 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.085 | 0.088 | -0.11 | no | unclear (sample-level) | unclear | 0.00185 |
| 395 | sample | Standing | 99% | 3.95% | 0.96 | 16 | random | grav_pitch[gravity,whole] | 0.085 | 0.088 | -0.10 | no | unclear (sample-level) | unclear | 0.00020 |
| 517 | sample | Upstairs | 99% | 0.66% | 0.79 | 21 | random | grav_roll[gravity,whole] | 0.085 | 0.088 | -0.07 | no | unclear (sample-level) | unclear | 0.00113 |
| 2037 | sample | Downstairs | 96% | 1.14% | 0.84 | 21 | high-enrichment | grav_pitch[gravity,whole] | 0.085 | 0.088 | -0.12 | no | unclear (sample-level) | unclear | 0.00243 |
| 239 | sample | Downstairs | 91% | 1.08% | 0.88 | 21 | random | spread[gyro_norm,whole] | 0.084 | 0.088 | +0.25 | no | unclear (sample-level) | unclear | 0.00012 |
| 1535 | sample | Standing | 93% | 6.68% | 0.86 | 21 | frequent | grav_roll[gravity,whole] | 0.084 | 0.088 | -0.06 | no | unclear (sample-level) | unclear | 0.00027 |
| 840 | sample | Downstairs | 95% | 0.30% | 0.77 | 20 | high-enrichment | level[body_gyro_x,whole] | 0.083 | 0.088 | +0.25 | no | unclear (sample-level) | unclear | 0.00018 |
| 852 | sample | Downstairs | 96% | 0.76% | 0.87 | 21 | high-enrichment | level[grav_x,whole] | 0.082 | 0.088 | -0.03 | no | unclear (sample-level) | unclear | 0.00240 |
| 194 | sample | Downstairs | 95% | 0.74% | 0.77 | 21 | high-enrichment | level[body_gyro_x,whole] | 0.080 | 0.088 | +0.22 | no | unclear (sample-level) | unclear | 0.00018 |
| 534 | sample | Sitting | 100% | 6.75% | 0.94 | 21 | frequent | grav_roll[gravity,whole] | 0.080 | 0.088 | +0.02 | no | unclear (sample-level) | unclear | 0.00024 |
| 648 | sample | Sitting | 100% | 6.48% | 0.93 | 21 | frequent | grav_roll[gravity,whole] | 0.080 | 0.088 | -0.02 | no | unclear (sample-level) | unclear | 0.00016 |
| 1041 | sample | Standing | 99% | 6.75% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.080 | 0.088 | +0.02 | no | unclear (sample-level) | unclear | 0.00012 |
| 1076 | sample | Sitting | 100% | 7.39% | 0.96 | 21 | frequent | grav_roll[gravity,whole] | 0.080 | 0.088 | -0.04 | no | unclear (sample-level) | unclear | 0.00016 |
| 1443 | sample | Standing | 100% | 2.67% | 0.95 | 14 | random | grav_roll[gravity,whole] | 0.080 | 0.088 | +0.12 | no | unclear (sample-level) | unclear | 0.00017 |
| 1482 | sample | Laying | 100% | 0.42% | 0.92 | 16 | random | level[grav_x,whole] | 0.080 | 0.088 | -0.05 | no | unclear (sample-level) | unclear | 0.00027 |
| 1987 | sample | Downstairs | 97% | 0.50% | 0.88 | 21 | high-enrichment | level[body_gyro_x,whole] | 0.080 | 0.088 | -0.25 | no | unclear (sample-level) | unclear | 0.00037 |
| 801 | sample | Laying | 100% | 4.26% | 0.93 | 16 | random | level[grav_x,whole] | 0.079 | 0.088 | -0.16 | no | unclear (sample-level) | unclear | 0.00023 |
| 1944 | sample | Standing | 94% | 6.86% | 0.92 | 21 | frequent | grav_roll[gravity,whole] | 0.079 | 0.088 | -0.10 | no | unclear (sample-level) | unclear | 0.00013 |
| 635 | sample | Walking | 94% | 1.02% | 0.82 | 21 | random | grav_roll[gravity,whole] | 0.078 | 0.088 | +0.04 | no | unclear (sample-level) | unclear | 0.00194 |
| 418 | sample | Sitting | 100% | 6.11% | 0.95 | 20 | random | grav_roll[gravity,whole] | 0.077 | 0.088 | +0.13 | no | unclear (sample-level) | unclear | 0.00017 |
| 464 | sample | Sitting | 100% | 5.79% | 0.94 | 17 | random | grav_pitch[gravity,whole] | 0.077 | 0.088 | +0.09 | no | unclear (sample-level) | unclear | 0.00034 |
| 1366 | sample | Downstairs | 97% | 0.27% | 0.73 | 21 | high-enrichment | grav_pitch[gravity,whole] | 0.076 | 0.088 | +0.04 | no | unclear (sample-level) | unclear | 0.00031 |
| 1398 | sample | Downstairs | 94% | 0.41% | 0.89 | 21 | random | grav_roll[gravity,whole] | 0.076 | 0.088 | +0.07 | no | unclear (sample-level) | unclear | 0.00024 |
| 1488 | sample | Downstairs | 88% | 1.51% | 0.68 | 21 | random | p2p[gyro_norm,whole] | 0.076 | 0.088 | +0.29 | no | unclear (sample-level) | unclear | 0.00006 |
| 1667 | sample | Downstairs | 97% | 0.47% | 0.92 | 21 | high-enrichment | grav_pitch[gravity,whole] | 0.075 | 0.088 | -0.11 | no | unclear (sample-level) | unclear | 0.00304 |
| 1992 | sample | Downstairs | 96% | 0.84% | 0.88 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.075 | 0.088 | +0.18 | no | unclear (sample-level) | unclear | 0.00121 |
| 1579 | sample | Downstairs | 97% | 0.73% | 0.87 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.074 | 0.088 | -0.10 | no | unclear (sample-level) | unclear | 0.00064 |
| 1617 | sample | Downstairs | 95% | 0.52% | 0.88 | 21 | high-enrichment | level[body_gyro_x,whole] | 0.074 | 0.088 | +0.24 | no | unclear (sample-level) | unclear | 0.00007 |
| 897 | sample | Downstairs | 85% | 0.48% | 0.91 | 21 | random | grav_pitch[gravity,whole] | 0.070 | 0.088 | -0.12 | no | unclear (sample-level) | unclear | 0.00051 |
| 1773 | sample | Standing | 98% | 6.66% | 0.94 | 21 | frequent | level[body_gyro_x,whole] | 0.070 | 0.088 | +0.25 | no | unclear (sample-level) | unclear | 0.00017 |
| 578 | token | Downstairs | 96% | 0.25% | 0.56 | 19 | high-enrichment | acf_peak[grav_x,long] | 0.069 | 0.069 | +0.03 | no | unclear | unclear |  |
| 1998 | sample | Standing | 96% | 7.62% | 0.87 | 21 | frequent | level[body_gyro_x,whole] | 0.069 | 0.088 | +0.24 | no | unclear (sample-level) | unclear | 0.00017 |
| 552 | sample | Standing | 91% | 0.22% | 0.93 | 18 | random | grav_roll[gravity,whole] | 0.068 | 0.088 | -0.09 | no | unclear (sample-level) | unclear | 0.00004 |
| 1746 | sample | Downstairs | 96% | 0.65% | 0.84 | 21 | high-enrichment | level[body_gyro_x,whole] | 0.067 | 0.088 | -0.19 | no | unclear (sample-level) | unclear | 0.00109 |
| 782 | sample | Standing | 99% | 7.14% | 0.93 | 21 | frequent | level[body_gyro_x,whole] | 0.066 | 0.088 | +0.25 | no | unclear (sample-level) | unclear | 0.00020 |
| 1663 | sample | Downstairs | 95% | 0.40% | 0.93 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.064 | 0.088 | +0.01 | no | unclear (sample-level) | unclear | 0.00046 |
| 1815 | sample | Downstairs | 95% | 0.60% | 0.86 | 21 | high-enrichment | grav_pitch[gravity,whole] | 0.063 | 0.088 | -0.04 | no | unclear (sample-level) | unclear | 0.00087 |
| 531 | sample | Standing | 99% | 3.95% | 0.94 | 18 | random | axis_corr_xz[body_acc,whole] | 0.062 | 0.088 | +0.24 | no | unclear (sample-level) | unclear | 0.00042 |
| 1263 | sample | Downstairs | 95% | 2.16% | 0.60 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.061 | 0.088 | -0.10 | no | unclear (sample-level) | unclear | 0.00010 |
| 1400 | sample | Downstairs | 97% | 0.75% | 0.88 | 21 | high-enrichment | grav_roll[gravity,whole] | 0.061 | 0.088 | +0.08 | no | unclear (sample-level) | unclear | 0.00093 |
| 558 | sample | Downstairs | 95% | 0.47% | 0.84 | 21 | high-enrichment | grav_pitch[gravity,whole] | 0.060 | 0.088 | +0.10 | no | unclear (sample-level) | unclear | 0.00031 |
| 1657 | sample | Standing | 99% | 6.68% | 0.94 | 21 | frequent | grav_roll[gravity,whole] | 0.055 | 0.088 | -0.00 | no | unclear (sample-level) | unclear | 0.00016 |
| 1533 | sample | Standing | 99% | 6.72% | 0.93 | 21 | frequent | level[grav_x,whole] | 0.054 | 0.088 | +0.01 | no | unclear (sample-level) | unclear | 0.00017 |

### Run settings

| Setting | Value |
| --- | --- |
| On threshold | 5% of the 99th-percentile non-zero value |
| Sample-level | ICC above 0.6 |
| Minimum evidence | on in at least 10 labeling subjects / 5 checking subjects |
| Bins, null runs, bootstrap | 10 equal-count bins, 200 runs per pool, 1,000 subject resamples |
| Centring | within-window ranks (pilot decision) |
| Confidence (sample-level) | clear: \|Spearman\| ≥ 0.3 and passes held-out; partial: \|Spearman\| 0.2 to 0.3 |
| Gait-cycle settings | cycle_dev on acc_norm, gyro_norm, body_acc_x, body_gyro_x; min. autocorrelation 0.2; lag ±8 steps |
| Run timings | Step 6: 108 s, Step 7: 137 s, Step 11: 198 s, total 901 s |

### Output files

| File | Contents |
| --- | --- |
| label_table.csv | Draft labels for the 200 latents (confidence column predates the fix) |
| latent_results.csv | Scores, bars and best properties per analysed latent |
| latent_summary.csv | Firing rate, ICC, class, subjects and category for all 2,048 latents |
| scores_label.csv | MI and AUROC of latent 578 against every property |
| property_list.csv | All 177 token-level properties with window, matching and feature |
| baselines.csv, ablation.csv | Neuron / random-direction scores; ablation effects |
| bars.json, settings.json, scope.json | Bars, frozen settings, scope and SAE choice |
| token_table_label/check.csv.gz | One row per token with labels, chain and validity flags |
| overview/, pages/, pages_blind/ | 6 overview plots, 200 latent pages, 20 blind pages + template |
