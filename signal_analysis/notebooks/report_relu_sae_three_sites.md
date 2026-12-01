*SAE signal-property analysis · results report · 3 sites*

# What three ReLU SAEs encode: Vanilla UCI HAR, Vanilla PEMS-SF and GTN UCI HAR

This report collects the full analysis runs (Steps 1 to 12) for three trained ReLU SAEs. It replaces the single-site report `report_vanilla_UCIHAR_layer2`, which is kept for its full 200-latent appendix. The Vanilla UCI HAR run was repeated with the same SAE and gives the same results; the Vanilla PEMS-SF and GTN UCI HAR results are new.

| Site | Model and layer | Data | SAE used | Classifier accuracy (checking split) |
| --- | --- | --- | --- | --- |
| Vanilla · UCI HAR · L2 | Vanilla transformer, 3 blocks, d_model 128; output of block 2 | 10,299 windows × 128 steps (2.56 s), 9 motion channels, 6 activities | 2,048 latents (16×), `sae_best.pt` | 89.7% |
| Vanilla · PEMS-SF · L2 | Vanilla transformer, 3 blocks, d_model 128 (522,119 parameters); output of block 2 | 440 days × 144 steps (10 min), 963 road sensors, 7 days of the week | 1,024 latents (8×), `sae_best.pt` | 77.5% |
| GTN · UCI HAR · L4 channel | GTN, channel tower, 8 blocks, d_model 512; output of block 4 | same as UCI HAR above; **one token = one whole channel** (9 per window) | 2,048 latents (4×), `sae_best.pt` | 90.9% |

All three runs used the frozen settings from the pilot (version 1.2: 200 null runs, 1,000 bootstrap resamples, within-sample rank centring). All capture checks passed at every site.

## Summary

- **The three SAEs are sound reconstructions.** Validation variance explained, recomputed in Step 1, matches the training logs exactly: 0.903 (Vanilla UCI HAR), 0.841 (Vanilla PEMS-SF) and 0.919 (GTN UCI HAR), with almost no dead latents. Redundancy differs a lot: 85%, 28% and 99% of latents have a near-copy.
- **On UCI HAR, both models organise this layer by window and activity, and inside an activity they track orientation.** In the Vanilla model 2,046 of 2,048 latents are constant through a window; 38 sample-level labels pass, 29 of them on the direction of gravity, and all 38 hold on 9 new subjects. In the GTN channel tower the best property is overwhelmingly a channel's mean **level** (71 of 102 passing labels), which on the total-acceleration channels is the gravity component on that axis, the same orientation signal seen through a different tokenisation.
- **PEMS-SF is different: most latents change through the day, but what they follow is mostly time of day and day of week.** 875 of 1,024 latents are token-level. 41 token-level latents clear their bar, but 25 of them follow the phase of the daily traffic cycle, which is close to a clock, and 27 of the 41 fail the position check. Every one of the 41 is tied with its runner-up property, and only 4 pass the multivariate check. The clearest results are two sample-level latents for Mondays (392 and 174) that track how busy that Monday was.
- **One causal confirmation.** Latent 492 (PEMS-SF, Tuesdays, rises when sensor group 0 drops over about an hour) passed the Step 12 edit test: removing the pattern from real inputs lowers the latent, injecting it raises it with a monotone dose response, and both effects exceed sham edits. This is the first label in the project confirmed by editing inputs.
- **No single latent matters to the model.** Ablating each of 199 (UCI HAR) and 64 (PEMS-SF) first-round latents changed the logits by at most 0.004 on average and flipped no prediction. The GTN ablation and edit tests did not run because the GTN code was not attached.
- **Neurons and random directions score as well as the SAE latents** at all three sites (section 6). The signal information is in the layer, but the SAEs have not given it cleaner latents than the model's own neurons.
- **Labels are mostly provisional.** Final confidences: Vanilla UCI HAR 26 clear, 7 partial, 5 unclear (after correcting a bug that is still in this run, section 7); Vanilla PEMS-SF 2 clear, 4 partial; GTN UCI HAR 0 clear, 11 partial. All of these are still "pending plots": a manual review of the latent pages is the next step.

## 1. Results at a glance

| Measure | Vanilla · UCI HAR · L2 | Vanilla · PEMS-SF · L2 | GTN · UCI HAR · L4 channel |
| --- | ---: | ---: | ---: |
| Variance explained (validation) | 0.903 | 0.841 | 0.919 |
| Active latents per token (L0) | 42.9 | 32.2 | 83.4 |
| Dead latents | 0.2% | 0% | 1.2% |
| Near-duplicate latents | 1,750 (85%) | 285 (28%) | 2,021 (99%) |
| Latent categories: token-level / sample-level / too rare / dead | 2 / 1,886 / 160 / 0 | 875 / 63 / 86 / 0 | 1,293 / 730 / 2 / 23 |
| First round: token-level / sample-level | 1 / 199 | 177 / 23 | 82 / 118 |
| Above the bar: token-level / sample-level | 0 / 38 | 41 / 9 | 14 / 88 |
| Token-level labels passing held-out check | – | 26 of 41 | 12 of 14 |
| Sample-level labels passing held-out check | 38 of 38 | 8 of 9 | 88 of 88 |
| Confidence: clear / partial (pending plots) | 26 / 7 | 2 / 4 | 0 / 11 |
| Edit test (Step 12) | none eligible | 1 latent: **responds** | skipped (no GTN code) |
| Ablation: largest mean \|Δlogit\|, prediction flips | 0.0040, 0 | 0.0031, 0 | skipped |

## 2. How to read the results

The method is the same at every site; see the earlier report for the full description. In short:

- **Token-level latents** change within a sample. They are scored by mutual information (MI) between the latent and each signal property, comparing on-tokens with matched off-tokens. The **bar** is the 95th percentile of the best MI over all properties in 200 shuffled runs, so clearing it means the relation is unlikely to be chance even after trying every property.
- **Sample-level latents** are nearly constant through a sample (ICC above 0.6). Each sample becomes one point, ranked within its class, so the question is what the latent tracks *among* samples of the same class. A latent passes when both MI and Spearman beat their shuffle bars.
- **Step 11** then checks the traps: class, unit (subject or day), position, window edges, correlated properties (multivariate), and repeats the test on the held-out split.

Two things differ between the sites:

| | Vanilla UCI HAR | Vanilla PEMS-SF | GTN UCI HAR channel |
| --- | --- | --- | --- |
| A token is | one time step (20 ms) | one 10-minute step of a day | one whole channel (128 steps) |
| Position means | time in the window | time of day | which of the 9 channels |
| Unit for bootstraps and checks | subject (21 labeling, 9 checking) | day (267 labeling, 173 checking) | subject (21 / 9) |
| Channels used for properties | acc and gyro magnitudes, body acc x, body gyro x, gravity x | mean and spread of occupancy over all 963 sensors, and the mean of 4 sensor groups (`cluster_0` to `cluster_3`) | the token's own channel |
| Properties | 177 token-level, 87 whole-window | 214 token-level, 102 whole-day | 16 whole-series |

## 3. Vanilla · UCI HAR · layer 2

**This run reproduces the earlier report exactly.** The training notebook was re-run with the same settings and seed, so `sae_best.pt` is the same SAE (variance explained 0.9033, 1,750 near-duplicates), and every result below matches the earlier run: same bars, same 38 labels, same ablation numbers.

- **Census.** 1,886 sample-level, 160 too rare, 2 token-level. Median class purity 98.5%: almost every latent belongs to one activity.
- **38 sample-level labels**, all passing on the 9 held-out subjects. Best property: `grav_roll` 25, `level[body_gyro_x]` 6, `grav_pitch` 4, `level[grav_x]` 2, `p2p[gyro_norm]` 1. |Spearman| 0.26 to 0.52.
- **The one token-level latent analysed (578, walking downstairs)** reaches MI 0.0686 against a bar of 0.0690, on a property that is probably degenerate (`acf_peak[grav_x,long]`). No token-level label.
- **Ablation**: median mean |Δlogit| 0.00024, largest 0.0040 (latent 1026), no prediction flips on 512 windows.
- **Confidence bug still present in this run** (section 7). Corrected values: 26 clear, 7 partial, 5 unclear, all pending plots.

![Firing rate, ICC and position entropy of all 2,048 Vanilla UCI HAR latents](report_relu_sae_three_sites_files/vu_overview_categories.png)

*Figure: Vanilla UCI HAR. Left: firing rate per latent; middle: ICC, with 2,046 latents above the 0.6 line (sample-level); right: position entropy, all near 1 (no latent prefers a time position).*

![Page for latent 1898](report_relu_sae_three_sites_files/vu_page_1898.png)

*Figure: Latent 1898 fires only when laying and, among laying windows, is higher when the roll angle is lower (Spearman −0.52, MI 0.395 bits), the strongest relation at this site.*

## 4. Vanilla · PEMS-SF · layer 2

### 4.1 Setup

Each sample is one day of occupancy from 963 freeway sensors in the San Francisco Bay Area, at 144 ten-minute steps; the class is the day of the week (day1 = Monday to day7 = Sunday). The [CLS] token is dropped, so token *p* is time step *p*. Labels are built on 267 days and checked on 173 other days. Because 963 sensors are too many to score one by one, properties are measured on six summary channels: mean occupancy over all sensors (`occ_mean`), its spread across sensors (`occ_spread`), and the mean of four sensor groups (`cluster_0` to `cluster_3`). Windows are short (7 steps, about 1.2 h), medium (19, 3.2 h), long (37, 6.2 h), spectral (73, 12.2 h) and the whole day. All token-level properties use **cross matching**: off-tokens come from the same time of day on another day of the same class.

The SAE (1,024 latents, 8×) explains 84.1% of the variance with about 32 active latents per token, has no dead latents, and 285 near-duplicates (28%), far fewer than at the UCI HAR sites.

### 4.2 The 1,024 latents

| Category | Latents |
| --- | ---: |
| Token-level | 875 |
| Too rare | 86 |
| Sample-level | 63 |
| Position-preferring (flag) | 315 |

This is the opposite of UCI HAR: most latents change through the day. 315 latents are flagged as preferring particular times of day. The first round took 177 token-level and 23 sample-level latents; by main day: Monday 67, Tuesday 37, Thursday 26, Saturday 25, Friday 22, Wednesday 18, Sunday 5.

![Firing rate, ICC and position entropy of all 1,024 PEMS-SF latents](report_relu_sae_three_sites_files/vp_overview_categories.png)

*Figure: Vanilla PEMS-SF. Unlike UCI HAR, most latents have ICC below 0.6 (token-level), and many have low position entropy: they fire at particular times of day.*

### 4.3 Token-level latents: 41 above the bar, none clean

The bars for the nine token pools ranged from 0.127 to 0.232 bits. **41 of 177 token-level latents cleared their bar.** Their best properties:

| Best property | Latents | What it measures |
| --- | ---: | --- |
| `phase[cluster_3,point]`, `phase[cluster_1,point]` | 15 + 10 | phase of the dominant daily oscillation of that sensor group at this step |
| `level[...]` (short, medium or long window) | 12 | average occupancy around the step, mostly groups 1 and 3 |
| `value[cluster_1,point]` | 3 | occupancy of group 1 at the step |
| `line_r2[cluster_3,long]` | 1 | how straight the 6-hour trend is |

Three things weaken these labels:

1. **All 41 are tied with their runner-up.** The runner-up is usually the same feature on the other sensor group or a neighbouring window, so the label cannot say which one the latent follows.
2. **Phase is close to a clock.** The phase property is computed from the dominant frequency of the whole day, so at a given step it differs between days only by a small shift. 18 of the 25 phase latents fail the position check: what they encode is largely *time of day*.
3. **Correlated properties.** Only 4 of 41 pass the multivariate check (the label property adds information beyond its correlated neighbours), and 15 fail the class check.

On the 173 held-out days, 26 of 41 pass (same direction for 33). Only latent 492 ends with a confidence above "unclear".

| Latent | Day | Best property | Direction | MI | Bar | Runner-up | Held-out | Time of day | Day check | Multivariate | Confidence |
| ---: | --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- |
| 900 | Tue | `level[cluster_3,medium]` | lower | 0.258 | 0.232 | `level[cluster_3,long]` | fail | fail | pass | fail | unclear |
| 492 | Tue | `level[cluster_0,short]` | lower | 0.238 | 0.217 | `level[occ_mean,medium]` | pass | pass | pass | pass | partial (pending plots) |
| 134 | Fri | `phase[cluster_3,point]` | – | 0.236 | 0.147 | `phase[cluster_1,point]` | fail | fail | pass | fail | unclear |
| 789 | Mon | `phase[cluster_1,point]` | – | 0.232 | 0.189 | `phase[cluster_3,point]` | pass | pass | fail | fail | unclear |
| 333 | Fri | `phase[cluster_3,point]` | – | 0.228 | 0.147 | `phase[cluster_1,point]` | pass | fail | pass | fail | unclear |
| 186 | Mon | `level[cluster_3,long]` | lower | 0.220 | 0.217 | `level[cluster_3,medium]` | fail | fail | pass | pass | unclear |
| 503 | Thu | `value[cluster_1,point]` | lower | 0.217 | 0.194 | `level[cluster_3,short]` | pass | fail | pass | fail | unclear |
| 298 | Thu | `value[cluster_1,point]` | lower | 0.212 | 0.194 | `level[cluster_1,short]` | pass | fail | pass | fail | unclear |
| 827 | Thu | `level[cluster_1,short]` | lower | 0.212 | 0.194 | `value[cluster_1,point]` | pass | fail | pass | fail | unclear |
| 910 | Sat | `level[cluster_3,medium]` | lower | 0.209 | 0.189 | `level[occ_mean,medium]` | pass | pass | fail | fail | unclear |
| 634 | Tue | `level[cluster_1,long]` | lower | 0.206 | 0.189 | `level[occ_mean,long]` | pass | pass | pass | fail | unclear |
| 820 | Thu | `level[occ_mean,long]` | lower | 0.199 | 0.194 | `level[cluster_2,long]` | pass | pass | pass | fail | unclear |
| 841 | Wed | `level[cluster_3,medium]` | lower | 0.194 | 0.189 | `level[cluster_3,short]` | fail | fail | pass | fail | unclear |
| 711 | Wed | `value[cluster_1,point]` | lower | 0.191 | 0.189 | `level[cluster_1,short]` | pass | fail | pass | fail | unclear |
| 137 | Mon | `level[cluster_3,short]` | lower | 0.190 | 0.138 | `level[cluster_3,long]` | fail | fail | pass | fail | unclear |
| 924 | Sat | `phase[cluster_3,point]` | – | 0.180 | 0.138 | `phase[cluster_1,point]` | pass | fail | fail | fail | unclear |
| 256 | Tue | `phase[cluster_3,point]` | – | 0.178 | 0.147 | `phase[cluster_1,point]` | fail | fail | pass | fail | unclear |
| 74 | Fri | `phase[cluster_1,point]` | – | 0.175 | 0.138 | `phase[cluster_3,point]` | pass | pass | pass | pass | unclear |
| 738 | Mon | `phase[cluster_1,point]` | – | 0.170 | 0.147 | `phase[cluster_3,point]` | pass | pass | fail | – | unclear |
| 251 | Thu | `phase[cluster_3,point]` | – | 0.168 | 0.147 | `phase[cluster_1,point]` | fail | fail | pass | fail | unclear |
| 804 | Sat | `phase[cluster_1,point]` | – | 0.167 | 0.127 | `phase[cluster_3,point]` | fail | fail | fail | fail | unclear |
| 712 | Thu | `phase[cluster_3,point]` | – | 0.166 | 0.138 | `phase[cluster_1,point]` | pass | pass | pass | fail | unclear |
| 495 | Mon | `phase[cluster_1,point]` | – | 0.160 | 0.147 | `phase[cluster_3,point]` | pass | fail | fail | – | unclear |
| 625 | Mon | `phase[cluster_3,point]` | – | 0.158 | 0.127 | `phase[cluster_1,point]` | fail | pass | fail | – | unclear |
| 696 | Mon | `phase[cluster_3,point]` | – | 0.157 | 0.147 | `phase[cluster_1,point]` | pass | fail | fail | fail | unclear |
| 103 | Sun | `level[cluster_3,medium]` | lower | 0.153 | 0.138 | `level[cluster_3,short]` | fail | pass | pass | fail | unclear |
| 461 | Sat | `phase[cluster_3,point]` | – | 0.152 | 0.147 | `phase[cluster_1,point]` | pass | fail | fail | fail | unclear |
| 345 | Mon | `phase[cluster_3,point]` | – | 0.150 | 0.147 | `level[cluster_3,long]` | pass | fail | fail | – | unclear |
| 68 | Tue | `phase[cluster_1,point]` | – | 0.149 | 0.127 | `phase[cluster_3,point]` | fail | fail | pass | pass | unclear |
| 437 | Wed | `phase[cluster_3,point]` | – | 0.147 | 0.138 | `phase[cluster_1,point]` | pass | fail | pass | fail | unclear |
| 999 | Thu | `level[cluster_3,long]` | higher | 0.147 | 0.133 | `slope[cluster_3,long]` | pass | pass | pass | fail | unclear |
| 878 | Sat | `phase[cluster_1,point]` | – | 0.147 | 0.138 | `phase[cluster_3,point]` | fail | fail | fail | fail | unclear |
| 75 | Sat | `phase[cluster_1,point]` | – | 0.146 | 0.138 | `phase[cluster_3,point]` | pass | fail | fail | fail | unclear |
| 786 | Thu | `phase[cluster_3,point]` | – | 0.142 | 0.133 | `phase[cluster_1,point]` | pass | fail | pass | fail | unclear |
| 518 | Tue | `phase[cluster_1,point]` | – | 0.141 | 0.133 | `phase[cluster_3,point]` | fail | fail | pass | – | unclear |
| 966 | Mon | `level[cluster_3,long]` | lower | 0.141 | 0.133 | `phase[cluster_1,point]` | fail | pass | pass | fail | unclear |
| 701 | Wed | `phase[cluster_3,point]` | – | 0.139 | 0.138 | `phase[cluster_1,point]` | fail | pass | pass | fail | unclear |
| 889 | Sat | `phase[cluster_1,point]` | – | 0.138 | 0.138 | `phase[cluster_3,point]` | pass | pass | fail | fail | unclear |
| 27 | Sat | `phase[cluster_3,point]` | – | 0.135 | 0.127 | `phase[cluster_1,point]` | pass | fail | fail | fail | unclear |
| 919 | Fri | `line_r2[cluster_3,long]` | lower | 0.133 | 0.127 | `level[cluster_0,short]` | pass | fail | pass | fail | unclear |
| 336 | Sat | `phase[cluster_3,point]` | – | 0.130 | 0.127 | `phase[cluster_1,point]` | pass | fail | fail | fail | unclear |

*"Direction" is the sign of the Spearman correlation between the latent and the property (phase is an angle, so it has none). "Held-out", "Time of day", "Day" and "Multivariate" are the Step 11 checks: pass on the 173 checking days; not explained by position; not explained by class; adds information beyond correlated properties.*

### 4.4 Latent 492: the first label confirmed by editing inputs

Latent 492 fires on 3.1% of tokens, mostly on Tuesdays, across 266 days. It is higher when sensor group 0's occupancy over the surrounding hour is lower (Spearman −0.46, MI 0.238 against a bar of 0.217, best-bin AUROC 0.79). It passes the held-out, position, class and multivariate checks, but its best property is tied with `level[occ_mean,medium]`, so its confidence is "partial (pending plots)".

Step 12 edited 400 real inputs along this property:

| Test | Real edit | Sham edit | Result |
| --- | ---: | ---: | --- |
| Remove the pattern | −0.039 | −0.022 | latent drops more than sham |
| Inject at 0.25 / 0.5 / 1.0 | +0.006 / +0.011 / +0.022 | −0.003 / −0.007 / −0.014 | rises, monotone with dose |
| Transplant from high / low tokens | +0.096 / −0.825 | – | follows the transplanted pattern |

**Verdict: responds** (removal lowers, injection raises, beyond sham). The effects are small in absolute terms, but they are in the right direction at every dose. Because the property is tied with the all-sensor average over the same window, the safest reading is "a Tuesday latent that rises when traffic drops over about an hour", not specifically group 0.

### 4.5 Sample-level latents: two clear Monday latents

The sample-level bars were MI 0.398 bits and |Spearman| 0.205 (the MI bar is high because there are only 267 labeling days). **9 of 23 cleared both**, 8 of them Monday latents. 8 passed on the held-out days.

| Latent | Day | Best whole-day property | Direction | MI | Spearman | Tied | Held-out | Confidence |
| ---: | --- | --- | --- | ---: | ---: | --- | --- | --- |
| 392 | Mon | `level[cluster_1,whole]` | lower | 0.763 | -0.59 |  | pass | clear (pending plots) |
| 977 | Mon | `level[cluster_2,whole]` | higher | 0.716 | +0.35 | yes | pass | unclear |
| 174 | Mon | `seasonal_amp[occ_spread,whole]` | lower | 0.678 | -0.40 |  | pass | clear (pending plots) |
| 807 | Mon | `roughness[cluster_1,whole]` | lower | 0.635 | -0.43 | yes | pass | unclear |
| 312 | Mon | `level[cluster_2,whole]` | lower | 0.611 | -0.22 |  | fail | unclear |
| 188 | Mon | `band_3-6cpd[cluster_0,whole]` | higher | 0.596 | +0.25 | yes | pass | unclear |
| 24 | Mon | `seasonal_amp[cluster_3,whole]` | higher | 0.565 | +0.28 |  | pass | partial (pending plots) |
| 30 | Sat | `dom_amp[cluster_1,whole]` | higher | 0.560 | +0.28 |  | pass | partial (pending plots) |
| 448 | Mon | `dom_amp[cluster_2,whole]` | higher | 0.526 | +0.26 |  | pass | partial (pending plots) |

![Page for latent 392](report_relu_sae_three_sites_files/vp_page_392.png)

*Figure: Latent 392 fires almost only on Mondays (top middle). Among Mondays, it is higher when sensor group 1 is less busy over the whole day (Spearman −0.59, MI 0.763 bits; bottom left). A separate cluster of Mondays with very low group-1 occupancy and high latent values stands out at the top left; these may be holidays, which was not checked.*

### 4.6 Ablation

Removing each of the 64 ablated first-round latents changed the logits by a median of 0.00057 and at most 0.0031 (latent 74), with no prediction flips. As at UCI HAR, no single latent is needed by the model.

## 5. GTN · UCI HAR · layer 4 · channel tower

### 5.1 Setup

The GTN has two towers. In the channel tower each of the 9 sensor channels is one token: its whole 128-step series is mapped to a 512-number vector, with no positional encoding, and attention mixes the 9 channels. So a token here has no time axis, and "position" means *which channel*. Each token is described by 16 whole-series properties of its own channel (level, spread, peak-to-peak, dominant amplitude, slope, trend fit, roughness, five frequency bands, dominant frequency, spectral entropy, autocorrelation peak and cycle strength). Matching is across windows on the same channel.

The SAE (2,048 latents, 4×) explains 91.9% of the variance with about 83 active latents per token (out of only 9 tokens per window). 2,021 of its 2,048 latents (99%) have a near-copy, the most redundant dictionary of the three.

### 5.2 The 2,048 latents

| Category | Latents |
| --- | ---: |
| Token-level (varies across the 9 channels) | 1,293 |
| Sample-level (same on all 9 channels of a window) | 730 |
| Dead | 23 |
| Too rare | 2 |
| Channel-preferring (flag) | 549 |

The first round took 82 token-level and 118 sample-level latents, weighted toward walking upstairs (74) and laying (52).

![Firing rate, ICC and channel entropy of all 2,048 GTN latents](report_relu_sae_three_sites_files/gu_overview_categories.png)

*Figure: GTN UCI HAR channel tower. The right panel's "position" is the channel: 549 latents prefer particular channels.*

### 5.3 What the latents follow: the level of a channel

Across all 102 passing labels, the best property is a channel's **level** (its mean over the 2.56 s window) for 71, its **spread** for 25, and roughness or dominant amplitude for 6. On the three total-acceleration channels, the level is the gravity component on that axis, so it measures how the phone is oriented. On the body-gyroscope channels it is the average rotation rate. These are the same two quantities the Vanilla model's latents follow (section 3), now seen one channel at a time.

### 5.4 Token-level latents: 14 above the bar

The token-level bars ranged from 0.160 to 0.274 bits. **14 of 82 cleared their bar**: level 10, roughness 3, spread 1. 12 of 14 pass on the 9 held-out subjects, 12 pass the class check and 6 pass the channel check (the other 8 are partly explained by which channel they fire on). Only latent 867 passes the multivariate check. Two latents end as "partial (pending plots)": 1534 and 867.

| Latent | Activity | Best property | Direction | MI | Bar | Tied | Held-out | Channel check | Activity check | Multivariate | Confidence |
| ---: | --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- |
| 1760 | Upstairs | `level[channel,series]` | lower | 0.409 | 0.252 |  | pass | pass | pass | fail | unclear |
| 1534 | Upstairs | `level[channel,series]` | higher | 0.307 | 0.274 |  | pass | pass | pass | fail | partial (pending plots) |
| 103 | Standing | `level[channel,series]` | higher | 0.302 | 0.262 |  | pass | pass | pass | fail | unclear |
| 1565 | Laying | `level[channel,series]` | higher | 0.302 | 0.252 |  | pass | pass | pass | fail | unclear |
| 1216 | Laying | `level[channel,series]` | higher | 0.278 | 0.252 |  | pass | pass | pass | fail | unclear |
| 1010 | Downstairs | `level[channel,series]` | higher | 0.237 | 0.201 |  | pass | fail | fail | fail | unclear |
| 867 | Standing | `level[channel,series]` | lower | 0.225 | 0.214 |  | pass | pass | pass | pass | partial (pending plots) |
| 603 | Walking | `level[channel,series]` | lower | 0.190 | 0.160 |  | pass | fail | pass | fail | unclear |
| 1336 | Sitting | `level[channel,series]` | lower | 0.186 | 0.180 |  | pass | fail | pass | fail | unclear |
| 1915 | Sitting | `roughness[channel,series]` | higher | 0.185 | 0.180 | yes | pass | fail | pass | fail | unclear |
| 198 | Walking | `level[channel,series]` | lower | 0.176 | 0.160 |  | pass | fail | pass | fail | unclear |
| 1317 | Laying | `roughness[channel,series]` | higher | 0.164 | 0.160 |  | fail | fail | pass | fail | unclear |
| 697 | Walking | `roughness[channel,series]` | higher | 0.145 | 0.214 | yes | pass | fail | pass | fail | unclear |
| 409 | Laying | `spread[channel,series]` | higher | 0.135 | 0.160 | yes | fail | fail | fail | fail | unclear |

![Page for latent 1760](report_relu_sae_three_sites_files/gu_page_1760.png)

*Figure: Latent 1760, the strongest token-level latent (MI 0.409 against a bar of 0.252; held-out MI 0.435). 67% of its activity is in walking upstairs, and it fires mainly on the total_acc_y, total_acc_z and body_gyro_x channels (panel 4). It is higher when the channel's level is lower (panel 12). Its matched AUROC of 0.35 and failed multivariate check keep it at "unclear".*

### 5.5 Sample-level latents: 88 weak but stable relations

For the channel tower, the sample-level path scores every channel token, so it has about 66,000 rows. The bars are therefore very low: MI 0.0078 bits and |Spearman| 0.092. **88 of 118 sample-level latents cleared both, and all 88 passed on the held-out subjects**, but the relations are weak: |Spearman| 0.10 to 0.24. Best property: level 61, spread 24, dominant amplitude 3. 9 reach "partial" (|Spearman| above 0.2); none is clear.

The 9 sample-level latents rated partial:

| Latent | Activity | Best property | Direction | MI | Spearman | Held-out | Confidence |
| ---: | --- | --- | --- | ---: | ---: | --- | --- |
| 120 | Upstairs | `level[channel,series]` | lower | 0.073 | -0.21 | pass | partial (pending plots) |
| 919 | Downstairs | `level[channel,series]` | lower | 0.069 | -0.22 | pass | partial (pending plots) |
| 1787 | Upstairs | `level[channel,series]` | lower | 0.068 | -0.20 | pass | partial (pending plots) |
| 917 | Upstairs | `level[channel,series]` | lower | 0.063 | -0.21 | pass | partial (pending plots) |
| 1896 | Standing | `spread[channel,series]` | lower | 0.060 | -0.22 | pass | partial (pending plots) |
| 1514 | Standing | `spread[channel,series]` | lower | 0.059 | -0.24 | pass | partial (pending plots) |
| 329 | Standing | `spread[channel,series]` | lower | 0.058 | -0.23 | pass | partial (pending plots) |
| 1175 | Standing | `spread[channel,series]` | lower | 0.057 | -0.22 | pass | partial (pending plots) |
| 1693 | Standing | `spread[channel,series]` | lower | 0.052 | -0.21 | pass | partial (pending plots) |

By main activity, the 88 are: Upstairs 54, Standing 16, Laying 8, Downstairs 6, Walking 2, Sitting 2.

The 9 tokens of a window are not independent. If the shuffle null permutes single tokens rather than whole windows, these bars are too lenient (section 7).

### 5.6 Causal tests

Step 12 and the ablation were skipped: the GTN model code (`module/transformer.py`, `module/encoder.py`, `dataset_process/common.py`) was not attached as a Kaggle input.

## 6. Neurons and random directions

At every site, 32 model neurons and 32 random directions were scored like latents, as a reference.

| Site | Latents: median best MI | Neurons: median (max) | Random directions: median (max) | Token bars |
| --- | ---: | ---: | ---: | --- |
| Vanilla UCI HAR | 0.069 (one latent) | 0.050 (0.079) | 0.053 (0.109) | 0.069 |
| Vanilla PEMS-SF | 0.134 | 0.144 (0.469) | 0.138 (0.441) | 0.127 to 0.232 |
| GTN UCI HAR channel | 0.135 | 0.160 (0.320) | 0.188 (0.427) | 0.160 to 0.274 |

![Real latents vs null vs neurons and random directions, PEMS-SF](report_relu_sae_three_sites_files/vp_baselines.png)

*Figure: Vanilla PEMS-SF. Left: best MI of each latent, the null runs, neurons and random directions; dotted lines are the pool bars. Several neurons and random directions score far above every latent. Right: most latents sit far below the diagonal, so most of their all-token MI comes from class or day rather than from the signal.*

![Real latents vs null vs neurons and random directions, GTN](report_relu_sae_three_sites_files/gu_baselines.png)

*Figure: The same comparison for the GTN channel tower.*

The pattern is the same at all three sites: the signal information is present in the layer, and neurons or random directions capture it at least as well as the SAE latents. The SAEs spend most of their capacity on class (activity or day), unit and position structure.

## 7. Problems found in these runs

> **Still present · Vanilla UCI HAR:** **The confidence column was not recomputed.** The fix is in the local `sae_analysis.py` (Step 11 now recomputes confidence when no token-level label exists), but this run still saved 33 "partial" and 5 "unclear", so the Kaggle code dataset still holds the old file. Re-upload `sae_analysis.py` to the code dataset. The corrected values are 26 clear, 7 partial, 5 unclear. The PEMS-SF and GTN runs are not affected because they have token-level labels, which trigger the recomputation.

> **Missing input · GTN:** **Edit tests and ablation did not run** because the GTN code was not attached. Attach `module/transformer.py`, `module/encoder.py` and `dataset_process/common.py` and re-run Step 12.

> **Design · PEMS-SF:** **The phase property mostly measures time of day.** 25 of the 41 token-level labels use it and 18 of those fail the position check. Either drop `phase` for PEMS-SF or score it after removing the average phase at each time step. Also, all 41 token-level labels are tied with their runner-up, because the two main sensor groups and neighbouring windows are highly correlated. Fewer, less correlated summary channels would make labels easier to tell apart.

> **Check needed · GTN:** **The sample-level bars may be too lenient.** With 9 non-independent channel tokens per window, a null that shuffles tokens instead of windows gives bars that are too low. The 88 sample-level labels (|Spearman| at most 0.24) should be treated as weak until the null is confirmed to shuffle whole windows.

> **Carried over · Vanilla UCI HAR:** `acf_peak[grav_x,long]` is probably degenerate and `grav_roll` wraps around at ±π (see the earlier report). Neither was changed.

> **Design · all sites:** The first round over-samples the smallest or most enriched class (walking downstairs, Monday, walking upstairs), and the SAEs are highly redundant at both UCI HAR sites (85% and 99% near-duplicates), which also explains why single-latent ablations do nothing.

## 8. Interpretation

**UCI HAR, two architectures, one answer.** Both the Vanilla transformer (time-step tokens) and the GTN channel tower (channel tokens) represent this middle layer mainly by activity, and within an activity mainly by orientation and average rotation. In the Vanilla model this appears as `grav_roll` and `grav_pitch` of whole windows; in the GTN it appears as the level of the total-acceleration and gyroscope channels. Fine time structure, such as individual steps, is not given its own latents in either SAE.

**PEMS-SF is organised by the clock and the calendar.** Most latents change through the day, but they mainly track where in the day a step falls and which day of the week it is. The signal-level relations that do survive concern how busy a sensor group is over one to several hours, and for whole days, how busy a Monday was. Latent 492 shows that such a relation can be causal: editing real inputs moves the latent as predicted.

**The SAEs are not yet better units than neurons.** At all three sites, neurons and random directions reach the same or higher MI with signal properties as the best latents, and no single latent matters to the model's output. The SAE dictionaries are faithful reconstructions but, at these settings, mostly carve the layer by class and unit.

## 9. Next steps

1. **Re-upload `sae_analysis.py`** to the Kaggle code dataset (confidence fix) and **attach the GTN code** for Step 12 and the ablation.
2. **Manual plot review** of all clear and partial labels (Vanilla UCI HAR 33, PEMS-SF 6, GTN 11) to turn "pending plots" into final confidences, starting with PEMS-SF 492, 392, 174 and GTN 1760, 1534, 867.
3. **PEMS-SF:** remove or detrend the `phase` property, check whether latent 392's high-value Mondays are holidays, and re-run.
4. **GTN:** confirm that the sample-level null shuffles whole windows; if it does not, fix it and re-score.
5. **Redundancy:** merge near-duplicate groups (or train with a smaller expansion) and ablate whole groups to test whether the orientation features matter to the model.
6. **Remaining sites:** run the same analysis on the other trained SAEs (GTN PEMS-SF L4 step and channel, GTN UCI HAR L4 step, TST-sup and TST-ft) for a full comparison.

## Glossary

- **Latent**: One of the SAE's learned features; 0 or positive at each token.
- **Token**: A time step (Vanilla models) or a whole channel (GTN channel tower).
- **Token-level / sample-level**: A latent that varies within a sample / stays nearly constant through it (ICC above 0.6).
- **ICC**: Share of a latent's variance that lies between samples.
- **MI**: Mutual information in bits between the latent and a property, on 10 equal-size bins.
- **Bar**: 95th percentile of the best score over all properties in 200 shuffled runs.
- **Spearman**: Rank correlation from −1 to 1; for sample-level latents, ranked within class.
- **Tied**: The runner-up property scores within 0.02 of the best, so the label cannot tell them apart.
- **Held-out check**: The test repeated on units (subjects or days) never used to build the label.
- **Multivariate check**: Whether the label property still predicts the latent after its correlated neighbours are accounted for.
- **Edit test**: Change a real input along the labeled property and check that the latent follows, compared with sham edits.
- **Ablation**: Remove a latent's contribution from the activations and re-run the model.
- **Near-duplicate**: A latent whose decoder direction has cosine above 0.9 with another latent's.
- **Clear / partial / unclear**: Draft confidence. Sample-level: clear needs |Spearman| ≥ 0.3, partial 0.2 to 0.3, plus a held-out pass and no tie. "Pending plots" means a person still has to confirm it from the latent page.
