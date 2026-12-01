# Running the signal-property analysis of the ReLU SAEs on Kaggle

> **v2 (centred SAEs):** `notebooks_centred/` holds the centred versions of these notebooks (double-centred activations, smaller dictionaries, bottom-up triggered averages, latent families). What changed, why, and how to run them: [`CENTRED_SAE_V2.md`](../CENTRED_SAE_V2.md). Re-upload the code dataset first: `sae_discover.py` and `sae_standard.py` are new, and `sae.py` / `sae_props.py` / `sae_scoring.py` / `sae_analysis.py` / `sae_edits.py` changed (old runs reproduce unchanged).

This folder implements the plan "Naming signal properties of SAE latents" (Steps 1-12, pilot, freeze, full run) for
the **ReLU SAEs** trained with `../sae.py`. There is one notebook per trained SAE, plus one pilot notebook.

| File | What it is |
|---|---|
| `sae_props.py` | Steps 1-6: settings, site and capture checks, SAE choice + variance-explained check, encoding, recording chains, latent summary, signal properties |
| `sae_scoring.py` | Steps 7, 10, 11: centring, MI, matched AUROC, nulls, pooled bars, step-down, sample-level path, layer-0 decomposition, multivariate check, confidence rules |
| `sae_analysis.py` | the per-site driver (`Analysis`): runs the steps, writes every table |
| `sae_pages.py` | Steps 8, 9, 11: overview plots, one page per latent, labeling-vs-checking scatter, blind pages, quiz |
| `sae_edits.py` | Step 12: removal / injection / sham / transplant tests; optional ablation |
| `make_analysis_notebooks.py` | writes the notebooks below; re-run it after changing a cell template |
| `notebooks/pilot_vanilla_UCIHAR_layer2.ipynb` | Part B: pilot, labeling split only, writes `frozen_settings.json` |
| `notebooks/analyze_<model>_<dataset>_layer<L>[_<tower>].ipynb` | Parts C + D for one SAE (29 notebooks) |
| `tests/` | local fixtures and an end-to-end notebook run (no Kaggle needed) |

Kaggle's menu names change from time to time. If a button below is named a little differently, look for the
closest match.

## 1. Make the code dataset (once)

Create a **private Dataset**, for example `sae-signal-code`, with these 6 files:

* `relu_sae/sae.py`
* `relu_sae/signal_analysis/sae_props.py`, `sae_scoring.py`, `sae_analysis.py`, `sae_pages.py`, `sae_edits.py`

The notebooks find them anywhere under `/kaggle/input` and copy them to `/kaggle/working/sae_code`. To update the
code later, upload a new version of the dataset and update the input of each notebook.

## 2. Inputs of each notebook

Attach these with **Add Input**. File names are searched for, so the dataset names don't matter.

| # | Input | Where it comes from | Needed for |
|---|---|---|---|
| 1 | `{model}_{dataset}.h5`, `{model}_{dataset}_capture_report.json`, `mi_io.py` | the output of the `capture-<model>-<dataset>` notebook (*Your Work -> Notebooks*) | everything |
| 2 | `sae_out/sae_final.pt`, `sae_best.pt`, `log.jsonl` | the output of the SAE training notebook of this layer (`train_sae_<model>_<dataset>_layer<L>[_<tower>]`) | everything |
| 3 | the code dataset of step 1 | | everything |
| 4 | `frozen_settings.json` | the output of the **pilot** notebook | site notebooks (not the pilot) |
| 5 | the trained model run and its code, **the same inputs as the capture notebook** of that model | see below | Step 12 and the ablation only |

Input 5, per model (identical to the capture notebooks' inputs):

| Model | Attach |
|---|---|
| vanilla | the Vanilla output with `<Name>-vanilla-transformer/mi/seed_<s>/checkpoints/last_epoch.pt`, `.../reports/last_epoch_test_predictions.csv` and `<Name>-vanilla-transformer/vtsc/`. The seed must be the one the capture used: **UCI HAR seed 1, PEMS-SF seed 0**. The seed is read from the `.h5` file, so uploading all three seeds is fine |

The checkpoint's SHA-256 is compared with the one stored in the `.h5` file by the capture. If you attach a different
checkpoint (another seed, or a retrained model), Step 12 stops with an error instead of testing the wrong model.
| gtn | the GTN output folder (`best_train_loss_model.pt`, `best_model.pt`, `metrics.json`, `test_predictions.csv`) and `gtn-custom` |
| tst-sup / tst-ft | the TST output (`<Name>/supervised/a2_full_train/<tag>/` or `<Name>/pretrained/b3_finetune_full_train/<tag>/` with `checkpoints/model_last.pth`, `configuration.json`, `normalization.pickle`, `predictions_test_last.csv`, `results.json`) and `tst-custom-code` |

Zipped runs are fine: `mi_io` extracts them into a temporary folder. If input 5 is missing, the Step 12 cell prints
"Step 12 / ablation skipped - model not available" and everything else still runs.

Several SAEs may be attached at once: a notebook uses only the ones whose saved config says they were trained on its
array (`acts_key` and file name). `SAE_CHOICE = 'auto'` then picks between `sae_final.pt` and `sae_best.pt` (fewer
dead and near-duplicate latents among those within 0.01 of the best variance explained; ties go to final). Set
`'final'`, `'best'` or a path to force one. The choice and the reason are saved in `scope.json`.

**Settings:** Accelerator **GPU T4** (P100 also works), Internet **off**. Everything used (torch, numpy, scipy,
scikit-learn, pandas, h5py, matplotlib) is preinstalled on Kaggle.

## 3. Part B: the pilot (first, once)

1. **Create -> New Notebook -> File -> Import Notebook**, upload `notebooks/pilot_vanilla_UCIHAR_layer2.ipynb`.
2. Attach inputs 1-3 for vanilla / UCI HAR / layer 2 (input 5 isn't used).
3. Run it **interactively** (*Run All*). The pilot uses 20 latents and the labeling split only. It takes about
   20-40 minutes.
4. Read the pilot report and the pages:
   * **how many latents are sample-level** (`share_sample_level_of_usable`);
   * **whether the long window survives the centring** (`median_mi_by_window`, `best_property_window_counts`);
   * **whether the bars are too strict or too loose**: `pooled_vs_own_bars` (pooled bars against 200 runs of a
     latent on its own) and `baselines_above_bar_share` (neurons / random directions above the bar);
   * **run time** (`timings_s`).
5. In the last-but-one cell, write the adjustments into `ADJUST` (for example `{'n_null_runs': 300}`) and the reasons
   into `REASONS`. This is the only adjustment; then the settings are frozen.
6. **Save Version -> Save & Run All (Commit)**. The version's output holds `frozen_settings.json`.

The defaults already contain one change, found on the test fixtures: **centring uses within-sample ranks**
(`centring='rank'`). With plain mean centring, samples that are active (walking) have large deviations in both the
pre-activation and most properties, and quiet samples have small ones. That shared spread survives every
circular-shift null and pushed the bars to about 0.5 bits. The freeze cell records this in `pilot_changes`.
`centring='mean'` gives the plan's literal rule if you want to compare.

## 4. Parts C + D: one notebook per SAE

For each of the 29 notebooks in `notebooks/analyze_*.ipynb`:

1. Import the notebook. Its **Run** cell is already set (model, dataset, layer, tower); leave it as is.
2. Attach inputs 1-5 (input 4 = the pilot notebook's output).
3. **Save Version -> Save & Run All (Commit)**. A committed run keeps going after you close the browser. Sessions are
   limited to 12 hours.
4. When it has finished, open the version's **Output** tab:
   `analysis/<site>/label_table.csv` is the answer ("latent 17 = slope of acc_norm over 33 steps, rising"), and
   `pages/latent_*.png` are the pages to look at.

Start with `analyze_vanilla_UCIHAR_layer2`, the pilot site, and check `timings.json` before you launch the
long ones.

### Doing the manual part (Steps 9-11)

A label needs a score above the bar **and** a pattern you can see. The committed run writes a draft label table, in
which token-level labels stay `... (pending plots)` until you look. To record what you see:

1. Open the notebook in the editor and *Run All* (the same inputs), or run the cells up to Step 9.
2. Look at the pages. The **Manual inspection** cell shows any latent against its best property or any other one
   (`PROP = 'slope[acc_norm,medium]'`). The page lists the six questions with automatic hints.
3. Fill in the `MANUAL` cell, for example
   `{17: dict(plots_agree=True, event_or_state='event'), 23: dict(plots_agree='mostly', type='mixed')}`, and run it
   and the cells after it. The confidence is recomputed with the frozen rules.
4. **Added properties** (a pattern no property measures): see the commented cell after `MANUAL`. Labels that rest on
   an added property must pass on the checking split.
5. **Second person:** `pages_blind/` holds pages without scores and `second_person_labels.csv` to fill in. Upload
   their CSV and run `pg.compare_second_person(an, path)`.
6. **Too vague:** `pg.make_quiz(an, latent)` draws 20 checking-split tokens without the answer. Guess which ones
   fire and score the guesses with `pg.score_quiz(an, quiz, guesses)`.
7. *Save Version* again so that the final `label_table.csv` and `manual_decisions.json` are in the output.

### Later rounds

Set `RUN_LATER_ROUNDS = True` (and optionally `LATER_MAX`) to run Steps 6-7 on every other usable latent against the
frozen pool bars. This takes long for the 8,192-latent SAEs (GTN UCI HAR step, GTN PEMS-SF channel). Make pages
only for the latents that clear the bar (see the comment in the cell).

## 5. Outputs (`/kaggle/working/analysis/<site>/`)

| File | Contents |
|---|---|
| `scope.json`, `settings.json` | Step 1 scope (site, SAE and why, capture checks, GTN settings), Step 3 rules as used |
| `latent_summary.csv` | Step 5, every latent: firing rate, strength, units, class enrichment, position entropy, ICC, lag-1 autocorrelation, category, first-round flag |
| `token_table_label.csv.gz`, `token_table_check.csv.gz` | Step 4 token tables: sample, position, unit, recording chain and place, class, prediction, split, window validity |
| `property_list.csv`, `pems_sensor_clusters.npy` | Step 6 properties (window, channel, matching, valid range); PEMS-SF clusters chosen on MI-train |
| `scores_label.csv` | Step 7, latent x property: within-sample MI, matched AUROC, all-token MI, matching |
| `latent_results.csv`, `bars.json`, `baselines.csv` | Step 7 per latent (best, bar, intervals, strength check, runner-up, tie); pooled bars; neurons / random directions |
| `layer0_decomposition.csv` | TST-ft PEMS-SF layer 0: top sensors, time-of-day peak, variance split |
| `overview/*.png` | Step 8 overview plots, Step 11 labeling-vs-checking scatter |
| `pages/latent_*.png`, `pages_blind/` | Step 9 pages; blind pages and template for the second person |
| `label_table.csv`, `manual_decisions.json` | Step 10/11 label table (the answer) and your manual decisions |
| `step11_checks.csv`, `step11_multivariate.csv` | Step 11 traps, checking split, multivariate unique contributions |
| `step12_edits.csv`, `step12_summary.csv`, `ablation.csv` | Step 12 per edited input and per latent (verdict); ablation |
| `later_rounds.csv`, `timings.json`, `first_round_pre_label.npz` | later rounds; run times; first-round pre-activations |

## 6. Run time and GPU quota

Kaggle gives about 30 GPU hours per week. Rough times on a T4, from the local profiling (check `timings.json` of
your first site and adjust):

| Sites | Tokens per split | Time per notebook |
|---|---|---|
| PEMS-SF time towers (vanilla 1/2/3, tst-sup 1/2/3, tst-ft 0/1, GTN step 1/4/8) | 38k / 25k | 10-30 min |
| PEMS-SF GTN channel tower (1/4/8) | 257k / 167k | 1-2 h |
| UCI HAR time towers (vanilla, tst-sup, tst-ft, GTN step) | 941k / 377k | 1.5-3 h |
| UCI HAR GTN channel tower (1/4/8) | 66k / 27k | 20-40 min |

Most of the time goes into numpy work that runs on the CPU either way: matched AUROCs, bootstraps, Step 11. To save
GPU quota you can run the PEMS-SF time-tower notebooks in **CPU** sessions (Accelerator = None). The code runs
unchanged; only the null runs, the encoding and Step 12's model runs are slower.

## 7. Testing locally (optional)

```
python tests/make_fixture.py --out <folder> --small            # real UCI HAR windows + planted latents
python tests/run_notebooks.py --fx <folder> --sites pilot vanilla_UCIHAR_layer2 gtn_UCIHAR_layer4_channel
python tests/test_pipeline.py --fx <folder>                    # checks the planted latents are recovered
```

`make_fixture.py` reads the real UCI HAR windows from `E:/datasets/UCI HAR Dataset` (whole recording chains of every
subject) and makes synthetic activations with planted latents (rising acc_norm, 3-8 Hz power, gyro spikes, a
sample-level latent, a position latent, a gravity-level latent), plus SAEs in the real `sae.py` format.
