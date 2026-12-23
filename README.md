# ReLU SAEs and latent naming

This folder trains ReLU sparse autoencoders (SAEs) on the activations of time-series classifiers (Vanilla
Transformer, TST supervised, TST pretrained + fine-tuned, GTN) and names their latents by the signal property each one
responds to. Everything runs on Kaggle.

All SAEs are **centred**: before a token reaches the SAE, the sample's own mean over its tokens and the MI-train mean
of that token index are removed (`center="both"`, `pre_bias=True`, 512 latents; 1,024 for the GTN step tower).
Without this, the SAEs spent almost all their latents on those two parts and very few described what happens inside a
series. The centring map is fitted on the SAE's training samples and saved in the checkpoint; `sae.encode` applies it.

## Files

| Path | What it is |
|---|---|
| `sae.py` | the SAE: model, data loading, centring, training, metrics, saving and loading, tests |
| `mi_io.py` | model loading and activation capture (a copy of `E:/models/mi_capture/mi_io.py`; edit the original) |
| `forda_acts.py` | FordA only: loads the frozen model, checks it, and captures one block's activations in memory |
| `notebooks/train_sae_<model>_<dataset>_layer<L>[_<tower>].ipynb` | one SAE training notebook per site: 29 for UCI HAR and PEMS-SF, 4 for FordA |
| `signal_analysis/sae_props.py`, `sae_scoring.py`, `sae_analysis.py`, `sae_standard.py`, `sae_edits.py` | the code the latent-naming notebooks load: signal properties, SAE loading, model re-run |
| `Latent naming/make_probe_notebooks.py` | writes the latent-naming notebooks |
| `Latent naming/probe_notebooks/signal-probes-<model>-<dataset>-l<L>[-step].ipynb` | one latent-naming notebook per site (22) |
| `Latent naming/tests/` | local tests of the latent-naming notebooks on fake sites |

## 1. Train an SAE

**UCI HAR and PEMS-SF** (activations come from a capture file):

1. Attach the capture notebook's output that holds `{model}_{dataset}.h5` (for example `tst-sup_UCIHAR.h5`).
2. Attach `sae.py` (inside a dataset or as a Utility Script). It is found anywhere under `/kaggle/input`.
3. Open the site's notebook from `notebooks/`. The "Run" cell already holds its model, dataset, layer and tower.
4. GPU T4, Run All. The notebook runs its tests (decoder rescaling, smoke test, synthetic recovery) before training.

The SAE trains on MI-train samples only (`data/mi_split == 0`), with 5% of them held out for validation. MI-test is
never used, so it stays clean for latent naming.

**FordA** (no capture file: `train_sae_<model>_FordA_*.ipynb` capture the activations during the run):

1. Attach the code dataset with `sae.py`, `mi_io.py` (version 1.1 or later) and `forda_acts.py`.
2. Attach `tst-datasets` (it contains `FordA/`) and the model's FordA training output. GTN also needs `gtn-custom`,
   and TST needs `tst-custom-code`.
3. GPU T4, Run All. Every capture check must pass before training starts. The notebook ends with a splice test on
   TEST: does the model still work with the SAE inside?

**Outputs** (`/kaggle/working/sae_out/`): `sae_final.pt`, `sae_best.pt`, `ckpt.pt`, `log.jsonl`.

## 2. Name the latents

Each notebook in `Latent naming/probe_notebooks/` edits real samples so that one signal property changes (amplitude,
frequency, phase, bandwidth, periodicity, trend, seasonality, sharp transitions), compares each edit with a control
edit of the same size, re-runs the frozen model, and lists the latents that respond. It then names each latent and
checks the names on real data.

**Kaggle inputs** (the notebook's first cell lists them for its site):

1. the capture output with `{model}_{dataset}.h5`, its capture report and `mi_io.py`;
2. the site's SAE training output (`sae_out/sae_final.pt`, `sae_best.pt`, `log.jsonl`);
3. a code dataset with `sae.py`, `sae_props.py`, `sae_scoring.py`, `sae_analysis.py`, `sae_standard.py`, `sae_edits.py`;
4. the model's training output (and `tst-custom-code` or `gtn-custom` for TST and GTN): required, because the model
   is re-run on the edited samples.

GPU T4, Internet off, about 10-40 minutes. Outputs: `/kaggle/working/signal_probes/<site>/`.

**Not covered yet:** the 6 GTN channel towers, the TST-ft PEMS-SF layer-0 site and the 4 FordA SAEs.

**To change the notebooks**, edit `make_probe_notebooks.py`, never the notebooks themselves, and regenerate:

```
cd "Latent naming"
python make_probe_notebooks.py
python tests/test_step_a.py     # also test_step_b.py, test_step_c.py, test_step_d.py
```

When you change a code file, upload it again as a new version of the Kaggle code dataset.
