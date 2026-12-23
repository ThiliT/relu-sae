"""Build the signal-property probe notebook for every UCI HAR and PEMS-SF time-token site.

The notebook answers one question: which SAE latents respond to each of ten main signal properties
(amplitude, frequency, period, wavelength, phase, bandwidth, periodic / aperiodic, trend, seasonality, sharp
transitions)? It edits real windows so that ONE property changes, compares each edit with a control edit of the same
size that does not change that property, and lists the latents that respond.

UCI HAR edits the 9 inertial channels (mostly body_acc_x, keeping total_acc = body_acc + gravity); PEMS-SF edits every
sensor of a day by the same shape in units of its own SD and clips to the occupancy range. The model run, the
response rule and the result tables are shared.

Not covered: GTN channel towers (tokens are channels: no time steps to edit), the TST PEMS-SF layer-0 site (input
embedding, not a block output) and FordA (no capture file).

    python make_probe_notebooks.py          # writes probe_notebooks/*.ipynb
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'probe_notebooks')

# time-token sites with a centred SAE (GTN: step tower only)
SITES = [('UCIHAR', 'vanilla', 1, None), ('UCIHAR', 'vanilla', 2, None), ('UCIHAR', 'vanilla', 3, None),
         ('UCIHAR', 'tst-ft', 1, None), ('UCIHAR', 'tst-ft', 2, None), ('UCIHAR', 'tst-ft', 4, None),
         ('UCIHAR', 'tst-sup', 1, None), ('UCIHAR', 'tst-sup', 2, None), ('UCIHAR', 'tst-sup', 4, None),
         ('UCIHAR', 'gtn', 1, 'step'), ('UCIHAR', 'gtn', 4, 'step'), ('UCIHAR', 'gtn', 8, 'step'),
         ('PEMS-SF', 'vanilla', 1, None), ('PEMS-SF', 'vanilla', 2, None), ('PEMS-SF', 'vanilla', 3, None),
         ('PEMS-SF', 'tst-ft', 1, None),
         ('PEMS-SF', 'tst-sup', 1, None), ('PEMS-SF', 'tst-sup', 2, None), ('PEMS-SF', 'tst-sup', 3, None),
         ('PEMS-SF', 'gtn', 1, 'step'), ('PEMS-SF', 'gtn', 4, 'step'), ('PEMS-SF', 'gtn', 8, 'step')]
SLUG = {'UCIHAR': 'uci-har', 'PEMS-SF': 'pems-sf'}


def site_name(dataset, model, layer, tower):
    return '{}_{}_layer{}{}'.format(model, dataset, layer, '_' + tower if tower else '')


def file_name(dataset, model, layer, tower):
    return 'signal-probes-{}-{}-l{}{}.ipynb'.format(model, SLUG[dataset], layer, '-' + tower if tower else '')


MODEL_TITLE = {'vanilla': 'Vanilla Transformer', 'tst-sup': 'TST (supervised)', 'tst-ft': 'TST (pretrained + fine-tuned)',
               'gtn': 'GTN'}
MODEL_CODE = '**and** the model code `{}` (a separate dataset, the one the capture notebook used)'
MODEL_RUN = {'vanilla': 'the Vanilla run output (it contains `vtsc/`)',
             'tst-sup': 'the TST run output (`supervised/a2_full_train/<tag>/`) ' + MODEL_CODE.format('tst-custom-code'),
             'tst-ft': 'the TST run output (`pretrained/b3_finetune_full_train/<tag>/`) '
                       + MODEL_CODE.format('tst-custom-code'),
             'gtn': 'the GTN run output (`best_train_loss_model.pt`, `best_model.pt`, `metrics.json`, '
                    '`test_predictions.csv`) ' + MODEL_CODE.format('gtn-custom')}


def analysis_inputs(dataset, model, layer, tower):
    """(display name, capture input, SAE input, model-run input) of one site, for the notebook's Kaggle input list."""
    title = '{} {}, layer {}{}'.format(MODEL_TITLE[model], dataset, layer, ', {} tower'.format(tower) if tower else '')
    stem = '{}_{}'.format(model, dataset)
    capture = ('the capture output `capture-{}-{}` with `{}.h5`, `{}_capture_report.json` and `mi_io.py`;'
               .format(model, SLUG[dataset], stem, stem))
    sae_out = ('the SAE training output `train_sae_{}` (`sae_out/sae_final.pt`, `sae_best.pt`, `log.jsonl`);'
               .format(site_name(dataset, model, layer, tower)))
    return title, capture, sae_out, MODEL_RUN[model]


# ======================================================================================================================
# cells
# ======================================================================================================================
HEADER = r'''# Main signal properties of SAE latents: {title}

**Question:** which SAE latents respond to each main signal property?

**How:** take real UCI HAR windows, change **one** property, run the edited windows through the frozen model, and
look at how every SAE latent changes. Each edit is compared with a **control edit**: a change of the same size that
does **not** change that property. A latent belongs to a property only when it moves clearly more for the real edit
than for the control, gets stronger as the edit gets stronger, and does the same on windows of other subjects (MI-test).

| Property | What is changed | Compared with (control) |
|---|---|---|
| **Amplitude** | the motion made larger (body acceleration and rotation x k) | the opposite change of the same size (x (2 - k)) |
| **Frequency** | a fast oscillation (6 Hz) added instead of a slow one (1.5 Hz); the motion slowed down | the other frequency; the motion shifted in time (same speed) |
| **Phase** | the rotation shifted in time against the acceleration | every channel shifted by the same amount |
| **Bandwidth** | added noise covering a wide band (2-10 Hz) instead of a narrow one (5.5-6.5 Hz) | the other bandwidth (same centre, same energy) |
| **Periodicity** | added pulses that repeat every 0.5 s instead of at random times | the other timing (same pulses, same energy) |
| **Trend** | a rising straight line added | a falling one (the opposite trend) |
| **Sharp transition** | a sharp spike, or a sudden step, at one time step | the same change made gradual at the same place: gentle bumps of the same energy and of the same area (a spike must beat both); a slow step of the same height |

No seasonality probe: in a 2.56 s window the signal's own repeating cycle is the step cycle, which the frequency and
periodicity probes already cover.

**Frequency, period and wavelength are one property.** Period = 1 / frequency, and for a time series the wavelength is
the period counted in time steps (at 50 Hz: 6 Hz = period 0.17 s = wavelength 8 steps; 1.5 Hz = 0.67 s = 33 steps).
Changing one changes the other two, so they share one set of probes and one row in the results.

**How to read the results:** section 8 lists, for every property, the latents that respond (main result). Section 10
gives each latent its name, section 11 shows them as a table of numbers. Section 9 checks every named latent on real
data and section 13 checks the naming as a whole. "Rises" means the latent fires more when the property is changed as described;
"drops" means it fires less.

**Kaggle inputs** (every file is found anywhere under `/kaggle/input`):
1. {capture}
2. {sae_out}
3. the code dataset with `sae.py`, `sae_props.py`, `sae_scoring.py`, `sae_analysis.py`, `sae_standard.py`, `sae_edits.py`;
4. {run}: **required**, because the model is re-run on the edited windows.

**Settings:** GPU T4, Internet off. Runtime: about 10-20 minutes. Outputs: `/kaggle/working/signal_probes/{site}/`.'''

RUN = r'''# ===================== RUN =====================
import os
MODEL = {model!r}{pad1}# vanilla | tst-sup | tst-ft | gtn (step tower)
DATASET = {dataset!r}{pad3}# this notebook's probes are made for this dataset
LAYER = {layer}
TOWER = {tower!r}{pad2}# GTN: 'step'; other models: None
SAE_CHOICE = 'auto'     # 'auto' | 'final' | 'best' | a path to a .pt
SAE_CENTER = 'both'     # the centred (v2) SAE

N_PER_CLASS = 50        # real MI-train {samples} per {group} that get edited (to find responses; all if fewer)
N_CHECK_PER_CLASS = 25  # real MI-test {samples} per {group} ({other}: to confirm them)
EFF_MIN = 0.10          # a response must be at least 10% of the latent's typical active value
Q_FDR = 0.05            # ... clear over the {samples}: paired test, false discovery rate 5% over all tests
P_CONFIRM = 0.01        # ... and seen again on the MI-test {samples} (same direction, paired p below this / groups)
MIN_ACTIVE = 50         # a latent needs at least this many active values to get a name
GENERAL_N = 4           # a latent that responds to this many properties or more is 'general'
LOCAL_HALF = {local_half}{pad4}# spike / step: the response is measured within LOCAL_HALF steps of the edit
TOP_N = 5               # latents listed per property in the summary
TOP_HEAT = 10           # latents per property in the heatmap (section 11)
N_ACC = 2000            # MI-test {samples} used for the SAE accuracy (section 2; all if fewer)
N_NC = 1500             # real {samples} per split for the real-data checks (sections 9 and 13; all if fewer)
N_TOK = 30000           # tokens per split for the read-outs of section 13
R_MIN = 0.10            # a property counts as readable when its read-out reaches this R^2 on MI-test
N_RANDOM = 10           # random latent sets (matched on firing frequency) per property in the removal test
DROP_MIN = 0.01         # the smallest R^2 drop that counts
SEED = 0
PLACEBO = False         # True = placebo run: the control is a 2nd draw of the same edit (should give almost no names)

MODEL_CODE_DIR = None   # folder with the model code; None = search INPUT_ROOT (also inside .zip files)
INPUT_ROOT = os.environ.get('SAE_INPUT_ROOT', '/kaggle/input')
OUTPUT_DIR = os.environ.get('SAE_OUTPUT_DIR', '/kaggle/working/signal_probes')'''

IMPORTS = r'''# Make the code importable. Every file is taken from a copy that has a marker of the CURRENT version (older copies,
# e.g. inside a training notebook's output, are skipped).
import glob, shutil, sys, time, math, zlib
NEEDED = {'sae.py': 'class Centering', 'sae_props.py': "property_set: str = 'classic'",
          'sae_scoring.py': "'trend_slope'", 'sae_analysis.py': 'import sae_standard as st',
          'sae_standard.py': 'def annotate_scores', 'sae_edits.py': 'n_latents=len(ids)'}
CODE_DIR = '/kaggle/working/sae_code' if os.path.isdir('/kaggle/working') else os.path.abspath('sae_code')
shutil.rmtree(CODE_DIR, ignore_errors=True)
os.makedirs(CODE_DIR, exist_ok=True)
problems = []
for name, marker in NEEDED.items():
    hits = sorted(set(glob.glob(os.path.join(INPUT_ROOT, '**', name), recursive=True)
                      + glob.glob('/kaggle/usr/lib/**/' + name, recursive=True)))
    good = [h for h in hits if marker in open(h, encoding='utf-8', errors='ignore').read()]
    if not good:
        problems.append('{}: {}'.format(name, 'not found under ' + INPUT_ROOT if not hits else
                                        'only OLD copies found: ' + ', '.join(hits)))
        continue
    shutil.copy(max(good, key=os.path.getmtime), os.path.join(CODE_DIR, name))
if problems:
    raise FileNotFoundError('attach the latest version of the code dataset:\n  ' + '\n  '.join(problems))
for mod in [m for m in sys.modules if m in ('sae',) or m.startswith('sae_')]:
    del sys.modules[mod]
sys.path.insert(0, CODE_DIR)
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
import sae, sae_props as sp, sae_analysis as sa, sae_edits as se
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 120)
pd.set_option('display.max_rows', 200)
from IPython.display import display
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('torch', torch.__version__, '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')'''

LOAD_MD = r'''## 1. Load the SAE and the frozen model
The model is re-run on a few unedited windows and compared with the stored activations, so every later change comes
from the edit and not from the pipeline.'''

LOAD = r'''settings, _ = sp.Settings.find(INPUT_ROOT)
settings = settings or sp.Settings()              # only the sampling rate / sensor-cluster settings are used here
an = sa.Analysis(MODEL, DATASET, LAYER, TOWER, input_root=INPUT_ROOT, out_dir=OUTPUT_DIR, settings=settings)
site = an.site
assert site.dataset == DATASET and site.kind == 'time', 'this notebook handles {} time-token sites only'.format(DATASET)
r1 = an.step1_scope(sae_choice=SAE_CHOICE, center=SAE_CENTER)
assert r1['checks_ok'], 'a capture check did not pass'
assert an.sw.centering is not None and an.sw.center_mode == SAE_CENTER, 'not the centred SAE'
assert r1['chosen']['ve_matches_log'] is not False, 'the SAE does not reproduce its training log: wrong code or SAE'
print('SAE:', r1['chosen']['path'], '| latents:', an.sw.d_sae,
      '| variance explained {:.3f}'.format(r1['chosen']['val_var_explained']))

def find_model_code(model):
    # TST / GTN code is a separate Kaggle dataset (tst-custom-code / gtn-custom); a .zip Kaggle did not unpack is
    # extracted. Vanilla: vtsc/ is inside the run output, which ModelRunner finds itself.
    if MODEL_CODE_DIR or model == 'vanilla':
        return MODEL_CODE_DIR
    mi = se.import_mi_io(INPUT_ROOT)
    markers = mi.CODE_MARKERS[mi.family(model)]
    try:
        return mi.locate_code(model, INPUT_ROOT)
    except FileNotFoundError:
        pass
    import zipfile, tempfile
    for z in sorted(glob.glob(os.path.join(INPUT_ROOT, '**', '*.zip'), recursive=True)):
        try:
            with zipfile.ZipFile(z) as zf:
                if not any(n.replace('\\', '/').endswith(markers[0]) for n in zf.namelist()):
                    continue
                out = os.path.join(tempfile.gettempdir(), 'model_code', os.path.splitext(os.path.basename(z))[0])
                zf.extractall(out)
            return mi.locate_code(model, out)
        except (zipfile.BadZipFile, FileNotFoundError):
            continue
    raise FileNotFoundError('the {} model code is not attached (none of {} under {}): attach `{}` or set '
                            'MODEL_CODE_DIR'.format(model, markers, INPUT_ROOT,
                                                    'gtn-custom' if model == 'gtn' else 'tst-custom-code'))

runner = se.ModelRunner.from_kaggle(site, code_dir=find_model_code(MODEL))
# GTN's channel tower attends over all channels (963 sensors on PEMS-SF) and every layer keeps its attention scores,
# so 64 windows at once do not fit a 16 GB GPU there. Smaller batches; halved again if the GPU still runs out.
runner.batch = 8 if (MODEL == 'gtn' and DATASET == 'PEMS-SF') else 64

def _free_gpu():
    for m in runner.net.modules():                # GTN keeps each layer's last attention scores on the module
        if isinstance(getattr(m, 'score', None), torch.Tensor):
            m.score = None
    torch.cuda.empty_cache()

def _halve_on_oom(method):
    def run(*args, **kwargs):
        while True:
            try:
                return method(*args, **kwargs)
            except torch.cuda.OutOfMemoryError:
                if runner.batch == 1:
                    raise
            runner.batch = max(1, runner.batch // 2)  # outside `except`, so the failed batch's tensors are released
            _free_gpu()
            print('GPU out of memory: model batch size now', runner.batch)
    return run

runner.acts, runner.logits = _halve_on_oom(runner.acts), _halve_on_oom(runner.logits)
OUT = an.out
os.makedirs(OUT, exist_ok=True)
idx = np.flatnonzero(site.mi_split == 0)[:16]
a_new, a_old = runner.acts(site.x_raw[idx]), site.load_acts(idx).astype(np.float32)
rel = float(np.sqrt(((a_new - a_old) ** 2).mean() / (a_old ** 2).mean()))
print('re-run vs stored activations: relative error {:.1e} (should be about 1e-3)'.format(rel))
assert rel < 1e-2, 'the re-run does not reproduce the stored activations: wrong checkpoint or model code'

def predict(x):                                   # the model's predicted class (None if the model has no read-out)
    try:
        return runner.logits(x).argmax(1)
    except RuntimeError:
        return None'''

ACC_MD = r'''## 2. SAE accuracy (MI-test {samples}, no retraining)
How well the frozen SAE reconstructs the model's activations on `N_ACC` MI-test {samples} ({other}, never used to train
it). Everything is computed here from the saved SAE: nothing is retrained.

| Measure | Meaning |
|---|---|
| **MSE** | mean squared error per activation value, in the model's own units (lower is better) |
| **variance explained, centred** | 1 - squared error / variance of the SAE's input (the centred activations); the number in the training log |
| **variance explained, full** | the same against the variance of the raw activations (the centring offsets are added back to the reconstruction, so they count as exact) |
| **L0 per token** | how many latents are active on one token: mean, median and the 10th-90th percentile range |
| **tokens with no active latent** | share of tokens on which no latent fires |
| **latents activated** | latents active at least once on these {samples}, out of all latents; **dead** = never active |
| **distinct latents per {sample}** | how many different latents are active anywhere in one {sample} |'''

ACC = r'''# SAE accuracy on MI-test samples, from the frozen SAE (no retraining)
@torch.no_grad()
def sae_accuracy(idx, batch=32):
    W_e, b_e, W_d, b_d = an.sw.model.W_enc, an.sw.model.b_enc, an.sw.model.W_dec, an.sw.model.b_dec
    sc, L_ = float(an.sw.scale), an.sw.d_sae
    sse, n_tok, d_in = 0.0, 0, 1
    sum_c = sum_r = 0.0
    sq_c = sq_r = 0.0
    l0, distinct = [], []
    fired = torch.zeros(L_, dtype=torch.long, device=DEV)
    for s0 in range(0, len(idx), batch):
        raw = torch.as_tensor(site.load_acts(idx[s0:s0 + batch]), dtype=torch.float32, device=DEV)
        n, T_, d_in = raw.shape
        c = an.sw.center(raw).reshape(-1, d_in)                     # the SAE's input (centred), model units
        f = torch.relu((c * sc) @ W_e + b_e)
        err = c.double() - ((f @ W_d + b_d) / sc).double()          # reconstruction error, model units
        sse += float((err ** 2).sum())
        c64, r64 = c.double(), raw.reshape(-1, d_in).double()
        sum_c, sum_r = sum_c + c64.sum(0), sum_r + r64.sum(0)
        sq_c, sq_r = sq_c + float((c64 ** 2).sum()), sq_r + float((r64 ** 2).sum())
        act = f > 0
        l0.append(act.sum(1).cpu())
        fired += act.sum(0)
        distinct.append(act.view(n, T_, -1).any(1).sum(1).cpu())
        n_tok += n * T_
    var_c = sq_c - float((sum_c ** 2).sum()) / n_tok              # sum over tokens of ||x - mean||^2
    var_r = sq_r - float((sum_r ** 2).sum()) / n_tok
    l0, distinct, fired = torch.cat(l0).double().numpy(), torch.cat(distinct).double().numpy(), fired.cpu().numpy()
    return dict(samples=len(idx), tokens=n_tok, mse=sse / (n_tok * d_in), ve_centred=1 - sse / var_c,
                ve_full=1 - sse / var_r, l0_mean=l0.mean(), l0_median=float(np.median(l0)),
                l0_p10=float(np.percentile(l0, 10)), l0_p90=float(np.percentile(l0, 90)),
                tokens_no_latent=float((l0 == 0).mean()), latents=int(L_), activated=int((fired > 0).sum()),
                dead=int((fired == 0).sum()), distinct_mean=distinct.mean(), distinct_median=float(np.median(distinct)),
                fired=fired)

_test = np.flatnonzero(site.mi_split == 1)
acc_idx = np.sort(np.random.default_rng(SEED + 1).choice(_test, min(N_ACC, len(_test)), replace=False))
ACC = sae_accuracy(acc_idx)
_word = 'window' if DATASET == 'UCIHAR' else 'day'
ACC_TAB = pd.DataFrame([
    ('MSE per activation value (model units)', '{:.4g}'.format(ACC['mse'])),
    ('variance explained, centred', '{:.3f}'.format(ACC['ve_centred'])),
    ('variance explained, full', '{:.3f}'.format(ACC['ve_full'])),
    ('L0 per token: mean / median', '{:.1f} / {:.0f}'.format(ACC['l0_mean'], ACC['l0_median'])),
    ('L0 per token: 10th - 90th percentile', '{:.0f} - {:.0f}'.format(ACC['l0_p10'], ACC['l0_p90'])),
    ('tokens with no active latent', '{:.1%}'.format(ACC['tokens_no_latent'])),
    ('latents activated (at least once)', '{} of {} ({:.0%})'.format(ACC['activated'], ACC['latents'],
                                                                    ACC['activated'] / ACC['latents'])),
    ('dead latents (never active)', '{}'.format(ACC['dead'])),
    ('distinct latents per {}: mean / median'.format(_word), '{:.0f} / {:.0f}'.format(ACC['distinct_mean'],
                                                                                    ACC['distinct_median']))],
    columns=['measure', 'value']).set_index('measure')
print('SAE accuracy on {} MI-test {}s ({} tokens). Training log: variance explained {:.3f}'.format(
    ACC['samples'], _word, ACC['tokens'], r1['chosen'].get('val_var_explained', float('nan'))))
display(ACC_TAB)'''

BASE_MD = r'''## 3. Real windows to edit
The same number of windows per activity. MI-train windows are used to find the responses, MI-test windows (other
subjects) to confirm them. Spikes and steps are placed at a random time step `t0` in each window.'''

BASE = r'''rng = np.random.default_rng(SEED)
K, T = len(site.class_names), site.T
FS = settings.fs['UCIHAR']                        # 50 samples per second
FAR_MIN = 32                                      # spike / step: "far from the edit" = at least this many steps away
GROUP_COL, GROUP_IN, GROUP_ALL, GROUP_ACROSS = 'activity', 'in', 'in every activity', 'across activities'
GROUPS_WORD = 'activities'
SAMPLE = 'window'                                 # one sample = one window of 2.56 s
CH = list(site.channel_names)
CH_PLAIN = [c.replace('body_acc_', 'body acceleration ').replace('body_gyro_', 'rotation ')
            .replace('total_acc_', 'total acceleration ') for c in CH]       # plain channel names for plots
assert CH[:9] == ['body_acc_x', 'body_acc_y', 'body_acc_z', 'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
                  'total_acc_x', 'total_acc_y', 'total_acc_z'], CH

def pick(split_code, n_per):
    out = []
    for k in range(K):
        cand = np.flatnonzero((site.mi_split == split_code) & (site.y_true == k))
        out.append(np.sort(rng.choice(cand, min(n_per, len(cand)), replace=False)))
    return np.concatenate(out)

BASE = {'find': pick(0, N_PER_CLASS), 'confirm': pick(1, N_CHECK_PER_CLASS)}
# GTN step tower (causal: a token sees only earlier steps): t0 leaves at least FAR_MIN + 4 steps after the edit
T0_HI = T - FAR_MIN - 4 if site.use_past else T - 24
T0 = {s: rng.integers(24, T0_HI, len(v)) for s, v in BASE.items()}
SD = site.x_raw[site.mi_split == 0].reshape(-1, site.C).std(0)       # channel standard deviations (MI-train)
for s, v in BASE.items():
    print('{:<8} {} windows | per activity {} | {} subjects'.format(
        s, len(v), dict(zip(site.class_names, np.bincount(site.y_true[v], minlength=K))),
        len(np.unique(site.subject_id[v]))))'''

PROBES_MD = r'''## 4. The probes
Every probe changes one property and keeps the channels physically consistent (total acceleration = body acceleration
+ gravity, so a change of the body acceleration is also added to the total acceleration). Each probe has 3 strengths,
chosen with the control check of section 5 on the real windows. The plot shows every probe on one example walking
window at its strongest strength: the original (grey), the edit (blue) and its control (orange, dashed). Spikes and
steps change a short stretch (the shaded band is where the response is measured); the other probes change the whole
window. The table gives each probe's plain name, the channels it changes and when a latent "rises".'''

PROBES = r'''B0, G0, A0 = 0, 3, 6                                       # body_acc xyz, body_gyro xyz, total_acc xyz
MOTION = list(range(B0, B0 + 3)) + list(range(G0, G0 + 3))

def body_add(x, ax, d):                                    # body_acc and total_acc together
    x[:, :, B0 + ax] += d
    x[:, :, A0 + ax] += d

def add_channel(x, ch, d):                                 # ch: a body_acc or gyro channel
    if ch < G0:
        body_add(x, ch - B0, d)
    else:
        x[:, :, ch] += d

def tt():
    return np.arange(T)[None, :]

def rms_rows(d, target):                                   # every row of d [n, T] scaled to RMS = target
    return d * (target / np.maximum(np.sqrt((d ** 2).mean(1, keepdims=True)), 1e-12))

# ---- edits ------------------------------------------------------------------------------------------------------
def scale_motion(x, k):                                    # body_acc and gyro x k (gravity unchanged)
    for ch in MOTION:
        add_channel(x, ch, (k - 1) * x[:, :, ch].copy())

def add_sine(x, f, amp, r):                                # an oscillation of f Hz (random phase) in body_acc_x
    ph = r.uniform(0, 2 * np.pi, len(x))[:, None]
    body_add(x, 0, amp * np.sqrt(2) * np.sin(2 * np.pi * f * tt() / FS + ph))

def band_noise(n, lo, hi, r):                              # random noise with power only in lo-hi Hz
    f = np.fft.rfftfreq(T, 1 / FS)
    X = (r.standard_normal((n, len(f))) + 1j * r.standard_normal((n, len(f)))) * ((f >= lo) & (f <= hi))
    return np.fft.irfft(X, n=T, axis=1)

def add_band(x, lo, hi, amp, r):
    body_add(x, 0, rms_rows(band_noise(len(x), lo, hi, r), amp))

PERIOD = 25                                                # 0.5 s between pulses (2 per second)

def pulses(times, width=1.5):                              # Gaussian pulses at the given times, mean removed
    out = np.zeros((len(times), T))
    for i, ts in enumerate(times):
        for c in ts:
            out[i] += np.exp(-0.5 * ((np.arange(T) - c) / width) ** 2)
    return out - out.mean(1, keepdims=True)

def regular_times(n, r):                                   # one pulse every PERIOD steps
    return [np.arange(s, T, PERIOD) for s in r.uniform(2, PERIOD + 2, n)]

def irregular_times(n, r):                                 # the same number of pulses at random times
    return [np.sort(r.uniform(2, T - 2, len(np.arange(s, T, PERIOD)))) for s in r.uniform(2, PERIOD + 2, n)]

def add_pulses(x, times, amp):
    body_add(x, 0, rms_rows(pulses(times), amp))

def impulse(t0):                                           # a 3-step spike at t0
    out = np.zeros((len(t0), T))
    for i, c in enumerate(t0):
        out[i, c - 1:c + 2] = (0.5, 1.0, 0.4)
    return out

def bump(t0, sigma):                                       # a smooth bump centred at t0
    return np.exp(-0.5 * ((tt() - t0[:, None]) / sigma) ** 2)

def smooth_step(t0, width=1.5):                            # a step up at t0 (width 1.5: sudden; 4: slow, ~0.35 s)
    return 1 / (1 + np.exp(-(tt() - t0[:, None]) / width))

def ramp():                                                # a straight line from -0.5 to +0.5 (no level change)
    return tt() / (T - 1) - 0.5

def reflect(src):                                          # time indices reflected at the edges (no wrap-around jump)
    src = np.where(src < 0, -src, src)
    return np.where(src > T - 1, 2 * (T - 1) - src, src)

def shift_gyro(x, lag):                                    # gyro delayed by lag steps (lag < 0: ahead of the acc)
    src = reflect(np.arange(T) - int(lag))
    for ch in range(G0, G0 + 3):
        x[:, :, ch] = x[:, src, ch]

def shift_all(x, lag):                                     # every channel delayed by lag: no gyro-acc shift
    x[:] = x[:, reflect(np.arange(T) - int(lag))]

def slow_down(x, k):                                       # the motion played back at k x speed (k < 1: slower)
    t = np.arange(T, dtype=np.float64)
    for ch in MOTION:
        new = np.stack([np.interp(t * k, t, row) for row in x[:, :, ch]])
        add_channel(x, ch, new - x[:, :, ch])

def shift_motion(x, lags):                                 # the motion of window i delayed by lags[i] (same speed)
    t = np.arange(T)
    for i, lag in enumerate(lags):
        src = reflect(t - int(lag))
        for ch in MOTION:
            add_channel(x[i:i + 1], ch, x[i:i + 1, src, ch] - x[i:i + 1, :, ch])

def random_timing(d, r):
    # d [n, T]: a change of one channel -> a change of the same size and frequencies with random phases (random
    # timing, no consistent shape), on the same time steps when the change is local
    out = np.zeros_like(d)
    m = np.abs(d) > np.maximum(1e-6, 1e-3 * np.abs(d).max(1, keepdims=True))
    rows = np.flatnonzero(m.any(1))
    if not len(rows):
        return out
    dd, mr = d[rows], m[rows]
    X = np.fft.rfft(dd, axis=1)
    X[:, 0] = 0
    s = np.fft.irfft(np.abs(X) * np.exp(2j * np.pi * r.random(X.shape)), n=T, axis=1)
    local = mr.mean(1) < 0.8
    near = np.stack([np.convolve(row.astype(float), np.ones(7), mode='same') > 0 for row in mr])
    s = np.where(local[:, None], s * near, s)
    out[rows] = s * np.sqrt((dd ** 2).sum(1) / np.maximum((s ** 2).sum(1), 1e-30))[:, None]
    return out

# ---- the probes -------------------------------------------------------------------------------------------------
# property: the row of the results; when: completes "the latent rises / drops when ..."; edit / control: fn(x, s, t0, r)
# changes x in place; control None = the edit's change with random timing; local: spike / step at t0.
sd0, sd3 = SD[0], SD[3]
PROBES = [
    # amplitude: a contrast of two changes of the same size, larger (x k) vs smaller (x (2 - k)) motion
    dict(name='amplitude', property='Amplitude', strengths=(1.25, 1.5, 1.75), unit='x motion (control: x 2-k)',
         when='the motion is larger (x k rather than x (2 - k))', target='amplitude',
         edit=lambda x, s, t0, r: scale_motion(x, s), control=lambda x, s, t0, r: scale_motion(x, 2 - s), match=False),
    dict(name='frequency_high', property='Frequency', strengths=(0.5, 1, 2), unit='x SD',
         when='an added oscillation is fast (6 Hz) rather than slow (1.5 Hz)', target='dominant_frequency',
         edit=lambda x, s, t0, r: add_sine(x, 6.0, s * sd0, r), control=lambda x, s, t0, r: add_sine(x, 1.5, s * sd0, r)),
    dict(name='frequency_slower_motion', property='Frequency', strengths=(0.9, 0.8, 0.7),
         unit='x speed', when='the motion is slower (longer period)', target='spectral_centroid',
         edit=lambda x, s, t0, r: slow_down(x, s),
         control=lambda x, s, t0, r: shift_motion(x, r.choice([-1, 1], len(x)) * r.integers(4, 13, len(x)))),
    dict(name='phase_gyro_lag', property='Phase', strengths=(2, 4, 8), unit='steps', target=None,
         when='the rotation lags behind the acceleration', edit=lambda x, s, t0, r: shift_gyro(x, s),
         control=lambda x, s, t0, r: shift_all(x, s), match=False),
    dict(name='phase_gyro_lead', property='Phase', strengths=(2, 4, 8), unit='steps', target=None,
         when='the rotation is ahead of the acceleration', edit=lambda x, s, t0, r: shift_gyro(x, -s),
         control=lambda x, s, t0, r: shift_all(x, -s), match=False),
    dict(name='bandwidth_wide', property='Bandwidth', strengths=(0.5, 1, 2), unit='x SD', target='spectral_entropy',
         when='added noise covers a wide band (2-10 Hz) rather than a narrow one (5.5-6.5 Hz)',
         edit=lambda x, s, t0, r: add_band(x, 2.0, 10.0, s * sd0, r),
         control=lambda x, s, t0, r: add_band(x, 5.5, 6.5, s * sd0, r)),
    dict(name='periodic', property='Periodicity', strengths=(0.5, 1, 2), unit='x SD', target='periodicity',
         when='added pulses repeat regularly (every 0.5 s) rather than at random times',
         edit=lambda x, s, t0, r: add_pulses(x, regular_times(len(x), r), s * sd0),
         control=lambda x, s, t0, r: add_pulses(x, irregular_times(len(x), r), s * sd0)),
    # no seasonality probe for UCI HAR: in a 2.56 s window the "own cycle" is the step cycle, and moving energy into it
    # changed the frequency content (autocorrelation +1.5 SD) but not the seasonal strength (0.1 SD) on real windows
    dict(name='trend_up', property='Trend', strengths=(0.1, 0.25, 0.5), unit='x SD (total rise)', target='trend_slope',
         when='the body acceleration (x) rises rather than falls over the window',
         edit=lambda x, s, t0, r: body_add(x, 0, s * sd0 * ramp()),
         control=lambda x, s, t0, r: body_add(x, 0, -s * sd0 * ramp())),
    # sharp transitions: the control is the SAME change made gradual at the same place (spike: a wide bump of the same
    # energy, and control2 a wide bump of the same area; step: a slow step of the same height), so only the sharpness
    # differs. A spike counts only when it passes against both bumps.
    dict(name='spike_acc_x', property='Sharp transition', strengths=(0.1, 0.2, 0.3), unit='x SD', local=True, target='spike',
         when='the body acceleration (x) has a sharp spike (rather than a gentle bump)',
         edit=lambda x, s, t0, r: body_add(x, 0, s * sd0 * impulse(t0)),
         control=lambda x, s, t0, r: body_add(x, 0, s * sd0 * bump(t0, 6.0)),
         control2=lambda x, s, t0, r: body_add(x, 0, s * sd0 * IMPULSE_AREA / BUMP_AREA * bump(t0, 6.0))),
    dict(name='spike_gyro_x', property='Sharp transition', strengths=(0.1, 0.2, 0.35), unit='x SD', local=True, target='spike',
         when='the rotation (x) has a sharp spike (rather than a gentle bump)',
         edit=lambda x, s, t0, r: add_channel(x, G0, s * sd3 * impulse(t0)),
         control=lambda x, s, t0, r: add_channel(x, G0, s * sd3 * bump(t0, 6.0)),
         control2=lambda x, s, t0, r: add_channel(x, G0, s * sd3 * IMPULSE_AREA / BUMP_AREA * bump(t0, 6.0))),
    dict(name='step_acc_x', property='Sharp transition', strengths=(2, 4, 8), unit='x SD', local=True,
         target='max_abs_slope', when='the body acceleration (x) steps up suddenly (rather than slowly)',
         edit=lambda x, s, t0, r: body_add(x, 0, s * sd0 * smooth_step(t0)),
         control=lambda x, s, t0, r: body_add(x, 0, s * sd0 * smooth_step(t0, 4.0)), match=False,
         or_also='local trend'),    # on real windows it changes the local trend more than the slope (section 5)
]
IMPULSE_AREA, BUMP_AREA = 0.5 + 1.0 + 0.4, 6.0 * np.sqrt(2 * np.pi)       # area of the spike and of a unit bump (sigma 6)
# contrasts: the control is the OTHER value of the same property (larger vs smaller, fast vs slow, ...)
CONTRASTS = {'amplitude', 'frequency_high', 'bandwidth_wide', 'periodic', 'trend_up'}
# plain names (plots and tables) and the channels each probe changes; the saved files keep the short probe ids
PLAIN = {'amplitude': ('Larger motion', 'body acceleration + rotation, all axes'),
         'frequency_high': ('Faster oscillation', 'body acceleration x'),
         'frequency_slower_motion': ('Slower motion', 'body acceleration + rotation, all axes'),
         'phase_gyro_lag': ('Rotation lags acceleration', 'rotation, all axes'),
         'phase_gyro_lead': ('Rotation leads acceleration', 'rotation, all axes'),
         'bandwidth_wide': ('Wider-band noise', 'body acceleration x'),
         'periodic': ('Regular pulses', 'body acceleration x'),
         'trend_up': ('Rising trend', 'body acceleration x'),
         'spike_acc_x': ('Spike (acceleration)', 'body acceleration x'),
         'spike_gyro_x': ('Spike (rotation)', 'rotation x'),
         'step_acc_x': ('Sudden step (acceleration)', 'body acceleration x')}
for p in PROBES:
    p.setdefault('local', False)
    p.setdefault('match', True)        # the control's change is scaled to the size of the edit's change, window by window
    p['contrast'] = p['name'] in CONTRASTS
    p['label'], p['applied'] = PLAIN[p['name']]
PROBE = {p['name']: p for p in PROBES}
LBL = {p['name']: p['label'] for p in PROBES}
PROPERTIES = list(dict.fromkeys(p['property'] for p in PROBES))

def main_channel(d):                                       # d [n, T, C] a change -> the channel it changes most
    w = np.abs(np.asarray(d, np.float64)).sum((0, 1))      # (on a tie the body acceleration, not the total one)
    return int(np.flatnonzero(w >= 0.999 * w.max())[0])

def make_edit(x, p, s, t0, seed):
    y = x.astype(np.float64).copy()
    p['edit'](y, s, t0, np.random.default_rng(seed))
    return y.astype(np.float32)

def make_control(x, y, p, s, t0, seed):
    r = np.random.default_rng(seed + 7919)
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    if p['control'] is None:                               # the edit's change with random timing, channel by channel
        d, z = y64 - x64, x64.copy()
        for ax in range(3):
            nb = random_timing(d[:, :, B0 + ax], r)
            z[:, :, B0 + ax] += nb
            z[:, :, A0 + ax] += nb
            z[:, :, G0 + ax] += random_timing(d[:, :, G0 + ax], r)
        return z.astype(np.float32)
    z = x64.copy()
    p['control'](z, s, t0, r)
    if p['match']:
        e, d = z - x64, y64 - x64
        z = x64 + np.sqrt((d ** 2).sum((1, 2)) / np.maximum((e ** 2).sum((1, 2)), 1e-30))[:, None, None] * e
    return z.astype(np.float32)

def make_control2(x, p, s, t0, seed):
    # spike: the second control, a gentle bump of the same AREA as the spike (not scaled to the edit's energy)
    z = x.astype(np.float64).copy()
    p['control2'](z, s, t0, np.random.default_rng(seed + 15485863))
    return z.astype(np.float32)

# picture: every probe on one example walking window at its strongest strength, 4 per row
i_walk = int(np.flatnonzero(site.y_true[BASE['find']] == 0)[0])
x1, t01 = site.x_raw[BASE['find'][[i_walk]]], T0['find'][[i_walk]]
TSEC = np.arange(T) / FS                                    # time in seconds
cols = 4
n_rows = int(math.ceil((len(PROBES) + 1) / cols))           # + 1 panel for the legend
fig, axes = plt.subplots(n_rows, cols, figsize=(16, 3.1 * n_rows), constrained_layout=True, squeeze=False)
for axp, p in zip(axes.flat, PROBES):
    s = p['strengths'][-1]
    y1 = make_edit(x1, p, s, t01, 0)
    z1 = make_control(x1, y1, p, s, t01, 0)
    ch = main_channel(y1 - x1)
    if p['local']:
        axp.axvspan(TSEC[max(t01[0] - LOCAL_HALF, 0)], TSEC[min(t01[0] + LOCAL_HALF, T - 1)], color='#f1e4c8', lw=0,
                    label='where the response is measured')
    axp.plot(TSEC, x1[0, :, ch], color='#9aa5b1', lw=1.1, label='original')
    axp.plot(TSEC, y1[0, :, ch], color='#1f5fa8', lw=1.1, label='edit')
    axp.plot(TSEC, z1[0, :, ch], color='#e08a2e', lw=0.9, ls='--', label='control')
    axp.set_title('{}\n{}\nstrength {} {}'.format(p['label'], CH_PLAIN[ch], s, p['unit']), fontsize=9, loc='left')
    axp.tick_params(labelsize=7)
    for sp_ in ('top', 'right'):
        axp.spines[sp_].set_visible(False)
for axp in axes[-1]:
    axp.set_xlabel('time (s)', fontsize=8)
for axp in axes.flat[len(PROBES):]:
    axp.axis('off')
_loc = next((a for a, p in zip(axes.flat, PROBES) if p['local']), axes.flat[0])
axes.flat[len(PROBES)].legend(*_loc.get_legend_handles_labels(), loc='center', frameon=False, fontsize=9)
fig.suptitle('Every probe on one example window ({}), strongest strength'.format(site.class_names[0].lower()),
             x=0.01, ha='left', fontsize=11)
PIC_FIG = fig
plt.show()
display(pd.DataFrame([dict(probe=p['label'], property=p['property'], applied_to=p['applied'],
                           latent_rises_when=p['when'], strengths=', '.join(map(str, p['strengths'])) + ' ' + p['unit'])
                      for p in PROBES]).set_index('probe'))'''

CTRL_MD = r'''## 5. Control check: does each probe change only its property?
A probe is fair when its edit and its control differ **clearly in the probe's own property** and **hardly at all in any
other property**. This is measured, not assumed: the standard properties (`sae_standard`: amplitude, dominant
frequency, spectral entropy, periodicity, seasonality, trend, spike, level shift, roughness, skewness, ...) are computed
on the original, edited and control {samples}, and the table gives

**edit - control** = (edited - original) - (control - original), averaged over the {samples}, in units of the
property's natural spread (its SD over the real {samples}).

Where it is measured: UCI HAR on the channel the edit changes most (the same channel for edit and control); PEMS-SF on
the mean of the sensors each change touches (the edit's sensors for the edit, the control's for the control, each
against the original of the same sensors). Spikes and steps: in a short stretch around `t0`.

* **target**: the probe's own property must move clearly; at the strongest strength between `CTRL_LO` (0.5) and
  `CTRL_HI` (3) natural SDs, otherwise the strength is flagged (too weak / too strong). The strengths were chosen with
  this check on the real data. "By construction": the UCI HAR phase probes shift the rotation channels by an exact
  number of steps, and no standard property measures a lag between channels, so only their side effects are checked;
* **confound**: a property of another probe's family (amplitude, frequency, bandwidth, periodicity, seasonality, trend,
  sharp transition, phase) that moves by at least `CTRL_OFF` (0.5) natural SDs, the same bar the target must clear. A latent that responds to both probes
  is then named "P or Q" (section 10): the two cannot be told apart;
* **other changes**: properties without a probe of their own (skewness, kurtosis, level, ...) that move by at least
  `CTRL_OFF`; shown for information.

Known limits (measured on the real data): the UCI HAR step moves its own property only a little (about 0.5 SD) and the
local trend more (about 1.4 SD), so a step latent is usually named "Sharp transition or Trend"; the PEMS-SF periodicity
measure switches on suddenly (0.2, 1.7 and 2.5 SD at the three strengths), so the weakest strength is nearly no change.'''

CTRL = r'''import sae_standard as st
CTRL_OFF, CTRL_LO, CTRL_HI, CTRL_N = 0.5, 0.5, 3.0, 120
FS_B = settings.fs[DATASET] if DATASET == 'UCIHAR' else float(T)     # frequency unit: Hz (UCI HAR) / cycles per day
RATE = st._rate_unit(settings, DATASET)[0]
HALF_LOC = settings.windows[DATASET]['medium']                        # spike / step: a window of 2 x this + 1 steps
# measured property -> the probe property (family) it belongs to; the rest have no probe of their own
FAMILY = {'amplitude': 'Amplitude', 'peak_to_peak': 'Amplitude',
          'dominant_frequency': 'Frequency', 'spectral_centroid': 'Frequency',
          'zero_crossing_rate': 'Frequency', 'roughness': 'Frequency',
          'autocorr_lag1': 'Frequency', 'spectral_entropy': 'Bandwidth',
          'periodicity': 'Periodicity', 'seasonal_strength': 'Seasonality', 'seasonal_amplitude': 'Seasonality',
          'trend_slope': 'Trend', 'trend_strength': 'Trend', 'spike': 'Sharp transition',
          'level_shift': 'Sharp transition', 'max_abs_slope': 'Sharp transition', 'phase_shift': 'Phase'}
LOCAL_PROPS = [k for k in st.MEDIUM if k != 'local_extremum']
MNAME = {'peak_to_peak': 'peak-to-peak', 'zero_crossing_rate': 'zero crossings', 'autocorr_lag1': 'lag-1 autocorrelation',
         'seasonal_amplitude': 'daily-pattern size', 'spike': 'spike size', 'max_abs_slope': 'steepest slope'}

def mname(m):                                     # plain name of a measured property
    return MNAME.get(m, m.replace('_', ' '))

def probe_seed(split, name, k):                   # the same edit in the control check and in the model run
    return SEED * 1000 + zlib.crc32('{}|{}|{}'.format(split, name, k).encode()) % 100000

def touched(x, y):                                # [n, C]: channels / sensors a change touched
    t = np.abs(y.astype(np.float64) - x).max(1) > 1e-6
    t[~t.any(1)] = True
    return t

def ctrl_sets(x, y, z):
    # where each side is measured: UCI HAR one channel (the one the edit changes most, the same for both sides);
    # PEMS-SF the sensors each side touched
    if DATASET == 'UCIHAR':
        c = main_channel(y.astype(np.float64) - x)
        one = np.zeros((len(x), x.shape[2]), bool)
        one[:, c] = True
        return one, one, CH_PLAIN[c]
    return touched(x, y), touched(x, z), 'touched sensors'

def series(x, sel):                               # [n, T]: the mean of the selected channels / sensors of each sample
    w = sel.astype(np.float32)
    return np.einsum('ntc,nc->nt', np.asarray(x, np.float32), w).astype(np.float64) / w.sum(1, keepdims=True)

def ctrl_props(x, sel, t0, local):
    y = series(x, sel)
    if local:
        idx = np.clip(t0[:, None] + np.arange(-HALF_LOC, HALF_LOC + 1)[None, :], 0, T - 1)
        return st.segment_features(np.take_along_axis(y, idx, 1), LOCAL_PROPS, fs=FS_B, rate=RATE)
    out = {k: v for k, v in st.segment_features(y, st.WHOLE, fs=FS_B, min_lag=2, rate=RATE).items()
           if not isinstance(k, tuple)}
    if DATASET != 'UCIHAR':          # UCI HAR phase probes: an exact time shift by construction (no measure needed)
        ref = series(np.broadcast_to(REF[None].astype(np.float32), x.shape), sel)     # the same sensors' average day
        rc, yc = ref - ref.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        out['seasonal_strength'] = sp._rowcorr(y, ref)
        out['seasonal_amplitude'] = (yc * rc).sum(1) / np.maximum((rc ** 2).sum(1), 1e-18)
        out['phase_shift'] = sp.series_lag(y, ref, int(getattr(settings, 'day_shift_max_lag', 36)))
    return out

ci = np.linspace(0, len(BASE['find']) - 1, min(CTRL_N, len(BASE['find']))).astype(int)   # spread over all groups
xc, tc = site.x_raw[BASE['find'][ci]], T0['find'][ci]
rows = []
for p in PROBES:
    for k, s in enumerate(p['strengths']):
        seed = probe_seed('find', p['name'], k)
        y = make_edit(xc, p, s, tc, seed)
        ctrls = [('control', make_control(xc, y, p, s, tc, seed))]
        if 'control2' in p:
            ctrls.append(('control2', make_control2(xc, p, s, tc, seed)))
        for vs, z in ctrls:
            se, sc, where = ctrl_sets(xc, y, z)
            P0e, P0c = ctrl_props(xc, se, tc, p['local']), ctrl_props(xc, sc, tc, p['local'])
            Pe, Pc = ctrl_props(y, se, tc, p['local']), ctrl_props(z, sc, tc, p['local'])
            for m in Pe:
                sdn = np.nanstd(P0e[m])
                if not np.isfinite(sdn) or sdn < 1e-12:
                    continue
                de, dc = (Pe[m] - P0e[m]) / sdn, (Pc[m] - P0c[m]) / sdn
                rows.append(dict(probe=p['name'], property=p['property'], vs=vs, strength=k + 1, measured=m,
                                 family=FAMILY.get(m, 'other'), target=m == p['target'], edit_sd=np.nanmean(de),
                                 control_sd=np.nanmean(dc), diff_sd=np.nanmean(de - dc), measured_on=where))
CTRL_TAB = pd.DataFrame(rows)

def ctrl_summary(tab):
    out = []
    for (name, vs), g in tab[tab.strength == 3].groupby(['probe', 'vs'], sort=False):
        p = PROBE[name]
        tgt = g[g.target]
        t_sd = float(tgt.diff_sd.iloc[0]) if len(tgt) else np.nan
        fam = FAMILY.get(p['target'], p['property'])
        big = g[(g.diff_sd.abs() >= CTRL_OFF) & ~g.target]
        conf = big[(big.family != 'other') & (big.family != fam)]
        other = big[big.family == 'other']
        out.append(dict(probe=name, vs=vs, property=p['property'], target=p['target'], target_sd=round(t_sd, 2),
                        strength=('too weak' if abs(t_sd) < CTRL_LO else 'too strong' if abs(t_sd) > CTRL_HI else 'ok')
                        if np.isfinite(t_sd) else 'by construction',
                        confounds=', '.join(sorted(set(conf.family))),
                        confound_detail=', '.join('{} {:+.2f}'.format(mname(r.measured), r.diff_sd)
                                                  for r in conf.itertuples()),
                        other_changes=', '.join('{} {:+.2f}'.format(mname(r.measured), r.diff_sd)
                                                for r in other.itertuples()),
                        measured_on=g.measured_on.iloc[0]))
    return pd.DataFrame(out)

CTRL_SUM = ctrl_summary(CTRL_TAB)
# confounds of each probe property (main control, strongest strength): used for "P or Q" names in section 10
CONFOUND = {}
for r in CTRL_SUM[CTRL_SUM.vs == 'control'].itertuples():
    CONFOUND.setdefault(r.property, set()).update(c for c in r.confounds.split(', ') if c)
print('control check on {} {} (strongest strength):'.format(len(ci), SAMPLE + 's'))
display(CTRL_SUM.assign(probe=CTRL_SUM.probe.map(LBL), target=CTRL_SUM.target.map(lambda m: mname(m) if m else '-'))
        .set_index('probe'))

# heatmap: edit - control at the strongest strength, probes x measured properties (both grouped by family)
H = CTRL_TAB[CTRL_TAB.strength == 3].assign(
    row=lambda d: d.probe.map(LBL) + np.where(d.vs == 'control2', ' (vs same-area bump)', ''))
FAM_ORDER = list(dict.fromkeys(PROPERTIES + list(FAMILY.values()) + ['other']))
cols = sorted(H.measured.unique(), key=lambda m: (FAM_ORDER.index(FAMILY.get(m, 'other')), m))
Mh = H.pivot_table(index='row', columns='measured', values='diff_sd', sort=False).reindex(columns=cols)
fig, ax = plt.subplots(figsize=(0.62 * len(cols) + 3.5, 0.42 * len(Mh) + 2), constrained_layout=True)
ax.imshow(np.clip(Mh.values, -3, 3), cmap='RdBu_r', vmin=-3, vmax=3, aspect='auto')
for (i, j), v in np.ndenumerate(Mh.values):
    if np.isfinite(v) and abs(v) >= 0.005:
        ax.text(j, i, '{:.2f}'.format(v), ha='center', va='center', fontsize=6.5,
                color='white' if abs(v) > 2 else '#222', fontweight='bold' if abs(v) >= CTRL_OFF else 'normal')
ax.set_xticks(range(len(cols))); ax.set_xticklabels([mname(m) for m in cols], rotation=55, ha='right', fontsize=7.5)
ax.set_yticks(range(len(Mh))); ax.set_yticklabels(Mh.index, fontsize=8)
ax.tick_params(length=0)
for sp_ in ax.spines.values():
    sp_.set_visible(False)
for k in range(1, len(cols)):                     # white gaps between property families
    if FAMILY.get(cols[k], 'other') != FAMILY.get(cols[k - 1], 'other'):
        ax.axvline(k - 0.5, color='white', lw=3)
ax.set_title('Control check: edit - control in natural SDs, strongest strength\n(columns grouped by property family; '
             'bold: at least {} SD)'.format(CTRL_OFF), loc='left', fontsize=10)
CTRL_FIG = fig
plt.show()'''

RUNALL_MD = r'''## 6. Run the model on every edited {sample}
For every probe, strength and {sample}, the edited {sample} and its control go through the model and the SAE. For every
latent the notebook keeps how much it changed compared with the unedited {sample}: the mean over the {sample}, and for
spikes and steps the mean near the edit (within `LOCAL_HALF` steps of `t0`; GTN step tower, whose tokens see only
earlier steps: from `t0 - 1` to `t0 + LOCAL_HALF`).

**Spikes and steps are centred with the unedited {sample}'s mean.** The SAE subtracts each {sample}'s own mean over its
tokens before it encodes them. A change at one place moves that mean, so every token would shift a little, also far
from the edit. For these probes the edited {sample} is centred with the mean of the unedited one, so a latent's change
near the edit is the model's own response to the spike or step and not this shift.

**Typical active value** of a latent (the unit of every effect): the 99th percentile of its non-zero values on the
unedited {samples}. A latent active fewer than `MIN_ACTIVE` times there takes it from the edited {samples} instead and
is marked `edit-only` (it fires mainly on edited input); a latent active fewer than `MIN_ACTIVE` times in total gets no
name.

The table checks that the edited {samples} are still like the {samples} the SAE was trained on: `sae_fit` is the SAE's
variance explained (1 = perfect). If it falls far below the unedited value (`far from training data`), responses to
that probe are less trustworthy.

`PLACEBO = True` makes a placebo run: the control becomes a second draw of the same edit (other random phases, times
and noise; probes without random parts swap edit and control in a random half of the {samples}). It should find
(almost) no responses; its files go to the `placebo` folder.'''

RUNALL = r'''W_enc, b_enc, W_dec, b_dec = (an.sw.model.W_enc, an.sw.model.b_enc, an.sw.model.W_dec, an.sw.model.b_dec)
SCALE, L = an.sw.scale, an.sw.d_sae
t_start = time.time()
OUT = os.path.join(an.out, 'placebo') if PLACEBO else an.out          # a placebo run keeps its files apart
os.makedirs(OUT, exist_ok=True)
_a = an.sw.center(torch.as_tensor(runner.acts(site.x_raw[BASE['find']]), dtype=torch.float32, device=DEV))
MU = _a.reshape(-1, _a.shape[-1]).mean(0) * SCALE        # one fixed mean of the SAE's input, as in training
del _a
TT = torch.arange(T, device=DEV)[None, :]

@torch.no_grad()
def encode(acts, keep_mean=None):
    # [n, T, d] -> latent values [n, T, L], (squared error, total sum of squares). The SAE's centring comes first.
    # keep_mean [n, d]: centre with this mean over the tokens (the unedited sample's) instead of the sample's own one.
    # The centring is linear (x - own mean - fixed token offset), so swapping the mean is exact.
    raw = torch.as_tensor(acts, dtype=torch.float32, device=DEV)
    a = an.sw.center(raw)
    if keep_mean is not None:
        a = a + (raw.mean(1) - torch.as_tensor(keep_mean, dtype=torch.float32, device=DEV))[:, None, :]
    a = a.reshape(-1, acts.shape[-1]) * SCALE
    f = torch.relu(a @ W_enc + b_enc)
    xh = f @ W_dec + b_dec
    return f.view(acts.shape[0], acts.shape[1], -1), (float(((a - xh) ** 2).sum()), float(((a - MU) ** 2).sum()))

def fit(parts):
    return 1 - sum(p[0] for p in parts) / max(sum(p[1] for p in parts), 1e-12)

@torch.no_grad()
def base_pass(split):
    # the unedited samples: latent values [n, T, L], SAE fit, predictions, each sample's mean over its tokens [n, d]
    x = site.x_raw[BASE[split]]
    acts = runner.acts(x)
    F, v = [], []
    for s0 in range(0, len(x), 64):
        f, e = encode(acts[s0:s0 + 64])
        F.append(f.half().cpu()); v.append(e)
    return torch.cat(F), fit(v), predict(x), torch.as_tensor(acts, dtype=torch.float32).mean(1)

def masks(t0):
    # near / far masks [n, T] for an edit at t0. GTN step tower (causal): a token sees only earlier steps, so near =
    # t0 - 1 (the spike starts there) to t0 + LOCAL_HALF, and far = at least FAR_MIN steps AFTER the edit
    dt = torch.as_tensor(t0, device=DEV)[:, None]
    if site.use_past:
        mn, mf = (TT >= dt - 1) & (TT <= dt + LOCAL_HALF), TT >= dt + FAR_MIN
    else:
        dist = (TT - dt).abs()
        mn, mf = dist <= LOCAL_HALF, dist >= FAR_MIN
    return mn.float(), mf.float()

@torch.no_grad()
def condition(split, x_new, F0, t0, pred0, M0, local):
    # change of every latent vs the unedited sample [n, L]: near / far the edit, the whole sample, its 95th percentile
    acts = runner.acts(x_new)
    out, v = {k: [] for k in ('near', 'far', 'whole', 'peak')}, []
    for s0 in range(0, len(x_new), 64):
        sl = slice(s0, s0 + 64)
        f, e = encode(acts[sl], M0[sl] if local else None)
        f0 = F0[sl].to(DEV).float()
        d = f - f0
        mn, mf = masks(t0[sl])
        out['near'].append((d * mn[..., None]).sum(1) / mn.sum(1, keepdim=True).clamp_min(1))
        out['far'].append((d * mf[..., None]).sum(1) / mf.sum(1, keepdim=True).clamp_min(1))
        out['whole'].append(d.mean(1))
        out['peak'].append(torch.quantile(f, 0.95, dim=1) - torch.quantile(f0, 0.95, dim=1))
        if split == 'find':                           # activity counts; rare latents keep their non-zero values
            N_ACTIVE_EDIT.add_((f > 0).sum((0, 1)).cpu())
            if len(RARE):
                fr = f[..., RARE_T].reshape(-1, len(RARE))
                ii = fr.nonzero()
                if len(ii) > 20000:
                    ii = ii[torch.randperm(len(ii), device=ii.device)[:20000]]
                RARE_VALS.append((ii[:, 1].cpu(), fr[ii[:, 0], ii[:, 1]].float().cpu()))
        v.append(e)
    pred = predict(x_new)
    flips = float((pred != pred0).mean()) if pred is not None and pred0 is not None else float('nan')
    return {**{k: torch.cat(w).half().cpu() for k, w in out.items()}, 'fit': fit(v), 'flips': flips}

BASEPASS = {s: base_pass(s) for s in BASE}
# a latent's typical active value: the 99th percentile of its non-zero values on the unedited MI-train samples
F0 = BASEPASS['find'][0].float().reshape(-1, L)
N_ACTIVE_ORIG = (F0 > 0).sum(0).numpy()
typical = np.full(L, np.nan)
step = max(1, 8_000_000 // F0.shape[0])
for c0 in range(0, L, step):
    v = F0[:, c0:c0 + step].clone()
    v[v <= 0] = float('nan')
    typical[c0:c0 + step] = torch.nanquantile(v.to(DEV), 0.99, dim=0).cpu().numpy()
del F0
RARE = np.flatnonzero(N_ACTIVE_ORIG < MIN_ACTIVE)            # too rarely active on real samples for that
RARE_T = torch.as_tensor(RARE, device=DEV, dtype=torch.long)
RARE_VALS, N_ACTIVE_EDIT = [], torch.zeros(L, dtype=torch.long)

def is_random(p):                                 # does the edit have random parts? (two seeds -> two different edits)
    x4, t4 = site.x_raw[BASE['find'][:4]], T0['find'][:4]
    return not np.allclose(make_edit(x4, p, p['strengths'][-1], t4, 1), make_edit(x4, p, p['strengths'][-1], t4, 2))

RANDOM_EDIT = {p['name']: is_random(p) for p in PROBES}

def edit_and_control(x0, p, s, t0, seed):
    # edit, control and (spike) the second control; placebo: both controls are a placebo
    y = make_edit(x0, p, s, t0, seed)
    if not PLACEBO:
        return y, make_control(x0, y, p, s, t0, seed), make_control2(x0, p, s, t0, seed) if 'control2' in p else None
    if RANDOM_EDIT[p['name']]:                    # placebo: a second draw of the same edit
        z = make_edit(x0, p, s, t0, seed + 104729)
        return y, z, z if 'control2' in p else None
    z = make_control(x0, y, p, s, t0, seed)       # placebo, no random parts: swap edit and control in a random half
    sw = np.random.default_rng(seed + 1).random(len(x0)) < 0.5
    y, z = np.where(sw[:, None, None], z, y), np.where(sw[:, None, None], y, z)
    return y, z, z if 'control2' in p else None

RES = {}
for split in BASE:
    x0 = site.x_raw[BASE[split]]
    F0s, fit0, pred0, M0s = BASEPASS[split]
    for p in PROBES:
        for k, s in enumerate(p['strengths']):
            y, z, z2 = edit_and_control(x0, p, s, T0[split], probe_seed(split, p['name'], k))
            RES[(split, p['name'], k, 'edit')] = condition(split, y, F0s, T0[split], pred0, M0s, p['local'])
            RES[(split, p['name'], k, 'control')] = condition(split, z, F0s, T0[split], pred0, M0s, p['local'])
            if z2 is not None:
                RES[(split, p['name'], k, 'control2')] = condition(split, z2, F0s, T0[split], pred0, M0s, p['local'])
    print('{}: done ({:.0f} s)'.format(split, time.time() - t_start))

# edit-only latents: rarely active on real samples, so their typical value comes from the edited ones
EDIT_ONLY = np.zeros(L, bool)
if len(RARE) and RARE_VALS:
    cols = torch.cat([c for c, _ in RARE_VALS]).numpy()
    vals = torch.cat([v for _, v in RARE_VALS]).numpy()
    for i, j in enumerate(RARE):
        vj = vals[cols == i]
        if len(vj) >= MIN_ACTIVE:
            typical[j], EDIT_ONLY[j] = np.quantile(vj, 0.99), True
N_ACTIVE = N_ACTIVE_ORIG + N_ACTIVE_EDIT.numpy()
CAN_NAME = (N_ACTIVE_ORIG >= MIN_ACTIVE) | EDIT_ONLY
typical = np.where(np.isfinite(typical) & (typical > 0), typical, np.nan)   # never active: no typical value, no name
print('latents active at least {} times on the unedited samples: {} of {}; edit-only: {}; too rarely active to be '
      'named: {}'.format(MIN_ACTIVE, int((N_ACTIVE_ORIG >= MIN_ACTIVE).sum()), L, int(EDIT_ONLY.sum()),
                         int((~CAN_NAME).sum())))
if PLACEBO:
    print('PLACEBO RUN: probes with random parts use a 2nd draw of the edit as control: {}'.format(
        [n for n, r in RANDOM_EDIT.items() if r]))

fit0 = BASEPASS['find'][1]
offd = pd.DataFrame([dict(property=PROBE[n]['property'], probe=n, sae_fit_unedited=fit0,
                          sae_fit_edit=RES[('find', n, 2, 'edit')]['fit'],
                          sae_fit_control=RES[('find', n, 2, 'control')]['fit'],
                          predictions_changed=RES[('find', n, 2, 'edit')]['flips']) for n in PROBE])
offd['far_from_training_data'] = offd.sae_fit_edit < fit0 - 0.15
print('SAE fit on unedited samples: {:.3f} (training log: {:.3f}). Strongest strength of every probe:'.format(
    fit0, r1['chosen']['logged_val_var_explained']))
display(offd.assign(probe=offd.probe.map(LBL)).set_index('probe').round(3))'''

RESP_MD = r'''## 7. Which latents respond to each probe
For every latent and probe, the latent's change for the edit is compared with its change for the control **in the same
{sample}** (a paired test). A latent **responds** to a probe when all of these hold:
1. **size:** at the strongest strength the edit moves it by at least `EFF_MIN` (10%) of its typical active value more
   than the control does;
2. **clear:** the paired difference is clear over the {samples} after correcting for the many tests (Benjamini-Hochberg,
   false discovery rate `Q_FDR` over all latents x probes x groups);
3. **dose:** it grows with the strength (same direction at all 3 strengths, each at least 80% of the previous one);
4. **seen again:** on the MI-test {samples} ({other}) it moves the same way in the same group, paired
   `p < P_CONFIRM` divided by the number of groups in which it passes 1-3 (so more groups do not give more chances);
5. **active enough:** the latent is active at least `MIN_ACTIVE` times;
6. **spikes only:** it passes 1-4 against **both** controls, the gentle bump of the same energy and the gentle bump of
   the same area, in the same direction (otherwise it may follow a local level change, not a sharp transition).

The rule is tested over all {samples} **and** inside each {group}; `{group_col}` says where the response is (a latent
may respond in some {groups} only).

Columns: `effect` = the response as a share of the latent's typical active value (positive: the latent rises, negative:
it drops); `d` = the paired difference divided by its spread over the {samples} (a size that does not grow with the
number of {samples}); `q` = the corrected p-value. Notes: `also reacts to the control` = the control alone moves the
latent at least half as much as the difference (only for probes whose control is not the other value of the same
property); `edit-only` = rarely active on real {samples}; `spread over the {sample}` = a spike / step response that is not
clearly larger at the edit than far from it; `far from training data` = see section 6.

A latent that does not respond on its mean but does on its peaks (the {sample}'s 95th percentile) is listed separately
as `peak only`: it is a hint (a sparse latent), never a name.'''

RESP = r'''from scipy import stats
GROUPS = ['all'] + list(site.class_names)
GM = {s: [np.ones(len(BASE[s]), bool)] + [site.y_true[BASE[s]] == k for k in range(K)] for s in BASE}

def arr(split, name, k, kind, key):
    return RES[(split, name, k, kind)][key].float().numpy()

def gstats(split, name, k, key, ctrl='control'):
    # paired over the samples of each group: diff = (edit change) - (control change), one value per sample and latent.
    # Returns dict of [G, L] arrays: D mean diff, t, p (two-sided), d = mean / SD, C mean control change
    e, c = arr(split, name, k, 'edit', key), arr(split, name, k, ctrl, key)
    out = {q: [] for q in ('D', 't', 'p', 'd', 'C')}
    for m in GM[split]:
        n = int(m.sum())
        diff = (e[m] - c[m]).astype(np.float64)
        mean = diff.mean(0)
        sd = diff.std(0, ddof=1) if n > 1 else np.zeros_like(mean)
        good = sd > 1e-12
        dd = np.where(good, mean / np.where(good, sd, 1.0), 0.0)
        t = dd * np.sqrt(n)
        out['D'].append(mean); out['t'].append(t); out['d'].append(dd)
        out['p'].append(np.where(good, 2 * stats.t.sf(np.abs(t), max(n - 1, 1)), 1.0))
        out['C'].append(c[m].mean(0))
    return {q: np.stack(v) for q, v in out.items()}

def bh(p):
    # Benjamini-Hochberg q-values of an array of p-values (any shape)
    flat = np.asarray(p, dtype=np.float64).ravel()
    o = np.argsort(flat)
    q = flat[o] * len(flat) / np.arange(1, len(flat) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(flat)
    out[o] = np.minimum(q, 1.0)
    return out.reshape(np.shape(p))

S, S2 = {}, {}                                      # S2: spikes against their second control (same-area bump)
for p in PROBES:
    key = 'near' if p['local'] else 'whole'
    S[p['name']] = dict(s1=gstats('find', p['name'], 0, key), s2=gstats('find', p['name'], 1, key),
                        s3=gstats('find', p['name'], 2, key), c=gstats('confirm', p['name'], 2, key),
                        peak=gstats('find', p['name'], 2, 'peak'), peak_c=gstats('confirm', p['name'], 2, 'peak'),
                        far=gstats('find', p['name'], 2, 'far') if p['local'] else None)
    if 'control2' in p:
        S2[p['name']] = {q: gstats(sp_, p['name'], k, kk, 'control2')
                         for q, sp_, k, kk in (('s1', 'find', 0, key), ('s2', 'find', 1, key), ('s3', 'find', 2, key),
                                               ('c', 'confirm', 2, key), ('peak', 'find', 2, 'peak'),
                                               ('peak_c', 'confirm', 2, 'peak'))}
# Benjamini-Hochberg over every test: latents x probes x groups (+ the spikes' second control)
_q = bh(np.stack([S[p['name']]['s3']['p'] for p in PROBES] + [S2[n]['s3']['p'] for n in S2]))
QV, QV2 = _q[:len(PROBES)], {n: _q[len(PROBES) + i] for i, n in enumerate(S2)}

def rule(s, qv):
    # the response rule on one set of tests -> (passes [G, L], effects at the 3 strengths, and each condition)
    e1, e2, e3 = (s[k]['D'] / typical for k in ('s1', 's2', 's3'))
    sgn = np.sign(e3)
    big = np.abs(e3) >= EFF_MIN
    sig = qv <= Q_FDR
    dose = (np.sign(e1) == sgn) & (np.sign(e2) == sgn) & (sgn * e2 >= 0.8 * sgn * e1) & (sgn * e3 >= 0.8 * sgn * e2)
    # seen again on MI-test in the same group; the threshold is divided by the number of groups that pass on MI-train,
    # so a latent passing in many groups does not get more chances to be "seen again" by luck
    n_try = np.maximum((big & sig & dose).sum(0), 1)                                    # [L]
    rep = (np.sign(s['c']['D']) == sgn) & (s['c']['p'] < P_CONFIRM / n_try[None, :])
    return big & sig & dose & rep & CAN_NAME[None, :], (e1, e2, e3), (big, sig, dose, rep)

FAR = set(offd.probe[offd.far_from_training_data])
rows, full, peaks, level_only = [], [], [], []
for ip, p in enumerate(PROBES):
    s = S[p['name']]
    ok, (e1, e2, e3), (big, sig, dose, rep) = rule(s, QV[ip])                          # [G, L]
    ok2 = np.ones_like(ok)
    if p['name'] in S2:                           # spike: must also pass against the same-area bump, same direction
        ok2, (_, _, e3b), _ = rule(S2[p['name']], QV2[p['name']])
        ok2 = ok2 & (np.sign(e3b) == np.sign(e3))
        lo = ok.any(0) & ~(ok & ok2).any(0)
        if lo.any():
            level_only.append(pd.DataFrame(dict(latent=np.flatnonzero(lo), probe=p['name'], effect=e3[0, lo])))
        ok = ok & ok2
    react = np.zeros_like(ok) if p['contrast'] else np.abs(s['s3']['D']) < 2 * np.abs(s['s3']['C'])
    at_edit = (np.abs(s['s3']['D']) >= 2 * (np.abs(s['far']['D']) + 0.02 * typical)) if p['local'] else np.ones_like(ok)
    pk = s['peak']['D'] / typical
    peak_ok = (np.abs(pk) >= EFF_MIN) & (s['peak']['p'] < 0.001) & (np.sign(s['peak_c']['D']) == np.sign(pk)) & \
              (s['peak_c']['p'] < P_CONFIRM) & CAN_NAME[None, :]
    if p['name'] in S2:                           # spike peaks: also against the same-area bump, same direction
        s2_ = S2[p['name']]
        pk2 = s2_['peak']['D'] / typical
        peak_ok &= (np.abs(pk2) >= EFF_MIN) & (s2_['peak']['p'] < 0.001) & (np.sign(pk2) == np.sign(pk)) & \
                   (np.sign(s2_['peak_c']['D']) == np.sign(pk)) & (s2_['peak_c']['p'] < P_CONFIRM)
    for g, gname in enumerate(GROUPS):                # the full table: every latent x probe x group
        full.append(pd.DataFrame(dict(
            latent=np.arange(L), probe=p['name'], property=p['property'], group=gname, effect=e3[g], d=s['s3']['d'][g],
            t=s['s3']['t'][g], p=s['s3']['p'][g], q=QV[ip, g], effect_strength1=e1[g], effect_strength2=e2[g],
            effect_confirm=s['c']['D'][g] / typical, p_confirm=s['c']['p'][g], control_change=s['s3']['C'][g] / typical,
            peak_effect=pk[g], size_ok=big[g], clear=sig[g], dose_ok=dose[g], seen_again=rep[g], active_enough=CAN_NAME,
            passes_control2=ok2[g] if p['name'] in S2 else np.nan,
            responds=ok[g], reacts_to_control=react[g], at_edit=at_edit[g] if p['local'] else np.nan)))
    pass_any = ok.any(0)
    g_best = np.where(pass_any, np.argmax(np.where(ok, np.abs(e3), -1), 0), np.argmax(np.abs(s['s3']['t']), 0))
    j = np.arange(L)
    notes = [[] for _ in range(L)]
    for jj in j:
        g = g_best[jj]
        if p['name'] in FAR: notes[jj].append('probe far from training data')
        if EDIT_ONLY[jj]: notes[jj].append('edit-only')
        if react[g, jj]: notes[jj].append('also reacts to the control')
        if p['local'] and not at_edit[g, jj]: notes[jj].append('spread over the ' + SAMPLE)
    rows.append(pd.DataFrame({'latent': j, 'probe': p['name'], 'property': p['property'],
                              GROUP_COL: [GROUPS[g] for g in g_best], 'effect': e3[g_best, j],
                              'd': s['s3']['d'][g_best, j], 't': s['s3']['t'][g_best, j], 'q': QV[ip][g_best, j],
                              'effect_confirm': s['c']['D'][g_best, j] / typical, 'responds': pass_any,
                              'passing': [' + '.join(GROUPS[q] for q in np.flatnonzero(ok[:, jj])) for jj in j],
                              'at_edit': at_edit[g_best, j] if p['local'] else None,
                              'note': ['; '.join(n) for n in notes]}))
    po = peak_ok[0] & ~pass_any                        # peak only, over all samples
    if po.any():
        peaks.append(pd.DataFrame(dict(latent=j[po], probe=p['name'], property=p['property'], peak_effect=pk[0, po])))
EFF = pd.concat(rows, ignore_index=True)
FULL = pd.concat(full, ignore_index=True)
PEAK = pd.concat(peaks, ignore_index=True) if peaks else pd.DataFrame(columns=['latent', 'probe', 'property',
                                                                                'peak_effect'])
LEVEL_ONLY = pd.concat(level_only, ignore_index=True) if level_only else pd.DataFrame(columns=['latent', 'probe',
                                                                                              'effect'])
R = EFF[EFF.responds].copy()
print('latents that respond to at least one probe: {} of {} ({} more respond on their peaks only)'.format(
    R.latent.nunique(), L, len(set(PEAK.latent) - set(R.latent))))
if len(LEVEL_ONLY):
    print('{} latents respond to a spike against the same-energy bump but not against the same-area bump (may be a '
          'local level change, not a sharp transition): {}'.format(LEVEL_ONLY.latent.nunique(),
                                                                   sorted(LEVEL_ONLY.latent.unique())[:30]))
display(R.groupby('probe').agg(latents=('latent', 'nunique'), rise=('effect', lambda v: int((v > 0).sum())),
                               drop=('effect', lambda v: int((v < 0).sum())))
         .reindex(list(PROBE)).fillna(0).astype(int).rename(index=LBL).rename_axis('probe'))'''

PROP_MD = r'''## 8. Result: the latents of each property
For every property: how many latents respond, the `TOP_N` strongest ones in each direction (listed by latent number,
with the effect: + rises, - drops) and the single strongest latent. A latent can appear under several properties.

A property with **no** latent can mean: the model does not use it at this layer, or it is spread over many latents
(none passes alone), or it sits in what the centring removes (the window's average: whole-window changes such as a
larger amplitude in a still activity can be partly invisible to the SAE).'''

PROP = r'''def fmt(g, sign):
    g = g[np.sign(g.effect) == sign].sort_values('effect', key=np.abs, ascending=False).head(TOP_N).sort_values('latent')
    return ', '.join('{} ({:+.2f})'.format(int(r.latent), r.effect) for r in g.itertuples()) or '-'

def per_latent(prop):                             # the strongest response of every latent to this property's probes
    g = R[R.property == prop]
    return g.reindex(g.effect.abs().sort_values(ascending=False).index).drop_duplicates('latent')

prop_rows = []
for prop in PROPERTIES:
    g = per_latent(prop)
    top = g.iloc[0] if len(g) else None
    prop_rows.append(dict(property=prop, n_latents=len(g), rise=fmt(g, 1), drop=fmt(g, -1),
                          strongest_latent=int(top.latent) if top is not None else None,
                          strongest_probe=LBL[top.probe] if top is not None else '',
                          strongest_effect=round(float(top.effect), 3) if top is not None else None,
                          note=top.note if top is not None else 'no latent responds'))
BYPROP = pd.DataFrame(prop_rows)
BYPROP.to_csv(os.path.join(OUT, 'latents_per_property.csv'), index=False)
display(BYPROP)

n_up = np.array([int((per_latent(pr).effect > 0).sum()) for pr in PROPERTIES])
n_dn = np.array([int((per_latent(pr).effect < 0).sum()) for pr in PROPERTIES])
xmax = max(1, int((n_up + n_dn).max()))
fig, ax = plt.subplots(figsize=(10, 0.5 * len(PROPERTIES) + 1.3), constrained_layout=True)
yy = np.arange(len(PROPERTIES))
ax.barh(yy, n_up, color='#1f5fa8', height=0.62, label='rises')
ax.barh(yy, n_dn, left=n_up, color='#b23b2e', height=0.62, label='drops')
for y_, u, d_ in zip(yy, n_up, n_dn):             # counts on the bars and the total after each bar
    if u >= 0.06 * xmax:
        ax.text(u / 2, y_, str(u), ha='center', va='center', color='white', fontsize=8)
    if d_ >= 0.06 * xmax:
        ax.text(u + d_ / 2, y_, str(d_), ha='center', va='center', color='white', fontsize=8)
    ax.text(u + d_ + 0.01 * xmax, y_, '{} latent{}'.format(u + d_, '' if u + d_ == 1 else 's'), va='center', fontsize=8)
ax.set_yticks(yy); ax.set_yticklabels(PROPERTIES); ax.invert_yaxis()
ax.set_xlim(0, xmax * 1.18); ax.set_xlabel('latents that respond')
for sp_ in ('top', 'right'):
    ax.spines[sp_].set_visible(False)
ax.legend(frameon=False, loc='lower right')
ax.set_title('Latents per property (a latent can count under several properties)', loc='left')
BAR_FIG = fig
plt.show()'''

RDC_MD = r'''## 9. Real-data check of every named latent
The probes show what a latent **responds to** when the input is edited. This section asks whether the latent also
**follows that property in real, unedited {samples}**: for every named latent and each of its properties, the
property is measured on real MI-test {samples} ({other}) with the standard definitions (`sae_standard`), on one series
(UCI HAR: the body acceleration x; PEMS-SF: the mean occupancy of all sensors), in a stretch around every token.

Tokens of one {sample} are not independent (the stretches around neighbouring tokens overlap), so the check works **per {sample}**: the
latent's mean over the {sample} against the property's mean over the {sample}, a Spearman correlation over the
{samples} of the latent's {group} (all {samples} if it responds over all of them), then Benjamini-Hochberg over every
latent x property test.

* **confirmed**: a clear correlation in the direction the probe predicts (the direction comes from the control check,
  section 5: which way the probe moves this measure);
* **wrong direction**: a clear correlation the other way; the name gets "(wrong direction on real data)";
* **not confirmed**: no clear correlation, or the latent is hardly active on real {samples}; the name gets "(not
  confirmed on real data)";
* **not checkable**: no real-data measure (spikes and steps are rare in real {samples}; UCI HAR phase between rotation
  and acceleration has no reliable token measure; see section 5).'''

NC_DATA = r'''# token properties of real samples (sae_standard definitions) and the SAE on the same samples:
# MI-train to fit the read-outs of section 13, MI-test to score them and to check every named latent
import warnings
if DATASET == 'UCIHAR':
    NC_SERIES = 'body acceleration x'
    NC_PROPS = {'Amplitude': ('amplitude', 'medium'), 'Frequency': ('spectral_centroid', 'long'),
                'Bandwidth': ('spectral_entropy', 'long'), 'Periodicity': ('periodicity', 'long'),
                'Trend': ('trend_slope', 'medium')}
else:
    NC_SERIES = 'mean occupancy of all sensors'
    NC_PROPS = {'Amplitude': ('amplitude', 'medium'), 'Frequency': ('spectral_centroid', 'spec'),
                'Phase': ('phase_shift', 'long'), 'Bandwidth': ('spectral_entropy', 'spec'),
                'Periodicity': ('periodicity', 'spec'), 'Seasonality': ('seasonal_amplitude', 'long'),
                'Trend': ('trend_slope', 'medium')}
NC_PROPS = {k: v for k, v in NC_PROPS.items() if k in PROPERTIES}

def nc_series(x):
    x = np.asarray(x, np.float64)
    return x[:, :, 0] if DATASET == 'UCIHAR' else x.mean(-1)

NC_REF = nc_series(site.x_raw[site.mi_split == 0]).mean(0)[None, :]      # PEMS-SF: the average day (MI-train)

def token_props(x):
    # property family -> [n, T]: the property in a window around every token (NaN where the window does not fit)
    y, out = nc_series(x), {}
    for fam, (m, w) in NC_PROPS.items():
        h = sp.window_half(settings, DATASET, w) or settings.windows[DATASET]['long']
        if m == 'phase_shift':                     # lag against the average day (positive = later)
            Lg = int(getattr(settings, 'shift_max_lag', 6))
            out[fam] = sp._place(sp.window_lag(y, NC_REF, h, Lg), T, h + Lg)
        elif m == 'seasonal_amplitude':            # size of the typical daily pattern in the window
            ys = sp._sw(y, 2 * h + 1); rs = sp._sw(np.broadcast_to(NC_REF, y.shape), 2 * h + 1)
            ys, rs = ys - ys.mean(-1, keepdims=True), rs - rs.mean(-1, keepdims=True)
            out[fam] = sp._place((ys * rs).sum(-1) / np.maximum((rs ** 2).sum(-1), 1e-18), T, h)
        else:
            v = st._chunked(y, 2 * h + 1, [m], fs=FS_B, min_lag=int(getattr(settings, 'acf_min_lag', 2)), rate=RATE)[m]
            out[fam] = sp._place(v, T, h)
    return out

@torch.no_grad()
def nc_arrays(idx, seed):
    # a random sample of N_TOK tokens: raw / centred activations, latent values, token properties; and per sample:
    # the mean of every latent and of every property
    props = token_props(site.x_raw[idx])
    tok = np.sort(np.random.default_rng(seed).permutation(len(idx) * T)[:N_TOK])
    raw_, cen_, f_, fw_ = [], [], [], []
    for s0 in range(0, len(idx), 32):
        raw = torch.as_tensor(site.load_acts(idx[s0:s0 + 32]), dtype=torch.float32, device=DEV)
        n_, d_ = raw.shape[0], raw.shape[-1]
        c = an.sw.center(raw)
        f = torch.relu((c.reshape(-1, d_) * SCALE) @ W_enc + b_enc)
        fw_.append(f.view(n_, T, -1).mean(1).cpu().numpy())
        si = torch.as_tensor(tok[(tok >= s0 * T) & (tok < (s0 + n_) * T)] - s0 * T, device=DEV, dtype=torch.long)
        raw_.append(raw.reshape(-1, d_)[si].cpu().numpy()); cen_.append(c.reshape(-1, d_)[si].cpu().numpy())
        f_.append(f[si].cpu().numpy())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)          # samples where a window never fits
        pw = {k: np.nanmean(v, 1) for k, v in props.items()}
    return dict(idx=idx, y=site.y_true[idx], raw=np.concatenate(raw_), cen=np.concatenate(cen_),
                f=np.concatenate(f_), fw=np.concatenate(fw_), win=tok // T,
                props={k: v.reshape(-1)[tok] for k, v in props.items()}, pw=pw)

_rng_nc = np.random.default_rng(SEED + 2)
NC_IDX = {}
for nm_, code_ in (('lab', 0), ('chk', 1)):
    _c = np.flatnonzero(site.mi_split == code_)
    NC_IDX[nm_] = np.sort(_rng_nc.choice(_c, min(N_NC, len(_c)), replace=False))
NC = {k: nc_arrays(v, SEED + 3 + i) for i, (k, v) in enumerate(NC_IDX.items())}
print('real-data properties on the {}: {} | not checkable: {}'.format(
    NC_SERIES, ', '.join('{} ({} window)'.format(k, w) for k, (_, w) in NC_PROPS.items()),
    ', '.join(p for p in PROPERTIES if p not in NC_PROPS) or '-'))
print('MI-train {} {}s, MI-test {} {}s; {} tokens each for the read-outs'.format(
    len(NC_IDX['lab']), SAMPLE, len(NC_IDX['chk']), SAMPLE, len(NC['chk']['win'])))'''

RDC = r'''from scipy.stats import spearmanr
def probe_sign(probe, measure):
    # +1 / -1: which way the probe's edit moves this measure (control check, strongest strength); 0 = not clearly
    t = CTRL_TAB[(CTRL_TAB.probe == probe) & (CTRL_TAB.vs == 'control') & (CTRL_TAB.measured == measure)
                 & (CTRL_TAB.strength == 3)]
    return int(np.sign(t.diff_sd.iloc[0])) if len(t) and abs(t.diff_sd.iloc[0]) >= CTRL_LO else 0

ck = NC['chk']
best_ = R.reindex(R.d.abs().sort_values(ascending=False).index).drop_duplicates(['latent', 'property'])
rc_rows = []
for r in best_.itertuples():                      # every named latent x property, through its clearest probe
    j = int(r.latent)
    row = dict(latent=j, property=r.property, probe=r.probe, n_samples=0, expected=0, rho=np.nan, p=np.nan, reason='')
    if r.property not in NC_PROPS:
        row.update(status='not checkable', reason='no real-data measure'); rc_rows.append(row); continue
    sgn = probe_sign(r.probe, NC_PROPS[r.property][0])
    if sgn == 0:
        row.update(status='not checkable', reason='the probe does not move this measure clearly (section 5)')
        rc_rows.append(row); continue
    grp = [g for g in str(r.passing).split(' + ') if g]
    use = np.ones(len(ck['y']), bool) if ('all' in grp or not grp) else \
        np.isin(np.asarray(site.class_names)[ck['y']], grp)
    xv, yv = ck['fw'][use, j], ck['pw'][r.property][use]
    ok = np.isfinite(yv)
    xv, yv = xv[ok], yv[ok]
    row.update(n_samples=int(ok.sum()), expected=int(np.sign(r.effect)) * sgn)
    if len(xv) < 20 or np.ptp(xv) <= 0 or np.ptp(yv) <= 0:
        row.update(p=1.0, reason='hardly active on real {}s'.format(SAMPLE) if np.ptp(xv) <= 0 else 'too few samples')
    else:
        rho, p = spearmanr(xv, yv)
        row.update(rho=float(rho), p=float(p) if np.isfinite(p) else 1.0)
    rc_rows.append(row)
RC = pd.DataFrame(rc_rows, columns=['latent', 'property', 'probe', 'n_samples', 'expected', 'rho', 'p', 'reason',
                                    'status'])
_t = RC.p.notna().to_numpy()
RC['q'] = np.nan
if _t.any():
    RC.loc[_t, 'q'] = bh(RC.loc[_t, 'p'].to_numpy())
    clear = RC.q <= Q_FDR
    RC.loc[_t, 'status'] = np.where((clear & (np.sign(RC.rho) == RC.expected))[_t], 'confirmed',
                                    np.where((clear & (np.sign(RC.rho) == -RC.expected))[_t], 'wrong direction',
                                             'not confirmed'))
REAL = {(int(a), b): c for a, b, c in zip(RC.latent, RC.property, RC.status)}
print('real-data check of every named latent x property (per {}; Spearman, Benjamini-Hochberg):'.format(SAMPLE))
display(RC.pivot_table(index='property', columns='status', values='latent', aggfunc='count', fill_value=0)
        .reindex([p for p in PROPERTIES if p in set(RC.property)]))
bad = RC[RC.status.isin(['wrong direction', 'not confirmed'])].sort_values(['property', 'latent'])
if len(bad):
    display(bad.assign(probe=bad.probe.map(LBL))[['latent', 'property', 'probe', 'status', 'rho', 'q', 'n_samples',
                                                  'reason']].set_index('latent').round(3).head(60))'''

LAT_MD = r'''## 10. Result: the name of each latent
A latent's name comes from **which properties it responds to** (pass or fail, section 7), not from how large the
responses are: the probes have different strengths, so a larger response to one probe does not mean the latent is more
about that property.
* **one property** -> the property's name ("Frequency"), with the direction in `label` ("rises when ...");
* **2-3 properties** -> "P + Q", the property with the largest `d` first; **"P or Q"** when the control check
  (section 5) found that P's probe also changes Q (or Q's probe P), so the two cannot be told apart;
* **`GENERAL_N` (4) or more properties** -> **general**: it follows almost any change of the input rather than one
  property;
* a property the real-data check (section 9) did not confirm is written "P (not confirmed on real data)", one it found
  the other way round "P (wrong direction on real data)"; `real_data` lists every property's result;
* UCI HAR: a "Sharp transition" that rests on the sudden-step probe alone is written "Sharp transition or local
  trend": on real UCI HAR data that probe changes the local trend more than the steepest slope (section 5), and there is no
  local-trend probe to tell the two apart.

`label` is a sentence: how the latent responds to its first property; `note`
collects the warnings of section 7 (`edit-only`, `also reacts to the control`, ...). The table is grouped by main
property (in the order of section 8), latent numbers in order inside each group; general latents come last. The saved
file `property_per_latent.csv` has every column.'''

LAT = r'''def join_names(props, disp=None):
    # properties a probe of the other confounds (section 5) cannot be told apart: "P or Q"; the others "P + Q".
    # disp: the text written for a property (with "or local trend" / the real-data result)
    disp = disp or {}
    groups = []
    for pr in props:
        for g_ in groups:
            if any(pr in CONFOUND.get(q, ()) or q in CONFOUND.get(pr, ()) for q in g_):
                g_.append(pr)
                break
        else:
            groups.append([pr])
    return ' + '.join(' or '.join(disp.get(p_, p_) for p_ in g_) for g_ in groups)

SUFFIX = {'not confirmed': ' (not confirmed on real data)', 'wrong direction': ' (wrong direction on real data)'}
lat_rows = []
for j, g in R.groupby('latent'):
    g = g.reindex(g.d.abs().sort_values(ascending=False).index)      # largest standardized response first
    best = g.drop_duplicates('property')                                # each property's clearest probe
    props = list(best.property)
    top = best.iloc[0]
    p = PROBE[top.probe]
    general = len(props) >= GENERAL_N
    where = '' if pd.isna(top.at_edit) else (' (at the edit)' if top.at_edit else ' (whole {})'.format(SAMPLE))
    also = ['{} ({})'.format(r.property, 'rises' if r.effect > 0 else 'drops') for r in best.iloc[1:].itertuples()]
    notes = list(dict.fromkeys(n for s_ in g.note for n in s_.split('; ') if n))
    disp = {}
    for pr in props:                              # "or local trend" when the property rests only on such a probe
        alt = {PROBE[n_].get('or_also') for n_ in g[g.property == pr].probe}
        disp[pr] = pr + (' or ' + next(iter(alt)) if len(alt) == 1 and None not in alt else '') + \
            SUFFIX.get(REAL.get((int(j), pr), ''), '')
    or_txt = ' (or a {}: this probe also changes it, section 5)'.format(p['or_also']) \
        if p.get('or_also') and disp[top.property].startswith(top.property + ' or ') else ''
    lat_rows.append(dict(latent=int(j), name='general ({} properties)'.format(len(props)) if general else
                         join_names(props, disp), main_property=top.property,
                         label='{} when {}{}{}'.format('rises' if top.effect > 0 else 'drops', p['when'], where, or_txt)
                         + ('; also: ' + ', '.join(also) if also else ''),
                         effect=round(float(top.effect), 3), d=round(float(top.d), 2), q=float(top.q),
                         n_properties=len(props), general=general, edit_only=bool(EDIT_ONLY[j]),
                         groups_only='all' not in top.passing.split(' + '),
                         real_data='; '.join('{}: {}'.format(pr, REAL.get((int(j), pr), 'not checkable'))
                                             for pr in props),
                         other_properties=', '.join(props[1:]), note='; '.join(notes)))
BYLAT = pd.DataFrame(lat_rows).sort_values('d', key=np.abs, ascending=False) if lat_rows else pd.DataFrame(
    columns=['latent', 'name', 'main_property', 'label', 'effect', 'd', 'q', 'n_properties', 'general', 'edit_only',
             'groups_only', 'real_data', 'other_properties', 'note'])
BYLAT.to_csv(os.path.join(OUT, 'property_per_latent.csv'), index=False)
NAME_COUNTS = dict(placebo=bool(PLACEBO), latents=int(L), named=int(len(BYLAT)),
                   one_property=int((BYLAT.n_properties == 1).sum()) if len(BYLAT) else 0,
                   two_or_three=int(((BYLAT.n_properties > 1) & ~BYLAT.general).sum()) if len(BYLAT) else 0,
                   general=int(BYLAT.general.sum()) if len(BYLAT) else 0,
                   p_or_q=int(BYLAT.name.str.contains(' or ').sum()) if len(BYLAT) else 0,
                   confirmed=int(BYLAT.real_data.str.contains(': confirmed').sum()) if len(BYLAT) else 0,
                   not_confirmed=int(BYLAT.real_data.str.contains(': not confirmed').sum()) if len(BYLAT) else 0,
                   wrong_direction=int(BYLAT.real_data.str.contains(': wrong direction').sum()) if len(BYLAT) else 0,
                   edit_only=int(BYLAT.edit_only.sum()) if len(BYLAT) else 0,
                   peak_only=int(len(set(PEAK.latent) - set(R.latent))))
print('{named} latents named: {one_property} with one property, {two_or_three} with 2-3 ({p_or_q} of them "P or Q"), '
      '{general} general ({edit_only} edit-only); {peak_only} more respond on their peaks only; {rest} not named.\n'
      'Real data (section 9): {confirmed} with a confirmed property, {not_confirmed} with a property not confirmed, '
      '{wrong_direction} with a property in the wrong direction'.format(
          rest=L - NAME_COUNTS['named'], **NAME_COUNTS))
# shown grouped by main property (section 8 order), latent numbers in order; general latents last
SHOW = BYLAT.assign(_g=BYLAT.general.astype(bool), _o=BYLAT.main_property.map({p: i for i, p in enumerate(PROPERTIES)}))
SHOW = SHOW.sort_values(['_g', '_o', 'latent'])[['latent', 'name', 'label', 'd', 'real_data', 'note']].set_index('latent')
display(SHOW.head(80))
if len(BYLAT):
    display(BYLAT[~BYLAT.general].name.value_counts().rename('latents').to_frame())'''

HEAT_MD = r'''## 11. Latents x properties
**Main plot.** Columns: the signal properties. Rows: the latents named for a property, at most `TOP_HEAT` (10) per
property (the clearest ones, largest `d`), **all in one list in latent-number order** (top to bottom). A cell holds the
latent's effect for that property (strongest strength, as a share of the latent's typical active value: + rises,
- drops), and only when the latent is named for that property; a latent named for two properties has two filled cells.
One colour: the darker, the larger the change. An empty column: no latent is named for that property.

Two more plots, the same latents in the same order:
* **latents x probes**: the effect of every single probe (whether or not the latent is named for it): which probe
  gave the name, and how the latent reacts to the other probes; an empty cell: no change (below 0.005);
* **real-data check** (section 9): for every named latent and property, the result and the Spearman correlation.'''

HEAT = r'''# one latent order (ascending) for the three plots: the TOP_HEAT clearest latents of every property
PROP_EFF = R.reindex(R.effect.abs().sort_values(ascending=False).index).drop_duplicates(['latent', 'property']) \
    .pivot(index='latent', columns='property', values='effect').reindex(columns=PROPERTIES)   # NaN: not named for it
HEAT_PICK = {}
for prop in PROPERTIES:
    g = R[R.property == prop]
    g = g.reindex(g.d.abs().sort_values(ascending=False).index).drop_duplicates('latent').head(TOP_HEAT)
    HEAT_PICK[prop] = sorted(int(v) for v in g.latent)
HEAT_LATENTS = sorted({j for js in HEAT_PICK.values() for j in js})

def grid(V, xlabels, title, text=None, col_w=0.95, lim=None):
    # one colour (darker = larger |value|); V NaN = empty cell; text: what is written in each cell (default: V)
    A = np.abs(V)
    if lim is None:
        fin = A[np.isfinite(A)]
        lim = float(np.percentile(fin, 95)) if fin.size else 1.0
        lim = lim if np.isfinite(lim) and lim > 0 else 1.0
    fig, ax = plt.subplots(figsize=(max(col_w * len(xlabels) + 2.2, 6.5), 0.3 * len(HEAT_LATENTS) + 2.2),
                           constrained_layout=True)
    ax.imshow(A, cmap='Blues', vmin=-0.3 * lim, vmax=lim, aspect='auto', interpolation='nearest')
    for (i, k), v in np.ndenumerate(V):
        if np.isfinite(v):
            ax.text(k, i, '{:+.2f}'.format(v) if text is None else text[i][k], ha='center', va='center',
                    fontsize=7 if text is None else 6.5, color='white' if abs(v) > 0.6 * lim else '#111')
    ax.set_xticks(range(len(xlabels))); ax.set_xticklabels(xlabels, rotation=35, ha='right', fontsize=8.5)
    ax.set_yticks(range(len(HEAT_LATENTS))); ax.set_yticklabels([str(j) for j in HEAT_LATENTS], fontsize=8)
    ax.set_xticks(np.arange(len(xlabels) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(HEAT_LATENTS) + 1) - 0.5, minor=True)
    ax.grid(which='minor', color='#e3e3e3', lw=0.6)
    ax.tick_params(which='both', length=0)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    ax.set_ylabel('latent'); ax.set_title(title, loc='left', fontsize=10)
    return fig

HEAT_FIG = PROBE_FIG = REAL_FIG = None
if HEAT_LATENTS:
    HEAT_V = PROP_EFF.reindex(HEAT_LATENTS).to_numpy(float)
    HEAT_FIG = grid(HEAT_V, PROPERTIES, 'Latents x properties: effect at the strongest strength '
                    '(share of the typical active value; + rises, - drops)')
    plt.show()
    PV = EFF.pivot(index='latent', columns='probe', values='effect').reindex(index=HEAT_LATENTS, columns=list(PROBE))
    PV = PV.where(PV.abs() >= 0.005).to_numpy(float)
    PROBE_FIG = grid(PV, ['{} ({})'.format(PROBE[n]['label'], PROBE[n]['property']) for n in PROBE],
                     'Latents x probes: effect of every probe at the strongest strength (same latents)')
    plt.show()
    _rc = RC.set_index(['latent', 'property'])
    RV = np.full(HEAT_V.shape, np.nan); RT = [[''] * len(PROPERTIES) for _ in HEAT_LATENTS]
    for i, j in enumerate(HEAT_LATENTS):
        for k, prop in enumerate(PROPERTIES):
            if (j, prop) in _rc.index:
                x_ = _rc.loc[(j, prop)]
                RV[i, k] = 0.12                   # one light shade for every checked cell: the text gives the result
                RT[i][k] = x_.status + ('' if pd.isna(x_.rho) else '\n' + 'rho {:+.2f}'.format(x_.rho))
    REAL_FIG = grid(RV, PROPERTIES, 'Real-data check (section 9) of the same latents: result and Spearman rho',
                    text=RT, col_w=1.25, lim=1.0)
    plt.show()
else:
    print('no latent responds to any probe')'''

EX_MD = r'''## 12. Strongest example of each property
For each property, its strongest latent on one MI-test window (a subject not used to find the response): the window
where it moves most. Top: the edited channel, original vs edited. Bottom: the latent over time, original vs edited
(spike / step: the edit time dashed). This is one example; the names come from averages over many windows
(section 7), and a latent that rises in one part of a window and drops in another can average out there.'''

EX = r'''for prop in PROPERTIES:
    g = R[(R.property == prop)]
    if not len(g):
        print('{}: no latent responds'.format(prop))
        continue
    r = g.loc[g.effect.abs().idxmax()]
    p, j = PROBE[r.probe], int(r.latent)
    cand = np.flatnonzero(GM['confirm'][GROUPS.index(r[GROUP_COL])])
    key = 'near' if p['local'] else 'whole'
    i = int(cand[int(np.argmax(np.sign(r.effect) * arr('confirm', r.probe, 2, 'edit', key)[cand, j]))])
    x0, t0 = site.x_raw[BASE['confirm'][[i]]], T0['confirm'][[i]]
    y1 = make_edit(x0, p, p['strengths'][-1], t0, 1)
    a0 = runner.acts(x0)                          # spike / step: centred with the unedited sample's mean (section 6)
    f0, _ = encode(a0); f1, _ = encode(runner.acts(y1), a0.mean(1) if p['local'] else None)
    ch = main_channel(y1 - x0)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.4), sharex=True, constrained_layout=True)
    a1.plot(TSEC, x0[0, :, ch], color='#9aa5b1', label='original')
    a1.plot(TSEC, y1[0, :, ch], color='#1f5fa8', label='edited ({})'.format(p['label'].lower()))
    a1.set_ylabel(CH_PLAIN[ch]); a1.legend(frameon=False, fontsize=8)
    a2.plot(TSEC, f0[0, :, j].cpu().numpy(), color='#9aa5b1', label='latent, original')
    a2.plot(TSEC, f1[0, :, j].cpu().numpy(), color='#b23b2e', label='latent, edited')
    a2.set_ylabel('latent {} value'.format(j)); a2.set_xlabel('time (s)'); a2.legend(frameon=False, fontsize=8)
    for a in (a1, a2):
        for sp_ in ('top', 'right'):
            a.spines[sp_].set_visible(False)
        if p['local']:
            a.axvline(TSEC[t0[0]], color='#444', ls='--', lw=0.8)
    a1.set_title('Strongest example, {}: latent {} {} when {}\n(one MI-test window, subject {})'.format(
        prop, j, 'rises' if r.effect > 0 else 'drops', p['when'], site.subject_id[BASE['confirm'][i]]),
        loc='left', fontsize=9)
    plt.show()'''

NC_MD = r'''## 13. Naming check: do the names capture what the model encodes?
For every property with a real-data measure (section 9), linear read-outs (ridge regression, fitted on MI-train tokens,
R^2 on MI-test tokens) predict the property from three inputs, each with its own read-out:

1. the model's **original** activations: is the property in the model at this layer at all?
2. the **centred** activations (the SAE's input): does it survive the SAE's centring?
3. the SAE's **reconstruction**: does the SAE keep it?

Then the latents **named** for the property (non-general names) are set to their mean value and the reconstruction
read-out (unchanged) is applied again: the **R^2 drop** says how much of the property these latents carry. The same is
done `N_RANDOM` (10) times with as many **random latents of the same firing frequency** (same tenth of the firing
frequencies), so a drop counts only when it is larger than chance.

| Verdict | When |
|---|---|
| **not in model** | the original read-out is below `R_MIN` (0.1) |
| **removed by centring** | readable in the original activations, not in the centred ones |
| **lost by SAE** | the reconstruction keeps less than half of the centred R^2 |
| **missed by naming** | readable in the reconstruction, but no latent is named for it, or removing the named latents drops R^2 no more than random latents do (95th percentile) or less than `DROP_MIN` |
| **not specific** | removing the named latents drops another property's R^2 relatively more than this one's |
| **named correctly** | removing the named latents drops this property's R^2 clearly more than random latents |
| **not checkable** | no real-data measure |

Each verdict comes with its R^2 drop (named latents removed) next to the drop for random latents.'''

NC_CELL = r'''from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

def readout(X, y):
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 7))).fit(X, y)

@torch.no_grad()
def decode(F):                                    # latent values [N, L] -> the SAE's reconstruction (model units)
    out = []
    for s0 in range(0, len(F), 8192):
        f = torch.as_tensor(F[s0:s0 + 8192], dtype=torch.float32, device=DEV)
        out.append(((f @ W_dec + b_dec) / SCALE).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, W_dec.shape[1]), np.float32)

lab, chk = NC['lab'], NC['chk']
OKT = {s_: {P_: np.isfinite(NC[s_]['props'][P_]) for P_ in NC_PROPS} for s_ in NC}
REC = {s_: decode(NC[s_]['f']) for s_ in NC}
MU_F = lab['f'].mean(0)                           # each latent's mean value (MI-train tokens)
FREQ = (lab['f'] > 0).mean(0)                     # firing frequency -> tenths, for the matched random latents
BIN = np.digitize(FREQ, np.quantile(FREQ, np.linspace(0, 1, 11)[1:-1]))
_props_of = R.groupby('latent').property.agg(lambda v: sorted(set(v)))
NAMED = {P_: sorted(int(j) for j, ps_ in _props_of.items() if P_ in ps_ and len(ps_) < GENERAL_N) for P_ in PROPERTIES}
FITS, BASE_R2 = {}, {}
for P_ in NC_PROPS:
    a_, b_ = OKT['lab'][P_], OKT['chk'][P_]
    ytr, yte = lab['props'][P_][a_], chk['props'][P_][b_]
    BASE_R2[P_] = {}
    for nm_, Xl, Xc in (('original', lab['raw'], chk['raw']), ('centred', lab['cen'], chk['cen']),
                        ('reconstruction', REC['lab'], REC['chk'])):
        if a_.sum() < 50 or b_.sum() < 50:
            BASE_R2[P_][nm_] = np.nan
            continue
        m_ = readout(Xl[a_], ytr)
        BASE_R2[P_][nm_] = float(r2_score(yte, m_.predict(Xc[b_])))
        if nm_ == 'reconstruction':
            FITS[P_] = m_

def r2_after(F, P_):                              # reconstruction read-out of P_ on MI-test after changing latents
    b_ = OKT['chk'][P_]
    return float(r2_score(chk['props'][P_][b_], FITS[P_].predict(decode(F[b_]))))

def removed(S):
    F = chk['f'].copy()
    F[:, S] = MU_F[S]
    return F

_rng_r = np.random.default_rng(SEED + 4)
def matched_random(S):
    # as many other (not named) latents, each from the same firing-frequency tenth; when the named latents are more than
    # half of all latents there are not enough others, and the random set is smaller (see random_set_size)
    taken, out = set(S), []
    for j in S:
        cand = np.setdiff1d(np.flatnonzero(BIN == BIN[j]), list(taken))
        cand = cand if len(cand) else np.setdiff1d(np.arange(L), list(taken))
        if not len(cand):
            break
        k = int(_rng_r.choice(cand))
        taken.add(k); out.append(k)
    return out

nc_rows = []
for P_ in PROPERTIES:
    row = dict(property=P_, verdict='not checkable', r2_drop_named=np.nan, r2_drop_random=np.nan,
               r2_drop_random_p95=np.nan, named_latents=len(NAMED.get(P_, [])), random_set_size=np.nan, r2_original=np.nan,
               r2_centred=np.nan, r2_reconstruction=np.nan, r2_named_removed=np.nan, also_drops='',
               measure='-' if P_ not in NC_PROPS else '{} ({} window)'.format(*NC_PROPS[P_]))
    if P_ in NC_PROPS and P_ in FITS:
        b0 = BASE_R2[P_]
        row.update(r2_original=b0['original'], r2_centred=b0['centred'], r2_reconstruction=b0['reconstruction'])
        S = NAMED[P_]
        rel, worst = np.nan, None
        if S:
            Fn = removed(S)
            after = r2_after(Fn, P_)
            drop = b0['reconstruction'] - after
            sets = [matched_random(S) for _ in range(N_RANDOM)]
            rd = np.array([b0['reconstruction'] - r2_after(removed(z_), P_) for z_ in sets])
            row.update(r2_named_removed=after, r2_drop_named=drop, r2_drop_random=rd.mean(),
                       r2_drop_random_p95=np.percentile(rd, 95), random_set_size=min(len(z_) for z_ in sets))
            rel = drop / max(b0['reconstruction'], 1e-9)
            others = {Q: BASE_R2[Q]['reconstruction'] - r2_after(Fn, Q) for Q in FITS
                      if Q != P_ and BASE_R2[Q]['reconstruction'] >= R_MIN}
            if others:
                worst = max(others, key=lambda Q: others[Q] / BASE_R2[Q]['reconstruction'])
                row['also_drops'] = '{} {:.3f}'.format(worst, others[worst])
        if b0['original'] < R_MIN:
            v = 'not in model'
        elif b0['centred'] < R_MIN:
            v = 'removed by centring'
        elif b0['reconstruction'] < 0.5 * b0['centred']:
            v = 'lost by SAE'
        elif not S or not (row['r2_drop_named'] > max(row['r2_drop_random_p95'], DROP_MIN)):
            v = 'missed by naming'
        elif worst is not None and others[worst] >= DROP_MIN and \
                others[worst] / BASE_R2[worst]['reconstruction'] > rel:
            v = 'not specific'
        else:
            v = 'named correctly'
        row['verdict'] = v
    nc_rows.append(row)
NCHK = pd.DataFrame(nc_rows)
print('naming check on the {} (R^2 on MI-test; drop = R^2 lost when the named / random latents are set to their '
      'mean):'.format(NC_SERIES))
display(NCHK.set_index('property').round(3))

ck_ = NCHK[NCHK.verdict != 'not checkable']
if len(ck_):
    keys = [('r2_original', 'original', '#c9ced6'), ('r2_centred', 'centred', '#9aa5b1'),
            ('r2_reconstruction', 'reconstruction', '#5c6b7a'),
            ('r2_named_removed', 'named latents removed', '#b23b2e')]
    xx = np.arange(len(ck_))
    wd = 0.2
    fig, ax = plt.subplots(figsize=(2.3 * len(ck_) + 2, 4.4), constrained_layout=True)
    for i, (col, lab_, colr) in enumerate(keys):
        v = ck_[col].to_numpy(float)
        ax.bar(xx + (i - 1.5) * wd, np.nan_to_num(v), wd, color=colr, label=lab_)
        for x_, v_ in zip(xx + (i - 1.5) * wd, v):
            if np.isfinite(v_):
                ax.text(x_, max(v_, 0) + 0.01, '{:.2f}'.format(v_), ha='center', va='bottom', fontsize=7)
    ax.set_xticks(xx)
    ax.set_xticklabels(['{}\n{}\nR² drop {} (random {})'.format(
        r_.property, r_.verdict, '-' if not np.isfinite(r_.r2_drop_named) else '{:.2f}'.format(r_.r2_drop_named),
        '-' if not np.isfinite(r_.r2_drop_random) else '{:.2f}'.format(r_.r2_drop_random)) for r_ in ck_.itertuples()],
        fontsize=8)
    ax.set_ylabel('R² on MI-test'); ax.set_ylim(0, 1.08)
    for sp_ in ('top', 'right'):
        ax.spines[sp_].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc='upper left')
    ax.set_title('Naming check: read-out R² of each property and the drop when its named latents are removed',
                 loc='left', fontsize=10)
    NC_FIG = fig
    plt.show()'''

SAVE_MD = r'''## 14. Saved files
| File | Contents |
|---|---|
| `latents_per_property.csv` | section 8: the latents of each property |
| `property_per_latent.csv` | section 10: the name of each latent |
| `probe_responses.csv` | every confirmed response (latent, probe, effect, activity) |
| `probe_tests_full.csv` | every latent x probe x group: effect, d, t, p, q and each condition of the rule (section 7) |
| `peak_only.csv` | latents that respond on their peaks only (a hint, not a name) |
| `spike_level_only.csv` | latents that pass a spike only against the same-energy bump (may be a local level change) |
| `control_check.csv`, `control_summary.csv` | section 5: every probe x measured property; the summary per probe |
| `name_counts.json` | how many latents got which kind of name (compare a placebo run with the real one) |
| `probe_check.csv` | section 6: how close the edited windows stay to the training data |
| `sae_accuracy.csv` | section 2: MSE, variance explained, L0, activated and dead latents on MI-test |
| `real_data_check.csv` | section 9: every named latent x property on real data (rho, q, result) |
| `naming_check.csv` | section 13: read-out R^2 of each property, R^2 drops and the verdict |

A placebo run (`PLACEBO = True`) writes the same files to the `placebo` folder.'''

SAVE = r'''import json
R.to_csv(os.path.join(OUT, 'probe_responses.csv'), index=False)
FULL.to_csv(os.path.join(OUT, 'probe_tests_full.csv'), index=False, float_format='%.5g')
PEAK.to_csv(os.path.join(OUT, 'peak_only.csv'), index=False)
LEVEL_ONLY.to_csv(os.path.join(OUT, 'spike_level_only.csv'), index=False)
CTRL_TAB.to_csv(os.path.join(OUT, 'control_check.csv'), index=False, float_format='%.4g')
CTRL_SUM.to_csv(os.path.join(OUT, 'control_summary.csv'), index=False)
offd.to_csv(os.path.join(OUT, 'probe_check.csv'), index=False)
ACC_TAB.to_csv(os.path.join(OUT, 'sae_accuracy.csv'))
RC.to_csv(os.path.join(OUT, 'real_data_check.csv'), index=False)
NCHK.to_csv(os.path.join(OUT, 'naming_check.csv'), index=False)
with open(os.path.join(OUT, 'name_counts.json'), 'w') as f_:
    json.dump(NAME_COUNTS, f_, indent=1)
print(OUT)
print('\n'.join(sorted(f for f in os.listdir(OUT) if f.endswith('.csv'))))'''


# ======================================================================================================================
# PEMS-SF cells (one sample = one day of occupancy, 0-1, of 963 freeway sensors; T = 144 steps of 10 min; class =
# day of the week). Every edit changes every sensor by the same shape in units of that sensor's own SD; the edited
# day is clipped to the occupancy range seen on MI-train.
# ======================================================================================================================
P_HEADER = r'''# Main signal properties of SAE latents: {title}

**Question:** which SAE latents respond to each main signal property?

**How:** take real PEMS-SF days (occupancy of 963 freeway sensors, 144 steps of 10 minutes), change **one** property
on every sensor, run the edited days through the frozen model, and look at how every SAE latent changes. Each edit is
compared with a **control edit**: a change of the same size that does **not** change that property. A latent belongs
to a property only when it moves clearly more for the real edit than for the control, gets stronger as the edit gets
stronger, and does the same on other days (MI-test).

| Property | What is changed | Compared with (control) |
|---|---|---|
| **Amplitude** | each sensor's daily swing (its deviation from its own daily mean) made larger (x k) | the opposite change of the same size (x (2 - k)) |
| **Frequency** | a fast oscillation (period 1 h) added instead of a slow one (period 6 h) | the other frequency |
| **Phase** | the whole day shifted later (rush hours move); one group of sensors shifted against the rest | the same shift earlier; random sensors from the other groups shifted |
| **Bandwidth** | added noise covering a wide band (periods 36 min - 3 h) instead of a narrow one (around 1 h) | the other bandwidth (same centre, same energy) |
| **Periodicity** | added pulses that repeat every 2 h instead of at random times | the other timing (same pulses, same energy) |
| **Seasonality** | the typical daily pattern (each sensor's average day) made stronger or weaker | a non-typical pattern (the average day moved by 12 h) scaled the same way |
| **Trend** | occupancy rising through the day (a straight line) | falling (the opposite trend) |
| **Sharp transition** | a 10-minute spike, or a sudden step up, at one time | the same change made gradual at the same time: gentle bumps of the same energy and of the same area (a spike must beat both); a slow step of the same height |

**Frequency, period and wavelength are one property.** Period = 1 / frequency, and for a time series the wavelength is
the period counted in time steps (1-hour period = 24 cycles per day = wavelength 6 steps; 6-hour period = 4 cycles per
day = 36 steps). Changing one changes the other two, so they share one set of probes and one row in the results.

**How to read the results:** section 8 lists, for every property, the latents that respond (main result). Section 10
gives each latent its name, section 11 shows them as a table of numbers. Section 9 checks every named latent on real
data and section 13 checks the naming as a whole. "Rises" means the latent fires more when the property is changed as described;
"drops" means it fires less. Responses are tested over all days and inside each day of the week.

**Kaggle inputs** (every file is found anywhere under `/kaggle/input`):
1. {capture}
2. {sae_out}
3. the code dataset with `sae.py`, `sae_props.py`, `sae_scoring.py`, `sae_analysis.py`, `sae_standard.py`, `sae_edits.py`;
4. {run}: **required**, because the model is re-run on the edited days.

**Settings:** GPU T4, Internet off. Runtime: about 15-40 minutes. Outputs: `/kaggle/working/signal_probes/{site}/`.'''

P_BASE_MD = r'''## 3. Real days to edit
The same number of days per day of the week (all of them when there are fewer). MI-train days are used to find the
responses, MI-test days to confirm them. Spikes and steps are placed at a random time `t0` in each day (between about
02:30 and 21:30).'''

P_BASE = r'''rng = np.random.default_rng(SEED)
K, T, C = len(site.class_names), site.T, site.C
FAR_MIN = 24                                      # spike / step: "far from the edit" = at least 4 h away
GROUP_COL, GROUP_IN, GROUP_ALL, GROUP_ACROSS = 'weekday', 'on', 'on every day of the week', 'across weekdays'
GROUPS_WORD = 'days of the week'
SAMPLE = 'day'                                    # one sample = one day
HOURS = np.arange(T) / 6.0                        # time of day in hours (10-min steps)

def pick(split_code, n_per):
    out = []
    for k in range(K):
        cand = np.flatnonzero((site.mi_split == split_code) & (site.y_true == k))
        out.append(np.sort(rng.choice(cand, min(n_per, len(cand)), replace=False)))
    return np.concatenate(out)

BASE = {'find': pick(0, N_PER_CLASS), 'confirm': pick(1, N_CHECK_PER_CLASS)}
# GTN step tower (causal: a token sees only earlier steps): t0 leaves at least FAR_MIN + 4 steps after the edit
T0_HI = T - FAR_MIN - 4 if site.use_past else T - 15
T0 = {s: rng.integers(15, T0_HI, len(v)) for s, v in BASE.items()}
lab_x = site.x_raw[site.mi_split == 0]
SD = lab_x.reshape(-1, C).std(0).astype(np.float64)        # each sensor's occupancy SD (MI-train)
SD = np.maximum(SD, np.percentile(SD, 5))                    # nearly flat sensors still get a small edit
LO, HI = float(lab_x.min()), float(lab_x.max())              # edited days are clipped to this occupancy range
for s, v in BASE.items():
    print('{:<8} {} days | per day of the week {}'.format(
        s, len(v), dict(zip(site.class_names, np.bincount(site.y_true[v], minlength=K)))))
print('{} sensors x {} steps of 10 min | occupancy range {:.3f}-{:.3f}'.format(C, T, LO, HI))'''

P_PROBES_MD = r'''## 4. The probes
Every probe changes every sensor by the same shape, in units of that sensor's own SD (so the network's mean
occupancy changes too), at 3 strengths. The edited day is clipped to the occupancy range seen on MI-train, and every
control is scaled to change each sensor as much as the edit did (after clipping). The plot shows every probe on one
example day at its strongest strength, as the mean occupancy of the edited sensors: the original (grey), the edit
(blue) and its control (orange, dashed). Spikes and steps change a short stretch (the shaded band is where the response
is measured); the other probes change the whole day. The strengths were chosen with the control check of section 5 on
the real days.'''

P_PROBES = r'''REF = lab_x.mean(0).astype(np.float64)                     # [T, C] each sensor's average day (MI-train)
# control pattern of the seasonality probe: the average day moved by 12 h, made orthogonal (per sensor) to the real
# average day and rescaled to the same size, so it shares nothing with the typical daily pattern
_rc = REF - REF.mean(0, keepdims=True)
_oc = np.roll(_rc, T // 2, axis=0)
_oc = _oc - (_oc * _rc).sum(0) / np.maximum((_rc ** 2).sum(0), 1e-12) * _rc
REF_OFF = _oc * np.sqrt((_rc ** 2).sum(0) / np.maximum((_oc ** 2).sum(0), 1e-12))
CLUSTERS = sp.pems_clusters(lab_x, settings.n_pems_clusters, settings.seed)   # sensor groups with similar days
BIG = int(np.bincount(CLUSTERS).argmax())
IN_BIG = CLUSTERS == BIG
print('sensor groups: {} sensors each | the group-phase probe shifts group {}'.format(np.bincount(CLUSTERS).tolist(), BIG))

def tt():
    return np.arange(T)[None, :]

def add_all(x, d):                                         # d [n, T] in SD units: every sensor gets d x its own SD
    x += d[:, :, None] * SD[None, None, :]

def rms_rows(d, target):                                   # every row of d [n, T] scaled to RMS = target
    return d * (target / np.maximum(np.sqrt((d ** 2).mean(1, keepdims=True)), 1e-12))

# ---- edits (frequencies in cycles per day: 24 = period 1 h, 4 = period 6 h) ----------------------------------------
def add_osc(x, cpd, amp, r):                               # an oscillation (random phase per day) on every sensor
    ph = r.uniform(0, 2 * np.pi, len(x))[:, None]
    add_all(x, amp * np.sqrt(2) * np.sin(2 * np.pi * cpd * tt() / T + ph))

def band_noise(n, lo, hi, r):                              # random noise with power only in lo-hi cycles per day
    f = np.arange(T // 2 + 1)
    X = (r.standard_normal((n, len(f))) + 1j * r.standard_normal((n, len(f)))) * ((f >= lo) & (f <= hi))
    return np.fft.irfft(X, n=T, axis=1)

def add_band(x, lo, hi, amp, r):
    add_all(x, rms_rows(band_noise(len(x), lo, hi, r), amp))

PERIOD = 12                                                # 2 h between pulses

def pulses(times, width=0.8):                              # short pulses at the given times, mean removed
    out = np.zeros((len(times), T))
    for i, ts in enumerate(times):
        for c in ts:
            out[i] += np.exp(-0.5 * ((np.arange(T) - c) / width) ** 2)
    return out - out.mean(1, keepdims=True)

def regular_times(n, r):
    return [np.arange(s, T, PERIOD) for s in r.uniform(1, PERIOD + 1, n)]

def irregular_times(n, r):                                 # the same number of pulses at random times
    return [np.sort(r.uniform(1, T - 1, len(np.arange(s, T, PERIOD)))) for s in r.uniform(1, PERIOD + 1, n)]

def add_pulses(x, times, amp):
    add_all(x, rms_rows(pulses(times), amp))

def impulse(t0):                                           # a 10-min spike at t0
    out = np.zeros((len(t0), T))
    for i, c in enumerate(t0):
        out[i, c - 1:c + 2] = (0.3, 1.0, 0.3)
    return out

def bump(t0, sigma):                                       # a smooth bump centred at t0
    return np.exp(-0.5 * ((tt() - t0[:, None]) / sigma) ** 2)

def smooth_step(t0, width=0.7):                            # a step up at t0 (width 0.7: sudden; 2: about 1.5 h)
    return 1 / (1 + np.exp(-(tt() - t0[:, None]) / width))

def ramp():                                                # a straight line from -0.5 to +0.5 over the day
    return tt() / (T - 1) - 0.5

def scale_swing(x, k):                                     # each sensor's deviation from its own daily mean x k
    mu = x.mean(1, keepdims=True)
    x[:] = mu + k * (x - mu)

def reflect(src):                                          # time indices reflected at the edges (no wrap-around jump)
    src = np.where(src < 0, -src, src)
    return np.where(src > T - 1, 2 * (T - 1) - src, src)

def shift_day(x, lag, sensors=None):                       # the day played lag steps later (lag < 0: earlier)
    src = reflect(np.arange(T) - int(lag))
    if sensors is None:
        x[:] = x[:, src]
    else:
        x[:, :, sensors] = x[:, src][:, :, sensors]

def shift_random_sensors(x, lag, r):                       # as many sensors as the big group, from the other groups
    out = np.flatnonzero(~IN_BIG)
    for i in range(len(x)):
        m = np.zeros(C, bool)
        m[r.choice(out, min(int(IN_BIG.sum()), len(out)), replace=False)] = True
        shift_day(x[i:i + 1], lag, m)

def scale_seasonal(x, k, ref=None):
    # the part of each sensor's day that follows its average day x k (the rest of the day is kept)
    ref = REF if ref is None else ref
    rr = ref - ref.mean(0, keepdims=True)                                       # [T, C]
    y = x - x.mean(1, keepdims=True)
    a = (y * rr[None]).sum(1, keepdims=True) / np.maximum((rr ** 2).sum(0), 1e-12)[None, None, :]
    x += (k - 1) * a * rr[None]

# ---- the probes -------------------------------------------------------------------------------------------------
# property: the row of the results; when: completes "the latent rises / drops when ..."; edit / control: fn(x, s, t0, r)
# changes x in place; control None = the edit's change with random timing; local: spike / step at t0;
# per: the control is scaled to the edit's change per 'sensor' and day, or per 'day' (all sensors together).
PROBES = [
    # amplitude: a contrast of two changes of the same size, larger (x k) vs smaller (x (2 - k)) daily swing
    dict(name='amplitude', property='Amplitude', strengths=(1.05, 1.15, 1.25), unit='x daily swing (control: x 2-k)',
         when='the daily swing is larger (x k rather than x (2 - k))', target='amplitude',
         edit=lambda x, s, t0, r: scale_swing(x, s), control=lambda x, s, t0, r: scale_swing(x, 2 - s), match=False),
    dict(name='frequency_high', property='Frequency', strengths=(0.05, 0.08, 0.12), unit='x SD',
         when='an added oscillation is fast (period 1 h) rather than slow (6 h)', target='spectral_centroid',
         edit=lambda x, s, t0, r: add_osc(x, 24, s, r), control=lambda x, s, t0, r: add_osc(x, 4, s, r)),
    dict(name='phase_later', property='Phase', strengths=(1, 3, 6), unit='steps of 10 min', target='phase_shift',
         when='the whole day is shifted later rather than earlier (rush hours later)',
         edit=lambda x, s, t0, r: shift_day(x, s), control=lambda x, s, t0, r: shift_day(x, -s)),
    dict(name='phase_group_later', property='Phase', strengths=(1, 3, 6), unit='steps of 10 min', target='phase_shift',
         when='one group of sensors runs later than the rest of the network',
         edit=lambda x, s, t0, r: shift_day(x, s, IN_BIG),
         control=lambda x, s, t0, r: shift_random_sensors(x, s, r), per='day'),
    dict(name='bandwidth_wide', property='Bandwidth', strengths=(0.15, 0.3, 0.42), unit='x SD', target='spectral_entropy',
         when='added noise covers a wide band (periods 36 min - 3 h) rather than a narrow one (around 1 h)',
         edit=lambda x, s, t0, r: add_band(x, 8, 40, s, r), control=lambda x, s, t0, r: add_band(x, 23, 25, s, r)),
    dict(name='periodic', property='Periodicity', strengths=(0.08, 0.087, 0.092), unit='x SD', target='periodicity',
         when='added pulses repeat regularly (every 2 h) rather than at random times',
         edit=lambda x, s, t0, r: add_pulses(x, regular_times(len(x), r), s),
         control=lambda x, s, t0, r: add_pulses(x, irregular_times(len(x), r), s)),
    dict(name='seasonality_up', property='Seasonality', strengths=(1.25, 1.5, 2.0), unit='x typical pattern',
         when='the typical daily pattern gets stronger', target='seasonal_amplitude',
         edit=lambda x, s, t0, r: scale_seasonal(x, s), control=lambda x, s, t0, r: scale_seasonal(x, s, REF_OFF)),
    dict(name='seasonality_down', property='Seasonality', strengths=(0.75, 0.5, 0.25), unit='x typical pattern',
         when='the typical daily pattern gets weaker', target='seasonal_amplitude',
         edit=lambda x, s, t0, r: scale_seasonal(x, s), control=lambda x, s, t0, r: scale_seasonal(x, s, REF_OFF)),
    dict(name='trend_up', property='Trend', strengths=(0.05, 0.1, 0.2), unit='x SD (total rise)', target='trend_slope',
         when='occupancy rises rather than falls through the day', edit=lambda x, s, t0, r: add_all(x, s * ramp()),
         control=lambda x, s, t0, r: add_all(x, -s * ramp())),
    # sharp transitions: the control is the SAME change made gradual at the same time (spike: a wide bump of the same
    # energy, and control2 a wide bump of the same area; step: a slow step of the same height), so only the sharpness
    # differs. A spike counts only when it passes against both bumps.
    dict(name='spike', property='Sharp transition', strengths=(0.5, 1, 1.65), unit='x SD', local=True, target='spike',
         when='occupancy has a sharp 10-min spike (rather than a gentle bump)',
         edit=lambda x, s, t0, r: add_all(x, s * impulse(t0)), control=lambda x, s, t0, r: add_all(x, s * bump(t0, 3.0)),
         control2=lambda x, s, t0, r: add_all(x, s * IMPULSE_AREA / BUMP_AREA * bump(t0, 3.0))),
    dict(name='step_up', property='Sharp transition', strengths=(0.25, 0.5, 1), unit='x SD', local=True,
         target='max_abs_slope', when='occupancy steps up suddenly (rather than slowly)',
         edit=lambda x, s, t0, r: add_all(x, s * smooth_step(t0)),
         control=lambda x, s, t0, r: add_all(x, s * smooth_step(t0, 2.0)), match=False),
]
IMPULSE_AREA, BUMP_AREA = 0.3 + 1.0 + 0.3, 3.0 * np.sqrt(2 * np.pi)       # area of the spike and of a unit bump (sigma 3)
# contrasts: the control is the OTHER value of the same property (larger vs smaller, fast vs slow, later vs earlier, ...)
CONTRASTS = {'amplitude', 'frequency_high', 'phase_later', 'bandwidth_wide', 'periodic', 'trend_up'}
# plain names (plots and tables) and the sensors each probe changes; the saved files keep the short probe ids
PLAIN = {'amplitude': ('Larger daily swing', 'every sensor'), 'frequency_high': ('Faster oscillation', 'every sensor'),
         'phase_later': ('Day shifted later', 'every sensor'),
         'phase_group_later': ('One sensor group later', 'one group of sensors'),
         'bandwidth_wide': ('Wider-band noise', 'every sensor'), 'periodic': ('Regular pulses', 'every sensor'),
         'seasonality_up': ('Stronger daily pattern', 'every sensor'),
         'seasonality_down': ('Weaker daily pattern', 'every sensor'), 'trend_up': ('Rising trend', 'every sensor'),
         'spike': ('Spike', 'every sensor'), 'step_up': ('Sudden step', 'every sensor')}
for p in PROBES:
    p.setdefault('local', False)
    p.setdefault('match', True)
    p.setdefault('per', 'sensor')
    p['contrast'] = p['name'] in CONTRASTS
    p['label'], p['applied'] = PLAIN[p['name']]
PROBE = {p['name']: p for p in PROBES}
LBL = {p['name']: p['label'] for p in PROBES}
PROPERTIES = list(dict.fromkeys(p['property'] for p in PROBES))

def make_edit(x, p, s, t0, seed):
    y = x.astype(np.float64)                                # a copy
    p['edit'](y, s, t0, np.random.default_rng(seed))
    return np.clip(y, LO, HI).astype(np.float32)

def fit_energy(x, d, s, per='sensor'):
    # x [n, T, C], d [n, C, T] the edit's (clipped) change, s [n, C, T] the control's change pattern. Returns the clipped
    # control day whose change has the energy of the edit's, per sensor and day ('sensor') or per day ('day'), measured
    # AFTER clipping (occupancy is near 0 at night, so clipping can remove part of a change).
    ax = (2,) if per == 'sensor' else (1, 2)
    xt = x.transpose(0, 2, 1).astype(np.float64)
    e_d = (d ** 2).sum(ax, keepdims=True)
    g = np.sqrt(e_d / np.maximum((s ** 2).sum(ax, keepdims=True), 1e-30))
    g0 = g.copy()
    for _ in range(4):
        e_s = ((np.clip(xt + g * s, LO, HI) - xt) ** 2).sum(ax, keepdims=True)
        g = np.minimum(g * np.sqrt(e_d / np.maximum(e_s, 1e-30)), 4 * g0)
    return np.clip(xt + g * s, LO, HI).transpose(0, 2, 1).astype(np.float32)

def near(m, half=3):                                       # m [..., T] bool -> True within `half` steps of a True
    pad = [(0, 0)] * (m.ndim - 1) + [(half + 1, half)]
    c = np.cumsum(np.pad(m.astype(np.int32), pad), axis=-1)
    return (c[..., 2 * half + 1:] - c[..., :-(2 * half + 1)]) > 0

def random_timing(d, r):
    # d [n, C, T] the edit's change -> a change with the same size, time steps and frequencies but random phases
    # (one set of phases per day, shared by all sensors) and no mean shift: random timing, no consistent shape
    m = np.abs(d) > np.maximum(1e-6, 1e-3 * np.abs(d).max(2, keepdims=True))
    X = np.fft.rfft(d, axis=2)
    X[..., 0] = 0
    s = np.fft.irfft(np.abs(X) * np.exp(2j * np.pi * r.random((len(d), 1, X.shape[2]))), n=T, axis=2)
    local = m.mean(2) < 0.8
    s = np.where(local[..., None], s * near(m), s)
    return np.where(m.any(2, keepdims=True), s, 0.0)

def make_control(x, y, p, s, t0, seed):
    r = np.random.default_rng(seed + 7919)
    d = (y.astype(np.float64) - x).transpose(0, 2, 1)                        # [n, C, T]
    if p['control'] is None:
        return fit_energy(x, d, random_timing(d, r), 'sensor')
    z = x.astype(np.float64)
    p['control'](z, s, t0, r)
    if not p['match']:
        return np.clip(z, LO, HI).astype(np.float32)
    return fit_energy(x, d, (z - x).transpose(0, 2, 1), p['per'])

def make_control2(x, p, s, t0, seed):
    # spike: the second control, a gentle bump of the same AREA as the spike (not scaled to the edit's energy)
    z = x.astype(np.float64)
    p['control2'](z, s, t0, np.random.default_rng(seed + 15485863))
    return np.clip(z, LO, HI).astype(np.float32)

# picture: every probe on one example day at its strongest strength (mean occupancy of the edited sensors), 4 per row
i0 = int(np.flatnonzero(site.y_true[BASE['find']] == 0)[0])
x1, t01 = site.x_raw[BASE['find'][[i0]]], T0['find'][[i0]]
cols = 4
n_rows = int(math.ceil((len(PROBES) + 1) / cols))           # + 1 panel for the legend
fig, axes = plt.subplots(n_rows, cols, figsize=(16, 3.1 * n_rows), constrained_layout=True, squeeze=False)
for axp, p in zip(axes.flat, PROBES):
    s = p['strengths'][-1]
    y1 = make_edit(x1, p, s, t01, 0)
    z1 = make_control(x1, y1, p, s, t01, 0)
    ed = np.abs(y1 - x1)[0].max(0) > 0
    ed = ed if ed.any() else np.ones(C, bool)
    if p['local']:
        axp.axvspan(HOURS[max(t01[0] - LOCAL_HALF, 0)], HOURS[min(t01[0] + LOCAL_HALF, T - 1)], color='#f1e4c8', lw=0,
                    label='where the response is measured')
    axp.plot(HOURS, x1[0][:, ed].mean(1), color='#9aa5b1', lw=1.1, label='original')
    axp.plot(HOURS, y1[0][:, ed].mean(1), color='#1f5fa8', lw=1.1, label='edit')
    axp.plot(HOURS, z1[0][:, ed].mean(1), color='#e08a2e', lw=0.9, ls='--', label='control')
    axp.set_title('{}\nmean of {} sensors\nstrength {} {}'.format(p['label'], int(ed.sum()), s, p['unit']), fontsize=9,
                  loc='left')
    axp.tick_params(labelsize=7)
    for sp_ in ('top', 'right'):
        axp.spines[sp_].set_visible(False)
for axp in axes[-1]:
    axp.set_xlabel('hour of the day', fontsize=8)
for axp in axes[:, 0]:
    axp.set_ylabel('occupancy', fontsize=8)
for axp in axes.flat[len(PROBES):]:
    axp.axis('off')
_loc = next((a for a, p in zip(axes.flat, PROBES) if p['local']), axes.flat[0])
axes.flat[len(PROBES)].legend(*_loc.get_legend_handles_labels(), loc='center', frameon=False, fontsize=9)
fig.suptitle('Every probe on one example day ({}), strongest strength'.format(site.class_names[0]), x=0.01, ha='left',
             fontsize=11)
PIC_FIG = fig
plt.show()
display(pd.DataFrame([dict(probe=p['label'], property=p['property'], applied_to=p['applied'],
                           latent_rises_when=p['when'], strengths=', '.join(map(str, p['strengths'])) + ' ' + p['unit'])
                      for p in PROBES]).set_index('probe'))'''

P_EX_MD = r'''## 12. Strongest example of each property
For each property, its strongest latent on one MI-test day (a day not used to find the response): the day where it
moves most. Top: the mean occupancy of the edited sensors, original vs edited. Bottom: the latent over the day,
original vs edited (spike / step: the edit time dashed). This is one example; the names come from averages over many
days (section 7), and a latent that rises in one part of a day and drops in another can average out there.'''

P_EX = r'''for prop in PROPERTIES:
    g = R[(R.property == prop)]
    if not len(g):
        print('{}: no latent responds'.format(prop))
        continue
    r = g.loc[g.effect.abs().idxmax()]
    p, j = PROBE[r.probe], int(r.latent)
    cand = np.flatnonzero(GM['confirm'][GROUPS.index(r[GROUP_COL])])
    key = 'near' if p['local'] else 'whole'
    i = int(cand[int(np.argmax(np.sign(r.effect) * arr('confirm', r.probe, 2, 'edit', key)[cand, j]))])
    x0, t0 = site.x_raw[BASE['confirm'][[i]]], T0['confirm'][[i]]
    y1 = make_edit(x0, p, p['strengths'][-1], t0, 1)
    a0 = runner.acts(x0)                          # spike / step: centred with the unedited sample's mean (section 6)
    f0, _ = encode(a0); f1, _ = encode(runner.acts(y1), a0.mean(1) if p['local'] else None)
    ed = np.abs(y1 - x0)[0].max(0) > 0
    ed = ed if ed.any() else np.ones(C, bool)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True, constrained_layout=True)
    a1.plot(HOURS, x0[0][:, ed].mean(1), color='#9aa5b1', label='original')
    a1.plot(HOURS, y1[0][:, ed].mean(1), color='#1f5fa8', label='edited ({})'.format(p['label'].lower()))
    a1.set_ylabel('occupancy\n(mean of {} sensors)'.format(int(ed.sum()))); a1.legend(frameon=False, fontsize=8)
    a2.plot(HOURS, f0[0, :, j].cpu().numpy(), color='#9aa5b1', label='latent, original')
    a2.plot(HOURS, f1[0, :, j].cpu().numpy(), color='#b23b2e', label='latent, edited')
    a2.set_ylabel('latent {} value'.format(j)); a2.set_xlabel('hour of the day'); a2.legend(frameon=False, fontsize=8)
    for a in (a1, a2):
        for sp_ in ('top', 'right'):
            a.spines[sp_].set_visible(False)
        if p['local']:
            a.axvline(HOURS[t0[0]], color='#444', ls='--', lw=0.8)
    a1.set_title('Strongest example, {}: latent {} {} when {}\n(one MI-test day: sample {})'.format(
        prop, j, 'rises' if r.effect > 0 else 'drops', p['when'], BASE['confirm'][i]), loc='left', fontsize=9)
    plt.show()'''


# dataset words of the shared text written with {sample}, {samples}, {group}, ... fields (sections 4, 5, 7)
WORDS = {'UCIHAR': dict(sample='window', samples='windows', group='activity', groups='activities',
                        other='other subjects', group_col='activity'),
         'PEMS-SF': dict(sample='day', samples='days', group='day of the week', groups='days of the week',
                         other='other days', group_col='weekday')}
FORMATTED_MD = ('ACC', 'CTRL', 'RUNALL', 'RESP', 'RDC', 'LAT', 'HEAT')

PEMS_WORDS = [
            ('(latent, probe, effect, activity)', '(latent, probe, effect, day of the week)'),
            ('(the window\'s average: whole-window changes such as a\nlarger amplitude in a still activity can be '
             'partly invisible to the SAE)',
             '(each day\'s average: whole-day changes such as a higher\nlevel all day are largely invisible to the SAE)'),
            ('how close the edited windows stay to the training data', 'how close the edited days stay to the training '
             'data')]


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.splitlines(keepends=True)}


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': s.splitlines(keepends=True)}


def build(dataset, model, layer, tower):
    site = site_name(dataset, model, layer, tower)
    title, capture, sae_out, run = analysis_inputs(dataset, model, layer, tower)
    uci = dataset == 'UCIHAR'
    pad = lambda v, w: ' ' * max(1, w - len(repr(v)))
    run_cell = RUN.format(model=model, layer=layer, tower=tower, dataset=dataset, pad1=pad(model, 16),
                          pad2=pad(tower, 16), pad3=pad(dataset, 14), local_half=8 if uci else 3,
                          pad4=' ' * (11 - len(str(8 if uci else 3))),
                          samples='windows' if uci else 'days', group='activity' if uci else 'day of the week',
                          other='other subjects' if uci else 'other days')
    head = (HEADER if uci else P_HEADER).format(title=title, capture=capture, sae_out=sae_out, run=run, site=site)
    shared_md = dict(ACC=ACC_MD, RDC=RDC_MD, NC=NC_MD, CTRL=CTRL_MD, RUNALL=RUNALL_MD, RESP=RESP_MD, PROP=PROP_MD, LAT=LAT_MD, HEAT=HEAT_MD, SAVE=SAVE_MD)
    for k in FORMATTED_MD:
        shared_md[k] = shared_md[k].format(**WORDS[dataset])
    if not uci:                                            # UCI HAR wording -> PEMS-SF wording in the shared text
        for old, new in PEMS_WORDS:
            hits = [k for k, v in shared_md.items() if old in v]
            assert len(hits) == 1, ('PEMS-SF wording', old[:60], hits)
            shared_md[hits[0]] = shared_md[hits[0]].replace(old, new)
        assert not any(w in v for v in shared_md.values() for w in ('window', 'activit', 'subject')), shared_md
    cells = [md(head), md('## Settings'), code(run_cell), code(IMPORTS), md(LOAD_MD), code(LOAD),
             md(shared_md['ACC']), code(ACC),
             md(BASE_MD if uci else P_BASE_MD), code(BASE if uci else P_BASE),
             md(PROBES_MD if uci else P_PROBES_MD), code(PROBES if uci else P_PROBES),
             md(shared_md['CTRL']), code(CTRL),
             md(shared_md['RUNALL']), code(RUNALL), md(shared_md['RESP']), code(RESP), md(shared_md['PROP']), code(PROP),
             md(shared_md['RDC']), code(NC_DATA), code(RDC),
             md(shared_md['LAT']), code(LAT), md(shared_md['HEAT']), code(HEAT),
             md(EX_MD if uci else P_EX_MD), code(EX if uci else P_EX), md(shared_md['NC']), code(NC_CELL),
             md(shared_md['SAVE']), code(SAVE)]
    return {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python',
                                                        'name': 'python3'},
                                         'language_info': {'name': 'python'}},
            'nbformat': 4, 'nbformat_minor': 4}


def main():
    os.makedirs(OUT, exist_ok=True)
    for dataset, model, layer, tower in SITES:
        nb = build(dataset, model, layer, tower)
        path = os.path.join(OUT, file_name(dataset, model, layer, tower))
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
            f.write('\n')
        print('wrote', os.path.relpath(path, HERE))


if __name__ == '__main__':
    main()
