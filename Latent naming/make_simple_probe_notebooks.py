"""Build the SIMPLE signal-property probe notebook for every UCI HAR and PEMS-SF time-token site.

The simple notebook answers one question: which SAE latents respond to each of ten main signal properties
(amplitude, frequency, period, wavelength, phase, bandwidth, periodic / aperiodic, trend, seasonality, sharp
transitions)? It edits real windows so that ONE property changes, compares each edit with a control edit of the same
size that does not change that property, and lists the latents that respond.

It is a smaller version of the synthetic-probe notebooks (make_probe_notebooks.py): the same SAE loading, model re-run
and response rule, but only the main properties, no sample-level dictionary, no "where does the information live"
section and no comparison with the analysis notebook.

UCI HAR edits the 9 inertial channels (mostly body_acc_x, keeping total_acc = body_acc + gravity); PEMS-SF edits every
sensor of a day by the same shape in units of its own SD and clips to the occupancy range. The model run, the
response rule and the result tables are shared.

Not covered: GTN channel towers (tokens are channels: no time steps to edit), the TST PEMS-SF layer-0 site (input
embedding, not a block output) and FordA (no capture file).

    python make_simple_probe_notebooks.py          # writes simple_probe_notebooks/*.ipynb
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(HERE, '..', 'signal_analysis', 'notebooks_centred')
OUT = os.path.join(HERE, 'simple_probe_notebooks')

# time-token sites with a centred SAE (the same sites as the synthetic-probe notebooks; GTN: step tower only)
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
    return 'simple-signal-probes-{}-{}-l{}{}.ipynb'.format(model, SLUG[dataset], layer, '-' + tower if tower else '')


def analysis_inputs(site):
    """(display name, capture input, SAE input, model-run input) from the site's centred analysis notebook."""
    nb = json.load(open(os.path.join(ANALYSIS, 'analyze_{}_centred.ipynb'.format(site)), encoding='utf-8'))
    head = ''.join(nb['cells'][0]['source'])
    title = head.splitlines()[0].split(': ', 1)[1]
    item = {k: re.search(r'^{}\. (.*)$'.format(k), head, re.M).group(1) for k in (1, 2, 5)}
    sae_out = item[2].replace('the output of the centred SAE training notebook', 'the SAE training output', 1)
    run = item[5].replace('for Step 12 and the ablation only: ', '', 1).rstrip('.;')
    for code in ('tst-custom-code', 'gtn-custom'):
        run = run.replace('and `{}`'.format(code), '**and** the model code `{}` (a separate dataset, the one the '
                          'capture notebook used)'.format(code))
    return title, item[1], sae_out, run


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
| **Amplitude** | the motion made larger or smaller (body_acc and gyro x k) | a change of the same size with random timing |
| **Frequency / period / wavelength** | a fast oscillation (6 Hz) added instead of a slow one (1.5 Hz); the motion slowed down | the other frequency; the motion shifted in time (same speed) |
| **Phase** | the rotation (gyro) shifted in time against the acceleration | every channel shifted by the same amount |
| **Bandwidth** | added noise covering a wide band (2-10 Hz) instead of a narrow one (5.5-6.5 Hz) | the other bandwidth (same centre, same energy) |
| **Periodic / aperiodic** | added pulses that repeat every 0.5 s instead of at random times | the other timing (same pulses, same energy) |
| **Seasonality** | the signal's own repeating cycle (walking: the step cycle) made stronger or weaker | the same energy moved into / out of random frequencies |
| **Trend** | a rising or falling straight line added | the opposite trend |
| **Sharp transition** | a sharp spike, or a sudden step, at one time step | the same change made gradual at the same place (a gentle bump of the same energy; a slow step of the same height) |

**Frequency, period and wavelength are one property.** Period = 1 / frequency, and for a time series the wavelength is
the period counted in time steps (at 50 Hz: 6 Hz = period 0.17 s = wavelength 8 steps; 1.5 Hz = 0.67 s = 33 steps).
Changing one changes the other two, so they share one set of probes and one row in the results.

**How to read the results:** section 6 lists, for every property, the latents that respond (main result). Section 7
gives each latent its main property. "Rises" means the latent fires more when the property is changed as described;
"drops" means it fires less.

**Kaggle inputs** (every file is found anywhere under `/kaggle/input`):
1. {capture}
2. {sae_out}
3. the code dataset with `sae.py`, `sae_props.py`, `sae_scoring.py`, `sae_analysis.py`, `sae_standard.py`, `sae_edits.py`;
4. {run}: **required**, because the model is re-run on the edited windows.

**Settings:** GPU T4, Internet off. Runtime: about 10-20 minutes. Outputs: `/kaggle/working/simple_probes/{site}/`.'''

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
Z_MIN = 6.0             # ... clearly larger than the control's change (z over {samples})
Z_CHECK = 3.0           # ... and seen again on the MI-test {samples} (same direction, z at least this)
LOCAL_HALF = {local_half}{pad4}# spike / step: the response is measured within LOCAL_HALF steps of the edit
TOP_N = 5               # latents listed per property in the summary
SEED = 0

MODEL_CODE_DIR = None   # folder with the model code; None = search INPUT_ROOT (also inside .zip files)
INPUT_ROOT = os.environ.get('SAE_INPUT_ROOT', '/kaggle/input')
OUTPUT_DIR = os.environ.get('SAE_OUTPUT_DIR', '/kaggle/working/simple_probes')'''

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

BASE_MD = r'''## 2. Real windows to edit
The same number of windows per activity. MI-train windows are used to find the responses, MI-test windows (other
subjects) to confirm them. Spikes and steps are placed at a random time step `t0` in each window.'''

BASE = r'''rng = np.random.default_rng(SEED)
K, T = len(site.class_names), site.T
FS = settings.fs['UCIHAR']                        # 50 samples per second
FAR_MIN = 32                                      # spike / step: "far from the edit" = at least this many steps away
GROUP_COL, GROUP_IN, GROUP_ALL, GROUP_ACROSS = 'activity', 'in', 'in every activity', 'across activities'
SAMPLE = 'window'                                 # one sample = one window of 2.56 s
CH = list(site.channel_names)
assert CH[:9] == ['body_acc_x', 'body_acc_y', 'body_acc_z', 'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
                  'total_acc_x', 'total_acc_y', 'total_acc_z'], CH

def pick(split_code, n_per):
    out = []
    for k in range(K):
        cand = np.flatnonzero((site.mi_split == split_code) & (site.y_true == k))
        out.append(np.sort(rng.choice(cand, min(n_per, len(cand)), replace=False)))
    return np.concatenate(out)

BASE = {'find': pick(0, N_PER_CLASS), 'confirm': pick(1, N_CHECK_PER_CLASS)}
T0 = {s: rng.integers(24, T - 24, len(v)) for s, v in BASE.items()}
SD = site.x_raw[site.mi_split == 0].reshape(-1, site.C).std(0)       # channel standard deviations (MI-train)
for s, v in BASE.items():
    print('{:<8} {} windows | per activity {} | {} subjects'.format(
        s, len(v), dict(zip(site.class_names, np.bincount(site.y_true[v], minlength=K))),
        len(np.unique(site.subject_id[v]))))'''

PROBES_MD = r'''## 3. The probes
Every probe changes one property and keeps the channels physically consistent (`total_acc = body_acc + gravity`, so a
change of `body_acc` is also added to `total_acc`). Each probe has 3 strengths. The plot shows every probe on one
walking window: the original (grey), the edit (blue) and its control (orange).'''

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

def smooth_step(t0, width=1.5):                            # a step up at t0 (width 1.5: sudden; 10: slow)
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

def cycle_bins(x):
    # the frequency bins of each window's own repeating cycle: the strongest body_acc frequency in 0.6-3 Hz (the step
    # rate when walking) and its 2nd and 3rd harmonics, +-1 bin each
    xa = x[:, :, B0:B0 + 3]
    P = (np.abs(np.fft.rfft(xa - xa.mean(1, keepdims=True), axis=1)) ** 2).sum(2)
    f = np.fft.rfftfreq(T, 1 / FS)
    band = np.flatnonzero((f >= 0.6) & (f <= 3.0))
    b0 = band[np.argmax(P[:, band], 1)]
    m = np.zeros(P.shape, bool)
    for i, b in enumerate(b0):
        for h in (1, 2, 3):
            m[i, max(1, h * b - 1):h * b + 2] = True
    return m

def random_bins(x, r):                                     # as many bins as cycle_bins, at random other frequencies
    g = cycle_bins(x)
    out = np.zeros_like(g)
    for i in range(len(g)):
        cand = np.flatnonzero(~g[i])
        cand = cand[cand > 0]
        out[i, r.choice(cand, min(int(g[i].sum()), len(cand)), replace=False)] = True
    return out

def move_energy(x, s, into, r, m=None):
    # move a share s of the motion's energy into (into=True) or out of (into=False) the bins m (default: the window's
    # own cycle). The total energy stays about the same: the cycle gets stronger or weaker, not the motion.
    m = cycle_bins(x) if m is None else m
    rest = ~m
    rest[:, 0] = False                                     # the mean is never changed
    for ch in MOTION:
        X = np.fft.rfft(x[:, :, ch], axis=1)
        P = np.abs(X) ** 2
        Pm, Pr = (P * m).sum(1, keepdims=True), (P * rest).sum(1, keepdims=True)
        if into:
            km = np.sqrt((Pm + s * Pr) / np.maximum(Pm, 1e-30))
            Xn = np.where(m, X * km, np.where(rest, X * np.sqrt(1 - s), X))
        else:
            N = np.abs(X) * np.exp(2j * np.pi * r.random(X.shape)) * rest
            N = N * np.sqrt(s * Pm / np.maximum((np.abs(N) ** 2).sum(1, keepdims=True), 1e-30))
            Xn = np.where(m, X * np.sqrt(1 - s), X + N)
        add_channel(x, ch, np.fft.irfft(Xn, n=T, axis=1) - x[:, :, ch])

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
    dict(name='amplitude_up', property='Amplitude', strengths=(1.25, 1.5, 2.0), unit='x motion',
         when='the motion gets larger', edit=lambda x, s, t0, r: scale_motion(x, s), control=None),
    dict(name='amplitude_down', property='Amplitude', strengths=(0.8, 0.6, 0.4), unit='x motion',
         when='the motion gets smaller', edit=lambda x, s, t0, r: scale_motion(x, s), control=None),
    dict(name='frequency_high', property='Frequency / period / wavelength', strengths=(0.5, 1, 2), unit='x SD',
         when='an added oscillation is fast (6 Hz) rather than slow (1.5 Hz)',
         edit=lambda x, s, t0, r: add_sine(x, 6.0, s * sd0, r), control=lambda x, s, t0, r: add_sine(x, 1.5, s * sd0, r)),
    dict(name='frequency_low', property='Frequency / period / wavelength', strengths=(0.5, 1, 2), unit='x SD',
         when='an added oscillation is slow (1.5 Hz) rather than fast (6 Hz)',
         edit=lambda x, s, t0, r: add_sine(x, 1.5, s * sd0, r), control=lambda x, s, t0, r: add_sine(x, 6.0, s * sd0, r)),
    dict(name='frequency_slower_motion', property='Frequency / period / wavelength', strengths=(0.9, 0.8, 0.7),
         unit='x speed', when='the motion is slower (longer period)', edit=lambda x, s, t0, r: slow_down(x, s),
         control=lambda x, s, t0, r: shift_motion(x, r.choice([-1, 1], len(x)) * r.integers(4, 13, len(x)))),
    dict(name='phase_gyro_lag', property='Phase', strengths=(2, 4, 8), unit='steps',
         when='the rotation (gyro) lags behind the acceleration', edit=lambda x, s, t0, r: shift_gyro(x, s),
         control=lambda x, s, t0, r: shift_all(x, s), match=False),
    dict(name='phase_gyro_lead', property='Phase', strengths=(2, 4, 8), unit='steps',
         when='the rotation (gyro) is ahead of the acceleration', edit=lambda x, s, t0, r: shift_gyro(x, -s),
         control=lambda x, s, t0, r: shift_all(x, -s), match=False),
    dict(name='bandwidth_wide', property='Bandwidth', strengths=(0.5, 1, 2), unit='x SD',
         when='added noise covers a wide band (2-10 Hz) rather than a narrow one',
         edit=lambda x, s, t0, r: add_band(x, 2.0, 10.0, s * sd0, r),
         control=lambda x, s, t0, r: add_band(x, 5.5, 6.5, s * sd0, r)),
    dict(name='bandwidth_narrow', property='Bandwidth', strengths=(0.5, 1, 2), unit='x SD',
         when='added noise covers a narrow band (5.5-6.5 Hz) rather than a wide one',
         edit=lambda x, s, t0, r: add_band(x, 5.5, 6.5, s * sd0, r),
         control=lambda x, s, t0, r: add_band(x, 2.0, 10.0, s * sd0, r)),
    dict(name='periodic', property='Periodic / aperiodic', strengths=(0.5, 1, 2), unit='x SD',
         when='added pulses repeat regularly (every 0.5 s) rather than at random times',
         edit=lambda x, s, t0, r: add_pulses(x, regular_times(len(x), r), s * sd0),
         control=lambda x, s, t0, r: add_pulses(x, irregular_times(len(x), r), s * sd0)),
    dict(name='aperiodic', property='Periodic / aperiodic', strengths=(0.5, 1, 2), unit='x SD',
         when='added pulses come at random times rather than regularly',
         edit=lambda x, s, t0, r: add_pulses(x, irregular_times(len(x), r), s * sd0),
         control=lambda x, s, t0, r: add_pulses(x, regular_times(len(x), r), s * sd0)),
    dict(name='seasonality_up', property='Seasonality', strengths=(0.25, 0.5, 0.75), unit='share of energy',
         when="the signal's own repeating cycle gets stronger", edit=lambda x, s, t0, r: move_energy(x, s, True, r),
         control=lambda x, s, t0, r: move_energy(x, s, True, r, random_bins(x, r))),
    dict(name='seasonality_down', property='Seasonality', strengths=(0.25, 0.5, 0.75), unit='share of energy',
         when="the signal's own repeating cycle gets weaker", edit=lambda x, s, t0, r: move_energy(x, s, False, r),
         control=lambda x, s, t0, r: move_energy(x, s, False, r, random_bins(x, r))),
    dict(name='trend_up', property='Trend', strengths=(1, 2, 4), unit='x SD (total rise)',
         when='body_acc_x has a rising trend', edit=lambda x, s, t0, r: body_add(x, 0, s * sd0 * ramp()),
         control=lambda x, s, t0, r: body_add(x, 0, -s * sd0 * ramp())),
    dict(name='trend_down', property='Trend', strengths=(1, 2, 4), unit='x SD (total fall)',
         when='body_acc_x has a falling trend', edit=lambda x, s, t0, r: body_add(x, 0, -s * sd0 * ramp()),
         control=lambda x, s, t0, r: body_add(x, 0, s * sd0 * ramp())),
    # sharp transitions: the control is the SAME change made gradual at the same place (a wide bump of the same
    # energy; a slow step of the same height), so only the sharpness differs
    dict(name='spike_acc_x', property='Sharp transition', strengths=(2, 4, 8), unit='x SD', local=True,
         when='body_acc_x has a sharp spike (rather than a gentle bump)',
         edit=lambda x, s, t0, r: body_add(x, 0, s * sd0 * impulse(t0)),
         control=lambda x, s, t0, r: body_add(x, 0, s * sd0 * bump(t0, 6.0))),
    dict(name='spike_gyro_x', property='Sharp transition', strengths=(2, 4, 8), unit='x SD', local=True,
         when='body_gyro_x has a sharp spike (rather than a gentle bump)',
         edit=lambda x, s, t0, r: add_channel(x, G0, s * sd3 * impulse(t0)),
         control=lambda x, s, t0, r: add_channel(x, G0, s * sd3 * bump(t0, 6.0))),
    dict(name='step_acc_x', property='Sharp transition', strengths=(1, 2, 4), unit='x SD', local=True,
         when='body_acc_x steps up suddenly (rather than slowly)',
         edit=lambda x, s, t0, r: body_add(x, 0, s * sd0 * smooth_step(t0)),
         control=lambda x, s, t0, r: body_add(x, 0, s * sd0 * smooth_step(t0, 10.0)), match=False),
]
for p in PROBES:
    p.setdefault('local', False)
    p.setdefault('match', True)        # the control's change is scaled to the size of the edit's change, window by window
PROBE = {p['name']: p for p in PROBES}
PROPERTIES = list(dict.fromkeys(p['property'] for p in PROBES))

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

# picture: every probe on one walking window, strongest strength
i_walk = int(np.flatnonzero(site.y_true[BASE['find']] == 0)[0])
x1, t01 = site.x_raw[BASE['find'][[i_walk]]], T0['find'][[i_walk]]
cols = 6
fig, axes = plt.subplots(int(math.ceil(len(PROBES) / cols)), cols, figsize=(20, 2.6 * math.ceil(len(PROBES) / cols)),
                         constrained_layout=True)
for axp, p in zip(axes.flat, PROBES):
    s = p['strengths'][-1]
    y1 = make_edit(x1, p, s, t01, 0)
    z1 = make_control(x1, y1, p, s, t01, 0)
    ch = int(np.argmax(np.abs(y1 - x1)[0].sum(0)))
    axp.plot(x1[0, :, ch], color='#9aa5b1', lw=1.1, label='original')
    axp.plot(y1[0, :, ch], color='#1f5fa8', lw=1.1, label='edit')
    axp.plot(z1[0, :, ch], color='#e08a2e', lw=0.9, ls='--', label='control')
    if p['local']:
        axp.axvline(t01[0], color='#b23b2e', lw=0.8, ls=':')
    axp.set_title('{}\n{} ({} {})'.format(p['name'], CH[ch], s, p['unit']), fontsize=9)
    axp.tick_params(labelsize=7)
for axp in axes.flat[len(PROBES):]:
    axp.axis('off')
axes.flat[0].legend(fontsize=7, frameon=False)
plt.show()
display(pd.DataFrame([dict(property=p['property'], probe=p['name'], latent_rises_when=p['when'],
                           strengths=', '.join(map(str, p['strengths'])) + ' ' + p['unit']) for p in PROBES]))'''

RUNALL_MD = r'''## 4. Run the model on every edited window
For every probe, strength and window, the edited window and its control go through the model and the SAE. For every
latent the notebook keeps how much it changed compared with the unedited window (the mean over the window; for spikes
and steps, the mean near the edit).

The table checks that the edited windows are still like the windows the SAE was trained on: `sae_fit` is the SAE's
variance explained (1 = perfect). If it falls far below the unedited value (`far from training data`), responses to
that probe are less trustworthy.'''

RUNALL = r'''W_enc, b_enc, W_dec, b_dec = (an.sw.model.W_enc, an.sw.model.b_enc, an.sw.model.W_dec, an.sw.model.b_dec)
SCALE, L = an.sw.scale, an.sw.d_sae
t_start = time.time()
_a = an.sw.center(torch.as_tensor(runner.acts(site.x_raw[BASE['find']]), dtype=torch.float32, device=DEV))
MU = _a.reshape(-1, _a.shape[-1]).mean(0) * SCALE        # one fixed mean of the SAE's input, as in training
del _a

@torch.no_grad()
def encode(acts):
    # [n, T, d] -> latent values [n, T, L], (squared error, total sum of squares). The SAE's centring comes first.
    a = an.sw.center(torch.as_tensor(acts, dtype=torch.float32, device=DEV))
    a = a.reshape(-1, acts.shape[-1]) * SCALE
    f = torch.relu(a @ W_enc + b_enc)
    xh = f @ W_dec + b_dec
    return f.view(acts.shape[0], acts.shape[1], -1), (float(((a - xh) ** 2).sum()), float(((a - MU) ** 2).sum()))

def fit(parts):
    return 1 - sum(p[0] for p in parts) / max(sum(p[1] for p in parts), 1e-12)

@torch.no_grad()
def base_pass(split):
    x = site.x_raw[BASE[split]]
    acts = runner.acts(x)
    F, v = [], []
    for s0 in range(0, len(x), 64):
        f, e = encode(acts[s0:s0 + 64])
        F.append(f.half().cpu()); v.append(e)
    return torch.cat(F), fit(v), predict(x)

@torch.no_grad()
def condition(split, x_new, F0, t0, pred0):
    acts = runner.acts(x_new)
    near, far, whole, v = [], [], [], []
    tt_ = torch.arange(T, device=DEV)[None, :]
    for s0 in range(0, len(x_new), 64):
        f, e = encode(acts[s0:s0 + 64])
        d = f - F0[s0:s0 + 64].to(DEV).float()
        dist = (tt_ - torch.as_tensor(t0[s0:s0 + 64], device=DEV)[:, None]).abs()
        mn, mf = (dist <= LOCAL_HALF).float(), (dist >= FAR_MIN).float()
        near.append(((d * mn[..., None]).sum(1) / mn.sum(1, keepdim=True)).half().cpu())
        far.append(((d * mf[..., None]).sum(1) / mf.sum(1, keepdim=True).clamp_min(1)).half().cpu())
        whole.append(d.mean(1).half().cpu())
        v.append(e)
    pred = predict(x_new)
    flips = float((pred != pred0).mean()) if pred is not None and pred0 is not None else float('nan')
    return dict(near=torch.cat(near), far=torch.cat(far), whole=torch.cat(whole), fit=fit(v), flips=flips)

BASEPASS = {s: base_pass(s) for s in BASE}
# a latent's typical active value: the 99th percentile of its non-zero values on the unedited MI-train windows
F0 = BASEPASS['find'][0].float().reshape(-1, L)
typical = np.full(L, np.nan)
step = max(1, 8_000_000 // F0.shape[0])
for c0 in range(0, L, step):
    v = F0[:, c0:c0 + step].clone()
    v[v <= 0] = float('nan')
    typical[c0:c0 + step] = torch.nanquantile(v.to(DEV), 0.99, dim=0).cpu().numpy()
typical = np.where(np.isfinite(typical), typical, np.nanmedian(typical))
del F0

RES = {}
for split in BASE:
    x0 = site.x_raw[BASE[split]]
    F0s, fit0, pred0 = BASEPASS[split]
    for p in PROBES:
        for k, s in enumerate(p['strengths']):
            seed = SEED * 1000 + zlib.crc32('{}|{}|{}'.format(split, p['name'], k).encode()) % 100000
            y = make_edit(x0, p, s, T0[split], seed)
            RES[(split, p['name'], k, 'edit')] = condition(split, y, F0s, T0[split], pred0)
            RES[(split, p['name'], k, 'control')] = condition(split, make_control(x0, y, p, s, T0[split], seed),
                                                              F0s, T0[split], pred0)
    print('{}: done ({:.0f} s)'.format(split, time.time() - t_start))

fit0 = BASEPASS['find'][1]
offd = pd.DataFrame([dict(property=PROBE[n]['property'], probe=n, sae_fit_unedited=fit0,
                          sae_fit_edit=RES[('find', n, 2, 'edit')]['fit'],
                          sae_fit_control=RES[('find', n, 2, 'control')]['fit'],
                          predictions_changed=RES[('find', n, 2, 'edit')]['flips']) for n in PROBE])
offd['far_from_training_data'] = offd.sae_fit_edit < fit0 - 0.15
print('SAE fit on unedited windows: {:.3f} (training log: {:.3f}). Strongest strength of every probe:'.format(
    fit0, r1['chosen']['logged_val_var_explained']))
display(offd.round(3))'''

RESP_MD = r'''## 5. Which latents respond to each probe
A latent **responds** to a probe when all of these hold (at the strongest strength):
1. its change for the edit minus its change for the control is at least `EFF_MIN` (10%) of its typical active value;
2. that difference is clear over the windows (`z >= Z_MIN`) and at least twice the control's own change;
3. it grows with the strength (same direction at all 3 strengths, not shrinking);
4. it is seen again on the MI-test windows (other subjects), in the same direction.

Most latents are active in only one or a few activities, so the rule is tested over all windows **and** inside each
activity; `activity` says where the response is.

Columns: `effect` = the response as a share of the latent's typical active value (positive: the latent rises, negative:
it drops); `z` = how clear it is (MI-train); `z_confirm` = the same on MI-test.'''

RESP = r'''GROUPS = ['all'] + list(site.class_names)
GM = {s: [np.ones(len(BASE[s]), bool)] + [site.y_true[BASE[s]] == k for k in range(K)] for s in BASE}

def arr(split, name, k, kind, key):
    return RES[(split, name, k, kind)][key].float().numpy()

def gstats(split, name, k, key):
    # per group of windows: mean(edit) - mean(control) [G, L], z [G, L], mean(control) [G, L]
    e, c = arr(split, name, k, 'edit', key), arr(split, name, k, 'control', key)
    D, Z, C = [], [], []
    for m in GM[split]:
        n = int(m.sum())
        d = e[m].mean(0) - c[m].mean(0)
        se_ = np.sqrt(e[m].var(0, ddof=1) / n + c[m].var(0, ddof=1) / n) + 1e-9
        D.append(d); Z.append(d / se_); C.append(c[m].mean(0))
    return np.stack(D), np.stack(Z), np.stack(C)

rows = []
for p in PROBES:
    key = 'near' if p['local'] else 'whole'
    e1, e2 = (gstats('find', p['name'], k, key)[0] / typical for k in (0, 1))
    D3, Z3, C3 = gstats('find', p['name'], 2, key)
    Dc, Zc, _ = gstats('confirm', p['name'], 2, key)
    e3, ctrl = D3 / typical, C3 / typical
    sgn = np.sign(e3)
    dose = (np.sign(e1) == sgn) & (np.sign(e2) == sgn) & (sgn * e2 >= 0.8 * sgn * e1) & (sgn * e3 >= 0.8 * sgn * e2)
    ok = ((np.abs(e3) >= EFF_MIN) & (np.abs(Z3) >= Z_MIN) & (np.abs(e3) >= 2 * np.abs(ctrl)) & dose
          & (np.sign(Dc) == sgn) & (np.abs(Zc) >= Z_CHECK))                         # [G, L]
    at_edit = np.abs(D3) / (np.abs(gstats('find', p['name'], 2, 'far')[0]) + 0.02 * typical) if p['local'] else None
    g_best = np.where(ok.any(0), np.argmax(np.where(ok, np.abs(e3), -1), 0), np.argmax(np.abs(Z3), 0))
    for j in range(L):
        g = int(g_best[j])
        rows.append(dict(latent=j, probe=p['name'], property=p['property'], **{GROUP_COL: GROUPS[g]}, effect=e3[g, j],
                         z=Z3[g, j], z_confirm=Zc[g, j], responds=bool(ok[g, j]),
                         passing=' + '.join(GROUPS[q] for q in np.flatnonzero(ok[:, j])),
                         at_edit=bool(at_edit[g, j] >= 2) if at_edit is not None else None))
EFF = pd.DataFrame(rows)
R = EFF[EFF.responds].copy()
far = set(offd.probe[offd.far_from_training_data])
R['note'] = np.where(R.probe.isin(far), 'probe far from training data', '')
print('latents that respond to at least one probe: {} of {}'.format(R.latent.nunique(), L))
display(R.groupby('probe').agg(latents=('latent', 'nunique'), rise=('effect', lambda v: int((v > 0).sum())),
                               drop=('effect', lambda v: int((v < 0).sum())))
         .reindex(list(PROBE)).fillna(0).astype(int))'''

PROP_MD = r'''## 6. Result: the latents of each property
For every property: how many latents respond, the strongest ones (latent id and effect: + rises, - drops) and the
single strongest latent with the activity where it responds. A latent can appear under several properties.

A property with **no** latent can mean: the model does not use it at this layer, or it is spread over many latents
(none passes alone), or it sits in what the centring removes (the window's average: whole-window changes such as a
larger amplitude in a still activity can be partly invisible to the SAE).'''

PROP = r'''def fmt(g, sign):
    g = g[np.sign(g.effect) == sign].sort_values('effect', key=np.abs, ascending=False).head(TOP_N)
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
                          strongest_probe=top.probe if top is not None else '',
                          strongest_effect=round(float(top.effect), 3) if top is not None else None,
                          **{GROUP_COL: top[GROUP_COL] if top is not None else ''},
                          note=top.note if top is not None else 'no latent responds'))
BYPROP = pd.DataFrame(prop_rows)
BYPROP.to_csv(os.path.join(OUT, 'latents_per_property.csv'), index=False)
display(BYPROP)

fig, ax = plt.subplots(figsize=(10, 3.6), constrained_layout=True)
n_up = [int((per_latent(pr).effect > 0).sum()) for pr in PROPERTIES]
n_dn = [int((per_latent(pr).effect < 0).sum()) for pr in PROPERTIES]
ax.barh(PROPERTIES, n_up, color='#1f5fa8', label='rises')
ax.barh(PROPERTIES, n_dn, left=n_up, color='#b23b2e', label='drops')
ax.invert_yaxis(); ax.set_xlabel('latents that respond'); ax.legend(frameon=False)
ax.set_title('Latents per property', loc='left'); plt.show()'''

LAT_MD = r'''## 7. Result: the main property of each latent
Each responding latent gets its **clearest** response (largest `z`) as its main property, in plain words.
`other_properties` lists the other properties it also responds to. A latent that responds to 4 or more properties is
marked **general**: it follows almost any change of the input rather than one property.

Why the clearest and not the largest `effect`: spikes and steps are measured near the edit (a few time steps), the other
probes as the mean over the whole sample, so their effects are on different scales and the local ones always look
bigger. `z` (how far the response stands out from the sample-to-sample noise) is comparable across probes.'''

LAT = r'''lat_rows = []
for j, g in R.groupby('latent'):
    g = g.reindex(g.z.abs().sort_values(ascending=False).index)      # clearest response first
    top = g.iloc[0]
    p = PROBE[top.probe]
    where = '' if pd.isna(top.at_edit) else (' (at the edit)' if top.at_edit else ' (whole {})'.format(SAMPLE))
    acts_ = [a for a in top.passing.split(' + ') if a and a != 'all']
    in_ = GROUP_ALL if len(acts_) == K else (GROUP_IN + ' ' + ' + '.join(acts_) if acts_ else GROUP_ACROSS)
    props = list(dict.fromkeys(g.property))
    lat_rows.append(dict(latent=int(j), main_property=top.property,
                         label='{} when {}{}, {}'.format('rises' if top.effect > 0 else 'drops', p['when'], where, in_),
                         effect=round(float(top.effect), 3), z=round(float(top.z), 1),
                         z_confirm=round(float(top.z_confirm), 1),
                         other_properties=', '.join(props[1:]), general=len(props) >= 4, note=top.note))
BYLAT = pd.DataFrame(lat_rows).sort_values('z', key=np.abs, ascending=False) if lat_rows else pd.DataFrame(
    columns=['latent', 'main_property', 'label', 'effect', 'z', 'z_confirm', 'other_properties', 'general', 'note'])
BYLAT.to_csv(os.path.join(OUT, 'property_per_latent.csv'), index=False)
print('{} latents with a main property ({} general); {} latents respond to no probe'.format(
    len(BYLAT), int(BYLAT.general.sum()) if len(BYLAT) else 0, L - len(BYLAT)))
display(BYLAT.head(60))
if len(BYLAT):
    display(BYLAT[~BYLAT.general].main_property.value_counts().rename('latents (main property)').to_frame())'''

HEAT_MD = r'''## 8. Latents x probes
The confirmed effect of the strongest (non-general) latents for every probe, grouped by property. Blue: the latent
rises; red: it drops; empty: no confirmed response.'''

HEAT = r'''top = BYLAT[~BYLAT.general].latent.head(50).tolist() if len(BYLAT) else []
if top:
    M = EFF[EFF.latent.isin(top)].pivot(index='latent', columns='probe', values='effect').loc[top, list(PROBE)]
    ok = EFF[EFF.latent.isin(top)].pivot(index='latent', columns='probe', values='responds').loc[top, list(PROBE)]
    Mv = np.where(ok.values, M.values, np.nan)
    lim = np.nanpercentile(np.abs(Mv), 95) if np.isfinite(Mv).any() else 1
    fig, ax = plt.subplots(figsize=(12, max(4, 0.22 * len(top))), constrained_layout=True)
    im = ax.imshow(Mv, aspect='auto', cmap='RdBu', vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(PROBE))); ax.set_xticklabels(list(PROBE), rotation=50, ha='right', fontsize=8)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top, fontsize=7); ax.set_ylabel('latent')
    edges = [i for i in range(1, len(PROBES)) if PROBES[i]['property'] != PROBES[i - 1]['property']]
    for e in edges:
        ax.axvline(e - 0.5, color='#444', lw=0.8)
    fig.colorbar(im, ax=ax, label='effect (share of typical active value)')
    plt.show()
else:
    print('no latent responds to any probe')'''

EX_MD = r'''## 9. Examples: the strongest latent of each property
For each property, its strongest latent on an MI-test window (a subject not used to find the response). Top: the
edited channel, original vs edited. Bottom: the latent over time, original vs edited (spike / step: `t0` dashed).'''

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
    f0, _ = encode(runner.acts(x0)); f1, _ = encode(runner.acts(y1))
    ch = int(np.argmax(np.abs(y1 - x0)[0].sum(0)))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True, constrained_layout=True)
    a1.plot(x0[0, :, ch], color='#9aa5b1', label='original'); a1.plot(y1[0, :, ch], color='#1f5fa8', label='edited')
    a1.set_ylabel(CH[ch]); a1.legend(frameon=False, fontsize=8)
    a2.plot(f0[0, :, j].cpu().numpy(), color='#9aa5b1', label='latent, original')
    a2.plot(f1[0, :, j].cpu().numpy(), color='#b23b2e', label='latent, edited')
    a2.set_ylabel('latent {}'.format(j)); a2.set_xlabel('time step'); a2.legend(frameon=False, fontsize=8)
    if p['local']:
        for a in (a1, a2):
            a.axvline(t0[0], color='#444', ls='--', lw=0.8)
    a1.set_title('{}: latent {} {} when {}\n(MI-test window, {}, subject {})'.format(
        prop, j, 'rises' if r.effect > 0 else 'drops', p['when'], site.class_names[site.y_true[BASE['confirm'][i]]],
        site.subject_id[BASE['confirm'][i]]), loc='left', fontsize=9)
    plt.show()'''

SAVE_MD = r'''## 10. Saved files
| File | Contents |
|---|---|
| `latents_per_property.csv` | section 6: the latents of each property |
| `property_per_latent.csv` | section 7: the main property of each latent |
| `probe_responses.csv` | every confirmed response (latent, probe, effect, activity) |
| `probe_check.csv` | section 4: how close the edited windows stay to the training data |'''

SAVE = r'''R.to_csv(os.path.join(OUT, 'probe_responses.csv'), index=False)
offd.to_csv(os.path.join(OUT, 'probe_check.csv'), index=False)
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
| **Amplitude** | each sensor's daily swing (its deviation from its own daily mean) made larger or smaller | a change of the same size with random timing |
| **Frequency / period / wavelength** | a fast oscillation (period 1 h) added instead of a slow one (period 6 h) | the other frequency |
| **Phase** | the whole day shifted later or earlier (rush hours move); one group of sensors shifted against the rest | the opposite shift; random sensors from the other groups shifted |
| **Bandwidth** | added noise covering a wide band (periods 36 min - 3 h) instead of a narrow one (around 1 h) | the other bandwidth (same centre, same energy) |
| **Periodic / aperiodic** | added pulses that repeat every 2 h instead of at random times | the other timing (same pulses, same energy) |
| **Seasonality** | the typical daily pattern (each sensor's average day) made stronger or weaker | a non-typical pattern (the average day moved by 12 h) scaled the same way |
| **Trend** | occupancy rising or falling through the day (a straight line) | the opposite trend |
| **Sharp transition** | a 10-minute spike, or a sudden step up, at one time | the same change made gradual at the same time (a gentle bump of the same energy; a slow step of the same height) |

**Frequency, period and wavelength are one property.** Period = 1 / frequency, and for a time series the wavelength is
the period counted in time steps (1-hour period = 24 cycles per day = wavelength 6 steps; 6-hour period = 4 cycles per
day = 36 steps). Changing one changes the other two, so they share one set of probes and one row in the results.

**How to read the results:** section 6 lists, for every property, the latents that respond (main result). Section 7
gives each latent its main property. "Rises" means the latent fires more when the property is changed as described;
"drops" means it fires less. Responses are tested over all days and inside each day of the week.

**Kaggle inputs** (every file is found anywhere under `/kaggle/input`):
1. {capture}
2. {sae_out}
3. the code dataset with `sae.py`, `sae_props.py`, `sae_scoring.py`, `sae_analysis.py`, `sae_standard.py`, `sae_edits.py`;
4. {run}: **required**, because the model is re-run on the edited days.

**Settings:** GPU T4, Internet off. Runtime: about 15-40 minutes. Outputs: `/kaggle/working/simple_probes/{site}/`.'''

P_BASE_MD = r'''## 2. Real days to edit
The same number of days per day of the week (all of them when there are fewer). MI-train days are used to find the
responses, MI-test days to confirm them. Spikes and steps are placed at a random time `t0` in each day (between about
02:30 and 21:30).'''

P_BASE = r'''rng = np.random.default_rng(SEED)
K, T, C = len(site.class_names), site.T, site.C
FAR_MIN = 24                                      # spike / step: "far from the edit" = at least 4 h away
GROUP_COL, GROUP_IN, GROUP_ALL, GROUP_ACROSS = 'weekday', 'on', 'on every day of the week', 'across weekdays'
SAMPLE = 'day'                                    # one sample = one day
HOURS = np.arange(T) / 6.0                        # time of day in hours (10-min steps)

def pick(split_code, n_per):
    out = []
    for k in range(K):
        cand = np.flatnonzero((site.mi_split == split_code) & (site.y_true == k))
        out.append(np.sort(rng.choice(cand, min(n_per, len(cand)), replace=False)))
    return np.concatenate(out)

BASE = {'find': pick(0, N_PER_CLASS), 'confirm': pick(1, N_CHECK_PER_CLASS)}
T0 = {s: rng.integers(15, T - 15, len(v)) for s, v in BASE.items()}
lab_x = site.x_raw[site.mi_split == 0]
SD = lab_x.reshape(-1, C).std(0).astype(np.float64)        # each sensor's occupancy SD (MI-train)
SD = np.maximum(SD, np.percentile(SD, 5))                    # nearly flat sensors still get a small edit
LO, HI = float(lab_x.min()), float(lab_x.max())              # edited days are clipped to this occupancy range
for s, v in BASE.items():
    print('{:<8} {} days | per day of the week {}'.format(
        s, len(v), dict(zip(site.class_names, np.bincount(site.y_true[v], minlength=K)))))
print('{} sensors x {} steps of 10 min | occupancy range {:.3f}-{:.3f}'.format(C, T, LO, HI))'''

P_PROBES_MD = r'''## 3. The probes
Every probe changes every sensor by the same shape, in units of that sensor's own SD (so the network's mean
occupancy changes too), at 3 strengths. The edited day is clipped to the occupancy range seen on MI-train, and every
control is scaled to change each sensor as much as the edit did (after clipping). The plot shows every probe on one
day, as the mean occupancy of the edited sensors: the original (grey), the edit (blue) and its control (orange).'''

P_PROBES = r'''REF = lab_x.mean(0).astype(np.float64)                     # [T, C] each sensor's average day (MI-train)
REF_OFF = np.roll(REF, T // 2, axis=0)                     # the average day moved by 12 h: not the typical pattern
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

def smooth_step(t0, width=0.7):                            # a step up at t0 (width 0.7: sudden; 6: about 2 h)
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
    dict(name='amplitude_up', property='Amplitude', strengths=(1.25, 1.5, 2.0), unit='x daily swing',
         when='the daily swing gets larger', edit=lambda x, s, t0, r: scale_swing(x, s), control=None),
    dict(name='amplitude_down', property='Amplitude', strengths=(0.8, 0.6, 0.4), unit='x daily swing',
         when='the daily swing gets smaller', edit=lambda x, s, t0, r: scale_swing(x, s), control=None),
    dict(name='frequency_high', property='Frequency / period / wavelength', strengths=(0.5, 1, 2), unit='x SD',
         when='an added oscillation is fast (period 1 h) rather than slow (6 h)',
         edit=lambda x, s, t0, r: add_osc(x, 24, s, r), control=lambda x, s, t0, r: add_osc(x, 4, s, r)),
    dict(name='frequency_low', property='Frequency / period / wavelength', strengths=(0.5, 1, 2), unit='x SD',
         when='an added oscillation is slow (period 6 h) rather than fast (1 h)',
         edit=lambda x, s, t0, r: add_osc(x, 4, s, r), control=lambda x, s, t0, r: add_osc(x, 24, s, r)),
    dict(name='phase_later', property='Phase', strengths=(1, 3, 6), unit='steps of 10 min',
         when='the whole day is shifted later (rush hours later)', edit=lambda x, s, t0, r: shift_day(x, s),
         control=lambda x, s, t0, r: shift_day(x, -s)),
    dict(name='phase_earlier', property='Phase', strengths=(1, 3, 6), unit='steps of 10 min',
         when='the whole day is shifted earlier (rush hours earlier)', edit=lambda x, s, t0, r: shift_day(x, -s),
         control=lambda x, s, t0, r: shift_day(x, s)),
    dict(name='phase_group_later', property='Phase', strengths=(1, 3, 6), unit='steps of 10 min',
         when='one group of sensors runs later than the rest of the network',
         edit=lambda x, s, t0, r: shift_day(x, s, IN_BIG),
         control=lambda x, s, t0, r: shift_random_sensors(x, s, r), per='day'),
    dict(name='bandwidth_wide', property='Bandwidth', strengths=(0.5, 1, 2), unit='x SD',
         when='added noise covers a wide band (periods 36 min - 3 h) rather than a narrow one',
         edit=lambda x, s, t0, r: add_band(x, 8, 40, s, r), control=lambda x, s, t0, r: add_band(x, 23, 25, s, r)),
    dict(name='bandwidth_narrow', property='Bandwidth', strengths=(0.5, 1, 2), unit='x SD',
         when='added noise covers a narrow band (around 1 h) rather than a wide one',
         edit=lambda x, s, t0, r: add_band(x, 23, 25, s, r), control=lambda x, s, t0, r: add_band(x, 8, 40, s, r)),
    dict(name='periodic', property='Periodic / aperiodic', strengths=(0.5, 1, 2), unit='x SD',
         when='added pulses repeat regularly (every 2 h) rather than at random times',
         edit=lambda x, s, t0, r: add_pulses(x, regular_times(len(x), r), s),
         control=lambda x, s, t0, r: add_pulses(x, irregular_times(len(x), r), s)),
    dict(name='aperiodic', property='Periodic / aperiodic', strengths=(0.5, 1, 2), unit='x SD',
         when='added pulses come at random times rather than regularly',
         edit=lambda x, s, t0, r: add_pulses(x, irregular_times(len(x), r), s),
         control=lambda x, s, t0, r: add_pulses(x, regular_times(len(x), r), s)),
    dict(name='seasonality_up', property='Seasonality', strengths=(1.25, 1.5, 2.0), unit='x typical pattern',
         when='the typical daily pattern gets stronger', edit=lambda x, s, t0, r: scale_seasonal(x, s),
         control=lambda x, s, t0, r: scale_seasonal(x, s, REF_OFF)),
    dict(name='seasonality_down', property='Seasonality', strengths=(0.75, 0.5, 0.25), unit='x typical pattern',
         when='the typical daily pattern gets weaker', edit=lambda x, s, t0, r: scale_seasonal(x, s),
         control=lambda x, s, t0, r: scale_seasonal(x, s, REF_OFF)),
    dict(name='trend_up', property='Trend', strengths=(1, 2, 4), unit='x SD (total rise)',
         when='occupancy rises through the day', edit=lambda x, s, t0, r: add_all(x, s * ramp()),
         control=lambda x, s, t0, r: add_all(x, -s * ramp())),
    dict(name='trend_down', property='Trend', strengths=(1, 2, 4), unit='x SD (total fall)',
         when='occupancy falls through the day', edit=lambda x, s, t0, r: add_all(x, -s * ramp()),
         control=lambda x, s, t0, r: add_all(x, s * ramp())),
    # sharp transitions: the control is the SAME change made gradual at the same time (a wide bump of the same
    # energy; a slow step of the same height), so only the sharpness differs
    dict(name='spike', property='Sharp transition', strengths=(2, 4, 8), unit='x SD', local=True,
         when='occupancy has a sharp 10-min spike (rather than a gentle bump)',
         edit=lambda x, s, t0, r: add_all(x, s * impulse(t0)), control=lambda x, s, t0, r: add_all(x, s * bump(t0, 3.0))),
    dict(name='step_up', property='Sharp transition', strengths=(1, 2, 4), unit='x SD', local=True,
         when='occupancy steps up suddenly (rather than slowly)',
         edit=lambda x, s, t0, r: add_all(x, s * smooth_step(t0)),
         control=lambda x, s, t0, r: add_all(x, s * smooth_step(t0, 6.0)), match=False),
]
for p in PROBES:
    p.setdefault('local', False)
    p.setdefault('match', True)
    p.setdefault('per', 'sensor')
PROBE = {p['name']: p for p in PROBES}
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

# picture: every probe on one day, strongest strength (mean occupancy of the edited sensors)
i0 = int(np.flatnonzero(site.y_true[BASE['find']] == 0)[0])
x1, t01 = site.x_raw[BASE['find'][[i0]]], T0['find'][[i0]]
cols = 6
fig, axes = plt.subplots(int(math.ceil(len(PROBES) / cols)), cols, figsize=(20, 2.6 * math.ceil(len(PROBES) / cols)),
                         constrained_layout=True)
for axp, p in zip(axes.flat, PROBES):
    s = p['strengths'][-1]
    y1 = make_edit(x1, p, s, t01, 0)
    z1 = make_control(x1, y1, p, s, t01, 0)
    ed = np.abs(y1 - x1)[0].max(0) > 0
    ed = ed if ed.any() else np.ones(C, bool)
    axp.plot(HOURS, x1[0][:, ed].mean(1), color='#9aa5b1', lw=1.1, label='original')
    axp.plot(HOURS, y1[0][:, ed].mean(1), color='#1f5fa8', lw=1.1, label='edit')
    axp.plot(HOURS, z1[0][:, ed].mean(1), color='#e08a2e', lw=0.9, ls='--', label='control')
    if p['local']:
        axp.axvline(HOURS[t01[0]], color='#b23b2e', lw=0.8, ls=':')
    axp.set_title('{}\nmean of {} sensors ({} {})'.format(p['name'], int(ed.sum()), s, p['unit']), fontsize=9)
    axp.tick_params(labelsize=7)
for axp in axes.flat[len(PROBES):]:
    axp.axis('off')
axes.flat[0].legend(fontsize=7, frameon=False)
axes.flat[0].set_xlabel('hour of the day', fontsize=8)
plt.show()
display(pd.DataFrame([dict(property=p['property'], probe=p['name'], latent_rises_when=p['when'],
                           strengths=', '.join(map(str, p['strengths'])) + ' ' + p['unit']) for p in PROBES]))'''

P_EX_MD = r'''## 9. Examples: the strongest latent of each property
For each property, its strongest latent on an MI-test day (a day not used to find the response). Top: the mean
occupancy of the edited sensors, original vs edited. Bottom: the latent over the day, original vs edited (spike /
step: `t0` dashed).'''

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
    f0, _ = encode(runner.acts(x0)); f1, _ = encode(runner.acts(y1))
    ed = np.abs(y1 - x0)[0].max(0) > 0
    ed = ed if ed.any() else np.ones(C, bool)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True, constrained_layout=True)
    a1.plot(HOURS, x0[0][:, ed].mean(1), color='#9aa5b1', label='original')
    a1.plot(HOURS, y1[0][:, ed].mean(1), color='#1f5fa8', label='edited')
    a1.set_ylabel('occupancy\n(mean of {} sensors)'.format(int(ed.sum()))); a1.legend(frameon=False, fontsize=8)
    a2.plot(HOURS, f0[0, :, j].cpu().numpy(), color='#9aa5b1', label='latent, original')
    a2.plot(HOURS, f1[0, :, j].cpu().numpy(), color='#b23b2e', label='latent, edited')
    a2.set_ylabel('latent {}'.format(j)); a2.set_xlabel('hour of the day'); a2.legend(frameon=False, fontsize=8)
    if p['local']:
        for a in (a1, a2):
            a.axvline(HOURS[t0[0]], color='#444', ls='--', lw=0.8)
    a1.set_title('{}: latent {} {} when {}\n(MI-test day, sample {}, {})'.format(
        prop, j, 'rises' if r.effect > 0 else 'drops', p['when'], BASE['confirm'][i],
        site.class_names[site.y_true[BASE['confirm'][i]]]), loc='left', fontsize=9)
    plt.show()'''


PEMS_WORDS = [
            ('## 4. Run the model on every edited window', '## 4. Run the model on every edited day'),
            ('For every probe, strength and window, the edited window and its control', 'For every probe, strength and '
             'day, the edited day and its control'),
            ('compared with the unedited window (the mean over the window;', 'compared with the unedited day (the mean '
             'over the day;'),
            ('checks that the edited windows are still like the windows the SAE', 'checks that the edited days are '
             'still like the days the SAE'),
            ('2. that difference is clear over the windows', '2. that difference is clear over the days'),
            ('4. it is seen again on the MI-test windows (other subjects), in the same direction.',
             '4. it is seen again on the MI-test days, in the same direction.'),
            ('Most latents are active in only one or a few activities, so the rule is tested over all windows **and** '
             'inside each\nactivity; `activity` says where the response is.',
             'A latent may respond on some days of the week only (for example on working days but not at the weekend), '
             'so the rule\nis tested over all days **and** inside each day of the week; `weekday` says where the '
             'response is.'),
            ("single strongest latent with the activity where it responds", "single strongest latent with the "
             "day of the week where it responds"),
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
    title, capture, sae_out, run = analysis_inputs(site)
    uci = dataset == 'UCIHAR'
    pad = lambda v, w: ' ' * max(1, w - len(repr(v)))
    run_cell = RUN.format(model=model, layer=layer, tower=tower, dataset=dataset, pad1=pad(model, 16),
                          pad2=pad(tower, 16), pad3=pad(dataset, 14), local_half=8 if uci else 3,
                          pad4=' ' * (11 - len(str(8 if uci else 3))),
                          samples='windows' if uci else 'days', group='activity' if uci else 'day of the week',
                          other='other subjects' if uci else 'other days')
    head = (HEADER if uci else P_HEADER).format(title=title, capture=capture, sae_out=sae_out, run=run, site=site)
    shared_md = dict(RUNALL=RUNALL_MD, RESP=RESP_MD, PROP=PROP_MD, LAT=LAT_MD, HEAT=HEAT_MD, SAVE=SAVE_MD)
    if not uci:                                            # UCI HAR wording -> PEMS-SF wording in the shared text
        for old, new in PEMS_WORDS:
            hits = [k for k, v in shared_md.items() if old in v]
            assert len(hits) == 1, ('PEMS-SF wording', old[:60], hits)
            shared_md[hits[0]] = shared_md[hits[0]].replace(old, new)
        assert not any(w in v for v in shared_md.values() for w in ('window', 'activit', 'subject')), shared_md
    cells = [md(head), md('## Settings'), code(run_cell), code(IMPORTS), md(LOAD_MD), code(LOAD),
             md(BASE_MD if uci else P_BASE_MD), code(BASE if uci else P_BASE),
             md(PROBES_MD if uci else P_PROBES_MD), code(PROBES if uci else P_PROBES),
             md(shared_md['RUNALL']), code(RUNALL), md(shared_md['RESP']), code(RESP), md(shared_md['PROP']), code(PROP),
             md(shared_md['LAT']), code(LAT), md(shared_md['HEAT']), code(HEAT),
             md(EX_MD if uci else P_EX_MD), code(EX if uci else P_EX), md(shared_md['SAVE']), code(SAVE)]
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
