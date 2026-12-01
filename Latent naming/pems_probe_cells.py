"""PEMS-SF versions of the cells of the synthetic-probe notebook that depend on the dataset.

Used by make_probe_notebooks.py: the PEMS-SF notebooks are the UCI HAR template with these cells swapped in (keyed by
cell index in the template). Everything else (model run, response rule, labels, plots) is shared.

PEMS-SF: one sample = one day of occupancy (0-1) of 963 freeway sensors, T = 144 steps of 10 min; class = weekday.
"""

HEADER = '''# Synthetic probes of ReLU-SAE latents: {title} (centred SAE, v3)

**Centred SAE.** The SAE is the double-centred one (`train_sae_{site}_centred`). Its centring map is stored in the
checkpoint and is applied before every encoding here, exactly as in the analysis notebook (`analyze_{site}_centred`).
Section 1 stops if the SAE is not centred or does not reproduce its training log.

The observational analysis labels latents by matching their activations with signal properties measured on real days.
This notebook asks the question the other way round: **make controlled synthetic versions of real days, run them
through the frozen model, and see which SAE latents respond to which change.**

**PEMS-SF:** one sample is one day of occupancy (0-1) from 963 freeway sensors, in 144 steps of 10 minutes. The class
is the day of the week. For each probe (for example "a short jam at time t0", "the whole day 30 minutes later"):

1. Take real days from the capture file: MI-train days to find responses, MI-test days to confirm them.
2. Change only that property at 3 strengths: on every sensor (in units of that sensor's own SD) or on one sensor
   cluster. Results are clipped to the occupancy range seen on MI-train.
3. Make a **sham** for every edit: a change of about the same size on every sensor that does **not** carry the
   property under test (section 3 lists them). For a jam it is the same change with random phases; for a tone it is
   noise of the same energy; for a network-wide level change it is the same size with a random sign per sensor.
4. Re-run the **frozen classifier** (`sae_edits.ModelRunner`), take the layer activations and encode them with the
   **trained SAE** (the same one the analysis used).
5. A latent **responds** to a probe when all of these hold:
   - the change is large relative to the latent's usual size
   - it beats the sham
   - it grows with strength
   - it repeats on the MI-test days

   This is tested over all days and **inside each day of the week**.

Each latent's label is built from its strongest specific responses, for example "[sharp transition] fires at a short
jam (at the edit)" or "[phase shift] drops with the whole day shifted later", with the weekdays where the response
happens. If the analysis notebook's `label_table.csv` is attached, the probe labels are compared with it.

**Two levels (v3).** The centred SAE removes each day's mean activation over its tokens before encoding. Properties
of the day as a whole (its overall level, for example) live mostly in that mean, so the token SAE cannot label them.
Section 6b trains a small dictionary on the per-day means and applies the same test to it. A latent label therefore
says which level it comes from: **token** (how a time step differs from the rest of its day) or **sample** (the day
as a whole).

**Kaggle inputs.** These are the same inputs as the analysis notebook (every file is found anywhere under `/kaggle/input`):
1. {capture}
2. {sae_out}
3. the code dataset, with `sae.py`, `sae_props.py`, `sae_scoring.py`, `sae_analysis.py`, `sae_pages.py` and `sae_edits.py`;
4. the pilot output (`frozen_settings.json`);
5. {run}: **required** here because the model is re-run;
6. optional: the analysis notebook output (`label_table.csv`), for the comparison in the last section.

**Settings:** GPU T4, Internet off. 19 probes on every MI-train and MI-test day (up to 50 + 25 per weekday) of 963
sensors; the runtime has not been measured yet (expect 15-40 minutes).'''

RUN = '''# ===================== RUN =====================
import os
MODEL = {model!r:<16} # time-token sites only (vanilla | gtn step tower | tst-sup | tst-ft); PEMS-SF only
DATASET = 'PEMS-SF'
LAYER = {layer}
TOWER = {tower!r:<16} # GTN: 'step'; others: None
SAE_CHOICE = 'auto'          # same SAE as the analysis notebook ('auto' | 'final' | 'best' | path)
SAE_CENTER = 'both'          # only the double-centred SAE (as in the analysis notebook)

N_BASE_PER_CLASS = 50        # MI-train days per weekday that get edited (all of them when a weekday has fewer)
N_CHECK_PER_CLASS = 25       # MI-test days per weekday (confirming responses on other days)
LOCAL_HALF = 3               # local probes: response measured at |t - t0| <= 3 steps (30 min)
FAR_MIN = 24                 # ... and compared with tokens at |t - t0| >= 24 steps (4 h)
EFF_MIN = 0.10               # response >= 10% of the latent's typical active value (99th pct of non-zero values)
Z_MIN = 6.0                  # edit vs sham, z over days (about 512 latents x 19 probes are tested)
Z_CHECK = 3.0                # same direction and z >= this on the MI-test days
SEED = 0
SHOW_EXAMPLES = 4

MODEL_CODE_DIR = None        # folder with the model code (TST: models/ datasets/ utils/; GTN: module/ dataset_process/);
                             # None = search INPUT_ROOT (also inside .zip files)
INPUT_ROOT = os.environ.get('SAE_INPUT_ROOT', '/kaggle/input')
OUTPUT_DIR = os.environ.get('SAE_OUTPUT_DIR', '/kaggle/working/analysis')'''

BASE_MD = '''## 2. Base days
Real days, the same number per weekday (all of them when a weekday has fewer). MI-train days are used to find
responses and MI-test days to confirm them. Every probe edits a copy of these days. Local probes are placed at a random
time step `t0` per day (between about 02:30 and 21:20), the same for every strength and for the sham.'''

BASE = '''rng = np.random.default_rng(SEED)
K = len(site.class_names)
T = site.T

def pick(code_, n_per):
    out = []
    for k in range(K):
        cand = np.flatnonzero((site.mi_split == code_) & (site.y_true == k))
        out.append(np.sort(rng.choice(cand, min(n_per, len(cand)), replace=False)))
    return np.concatenate(out)

BASE = {'label': pick(0, N_BASE_PER_CLASS), 'check': pick(1, N_CHECK_PER_CLASS)}
T0 = {s: rng.integers(FAR_MIN // 2 + LOCAL_HALF, T - FAR_MIN // 2 - LOCAL_HALF, len(v)) for s, v in BASE.items()}
lab_x = site.x_raw[site.mi_split == 0]
SD = lab_x.reshape(-1, site.C).std(0).astype(np.float64)    # per-sensor SD on MI-train (occupancy units)
SD = np.maximum(SD, np.percentile(SD, 5))                    # nearly flat sensors still get a small edit
CTX = dict(sd=SD, fs=settings.fs['PEMS-SF'], T=T)
for s, v in BASE.items():
    print(s, len(v), 'days |', dict(zip(site.class_names, np.bincount(site.y_true[v], minlength=K))))
print('{} sensors x {} steps of 10 min | occupancy SD per sensor: median {:.4f} (5-95%: {:.4f}-{:.4f})'.format(
    site.C, T, np.median(SD), *np.percentile(SD, [5, 95])))'''

PROBES_MD = '''## 3. The probes
Every probe changes one property of `x_raw` (occupancy) at 3 strengths. Most probes change every sensor by the same
shape, in units of that sensor's own SD on MI-train, so the network mean (`occ_mean`) and the cluster means change too.
The edited day is clipped to the occupancy range seen on MI-train. Every probe is named
`<property>_<what>_<sensors>` after the time-series property it changes, and every label starts with that property in
brackets.

| Property | Probes | What changes |
|---|---|---|
| Sharp transition | `transition_spike_all`, `transition_jam_all`, `transition_step_up_all` | A sudden local change at `t0`: a 10-min spike, a short jam (about 1 h bump), or a step up that lasts for the rest of the day |
| Level | `level_up_all`, `level_down_all` | Occupancy raised or lowered all day (see the note on the centred SAE at the top) |
| Trend | `trend_up_all`, `trend_down_all` | A zero-mean linear ramp across the day: a trend without a level change |
| Amplitude | `amplitude_up_all`, `amplitude_down_all`, `amplitude_outage_all` | Each sensor's deviation from its own daily mean multiplied by k (larger or smaller daily swing, same mean); or a data outage at `t0` (every sensor at the lowest occupancy) |
| Frequency | `frequency_tone_4cpd_all`, `frequency_tone_24cpd_all`, `frequency_burst_24cpd_all` | An added oscillation with a 6-hour or 1-hour period (4 or 24 cycles per day, the analysis' band units), or a 2-hour burst of the 1-hour one at `t0` |
| Phase shift | `phase_shift_later_all`, `phase_shift_earlier_all`, `phase_shift_cluster_later` | The whole day played 10 / 30 / 60 min later or earlier (rush hours move: the analysis' `phase_shift` against the average day); or only the largest sensor cluster later than the rest (`phase_shift[cluster_k]` against `occ_mean`). Edges are reflected, so there is no wrap-around jump |
| Seasonality | `seasonality_up_all`, `seasonality_down_all` | The part of each sensor's day that follows its **average day** (MI-train, the analysis' seasonal reference) multiplied by k; the rest of the day is kept. A stronger or weaker typical daily pattern |
| Noise | `noise_white_all` | White noise added to every sensor |

The sensor clusters are the analysis' own (`sae_props.pems_clusters` on MI-train with the frozen settings) and are
saved as `pems_sensor_clusters.npy`.

**Shams (v3).** Each edit is compared with a sham of about the same size (per sensor and day, after clipping) that does
not carry the tested property:

| Probes | Sham |
|---|---|
| sharp transitions, `amplitude_*` | the edit's change with random phases shared by all sensors (same size, time steps and frequencies; no consistent timing or direction) |
| `level_up_all` / `level_down_all` | the same shift with a random sign per sensor (no network-wide level change) |
| `trend_up_all` / `trend_down_all` | the same ramp in the other direction |
| `frequency_tone_*` | white noise of the same energy (one pattern per day, shared by the sensors like the tone) |
| `frequency_burst_24cpd_all` | a burst of white noise with the same envelope and energy |
| `phase_shift_later_all` / `phase_shift_earlier_all` | the day shifted the same number of steps the other way |
| `phase_shift_cluster_later` | as many randomly chosen sensors from the other clusters shifted later (same energy per day) |
| `seasonality_*` | the same scaling of a pattern that is not the typical day (the average day moved by 12 h) |
| `noise_white_all` | smooth noise of the same energy (rough vs smooth) |

The random-phase sham of v2 has the same spectrum as a tone or white noise, so those probes could never beat it, and
its smooth-noise sham for a level change was so large that it broke the SAE (variance explained far below 0).'''

PROBES = '''# x_raw [n, T, C]: occupancy (0-1) of C freeway sensors in T = 144 steps of 10 min; one sample = one day.
# Most edits change every sensor by the same shape in units of its own SD (section 2), so occ_mean and the cluster
# means move as well. The edited day is clipped to the occupancy range seen on MI-train.
C = site.C
LO, HI = float(lab_x.min()), float(lab_x.max())
REF = lab_x.mean(0).astype(np.float64)                     # [T, C] each sensor's average day on MI-train
CLUSTERS = sp.pems_clusters(lab_x, settings.n_pems_clusters, settings.seed)   # the analysis' sensor clusters
BIG = int(np.bincount(CLUSTERS).argmax())                  # the largest cluster: shifted by the cluster probe
IN_BIG = CLUSTERS == BIG
np.save(os.path.join(OUT, 'pems_sensor_clusters.npy'), CLUSTERS)
print('occupancy range {:.3f}-{:.3f} | sensors per cluster {} | the cluster probe shifts cluster_{}'.format(
    LO, HI, np.bincount(CLUSTERS).tolist(), BIG))

def _t():
    return np.arange(T)[None, :]

def add_all(x, d):                                        # d [n, T] in SD units: every sensor gets d x its own SD
    x += d[:, :, None] * SD[None, None, :]

def impulse(t0):
    out = np.zeros((len(t0), T))
    for i, c in enumerate(t0):
        out[i, c - 1:c + 2] = (0.5, 1.0, 0.4)
    return out

def bump(t0, sigma):
    return np.exp(-0.5 * ((_t() - t0[:, None]) / sigma) ** 2)

def smooth_step(t0, width=1.0):
    return 1 / (1 + np.exp(-(_t() - t0[:, None]) / width))

def ramp():                                               # zero-mean linear ramp from -0.5 to +0.5
    return np.broadcast_to(_t() / (T - 1) - 0.5, (1, T))

def osc(f_cpd, phase):                                    # f in cycles per day; one phase per day
    return np.sin(2 * np.pi * f_cpd * _t() / T + phase[:, None])

def hann_burst(t0, f_cpd, half, phase):
    u = (_t() - t0[:, None]) / half
    env = np.where(np.abs(u) < 1, 0.5 * (1 + np.cos(np.pi * u)), 0.0)
    return env * osc(f_cpd, phase)

def scale_daily_swing(x, k):                              # deviation from each sensor's own daily mean x k
    mu = x.mean(1, keepdims=True)
    x[:] = mu + k * (x - mu)

def _reflect(src_):
    src_ = np.where(src_ < 0, -src_, src_)
    return np.where(src_ > T - 1, 2 * (T - 1) - src_, src_)

def shift_day(x, lag, sensors=None):                      # the day played lag steps later (lag < 0: earlier)
    src_ = _reflect(np.arange(T) - int(lag))              # edges reflected: no wrap-around jump
    if sensors is None:
        x[:] = x[:, src_]
    else:
        x[:, :, sensors] = x[:, src_][:, :, sensors]

def scale_seasonal(x, k, ref=None):
    # the part of each sensor's day that follows its average day (projection on REF - its mean) x k; rest kept
    ref = REF if ref is None else ref
    r = ref - ref.mean(0, keepdims=True)                                     # [T, C]
    y = x - x.mean(1, keepdims=True)
    a = (y * r[None]).sum(1, keepdims=True) / np.maximum((r ** 2).sum(0), 1e-12)[None, None, :]
    x += (k - 1) * a * r[None]

def outage(x, t0, half):                                  # every sensor at the lowest occupancy for 2*half+1 steps
    m = np.abs(_t() - t0[:, None]) <= half
    x[m] = LO

def add_noise(x, s, r):
    x += s * SD[None, None, :] * r.standard_normal(x.shape)

ones = lambda x: np.ones((len(x), T))
PROBES = [
    # name, property, family, scope, strengths, unit, text, fn(x, s, t0, rng)
    # `family` groups probes that test the same thing in two directions (merged in section 6, mapped in section 10).
    # --- sharp transition: sudden, local changes at t0 (every sensor)
    ('transition_spike_all', 'sharp transition', 'spike', 'local', (2, 4, 8), 'x SD', 'a 10-min spike in occupancy',
     lambda x, s, t0, r: add_all(x, s * impulse(t0))),
    ('transition_jam_all', 'sharp transition', 'jam', 'local', (1, 2, 4), 'x SD',
     'a short jam (about 1 h bump in occupancy)',
     lambda x, s, t0, r: add_all(x, s * bump(t0, 2.0))),
    ('transition_step_up_all', 'sharp transition', 'step', 'local', (1, 2, 4), 'x SD',
     'a step up in occupancy (higher for the rest of the day)',
     lambda x, s, t0, r: add_all(x, s * smooth_step(t0))),
    # --- level: the whole day raised or lowered
    ('level_up_all', 'level', 'level', 'global', (0.5, 1, 2), 'x SD', 'higher occupancy all day',
     lambda x, s, t0, r: add_all(x, s * ones(x))),
    ('level_down_all', 'level', 'level', 'global', (0.5, 1, 2), 'x SD', 'lower occupancy all day',
     lambda x, s, t0, r: add_all(x, -s * ones(x))),
    # --- trend: gradual change across the day (no level change)
    ('trend_up_all', 'trend', 'trend', 'global', (1, 2, 4), 'x SD (total rise)', 'occupancy rising through the day',
     lambda x, s, t0, r: add_all(x, s * ramp())),
    ('trend_down_all', 'trend', 'trend', 'global', (1, 2, 4), 'x SD (total fall)', 'occupancy falling through the day',
     lambda x, s, t0, r: add_all(x, -s * ramp())),
    # --- amplitude
    ('amplitude_up_all', 'amplitude', 'amplitude', 'global', (1.25, 1.5, 2.0), 'factor',
     'a larger daily swing (deviation from the daily mean x k)',
     lambda x, s, t0, r: scale_daily_swing(x, s)),
    ('amplitude_down_all', 'amplitude', 'amplitude', 'global', (0.8, 0.6, 0.4), 'factor',
     'a smaller daily swing (deviation from the daily mean x k)',
     lambda x, s, t0, r: scale_daily_swing(x, s)),
    ('amplitude_outage_all', 'amplitude', 'outage', 'local', (1, 3, 6), 'half-width (steps)',
     'a data outage (every sensor at the lowest occupancy)',
     lambda x, s, t0, r: outage(x, t0, int(s))),
    # --- frequency (cycles per day)
    ('frequency_tone_4cpd_all', 'frequency', 'frequency', 'global', (0.5, 1, 2), 'x SD',
     'an added 6-hour oscillation (4 cycles/day)',
     lambda x, s, t0, r: add_all(x, s * osc(4, r.uniform(0, 2 * np.pi, len(x))))),
    ('frequency_tone_24cpd_all', 'frequency', 'frequency', 'global', (0.5, 1, 2), 'x SD',
     'an added 1-hour oscillation (24 cycles/day)',
     lambda x, s, t0, r: add_all(x, s * osc(24, r.uniform(0, 2 * np.pi, len(x))))),
    ('frequency_burst_24cpd_all', 'frequency', 'frequency', 'local', (1, 2, 4), 'x SD',
     'a 2-hour burst of a 1-hour oscillation',
     lambda x, s, t0, r: add_all(x, s * hann_burst(t0, 24, 6, r.uniform(0, 2 * np.pi, len(x))))),
    # --- phase shift: the day earlier / later than the average day; one cluster against the network
    ('phase_shift_later_all', 'phase shift', 'shift', 'global', (1, 3, 6), 'steps (10 min)',
     'the whole day shifted later (rush hours later)',
     lambda x, s, t0, r: shift_day(x, s)),
    ('phase_shift_earlier_all', 'phase shift', 'shift', 'global', (1, 3, 6), 'steps (10 min)',
     'the whole day shifted earlier (rush hours earlier)',
     lambda x, s, t0, r: shift_day(x, -s)),
    ('phase_shift_cluster_later', 'phase shift', 'cluster_shift', 'global', (1, 3, 6), 'steps (10 min)',
     'one sensor cluster shifted later than the rest of the network',
     lambda x, s, t0, r: shift_day(x, s, IN_BIG)),
    # --- seasonality: the typical daily pattern (average day) stronger or weaker
    ('seasonality_up_all', 'seasonality', 'seasonality', 'global', (1.25, 1.5, 2.0), 'factor',
     'a stronger typical daily pattern (average-day component x k)',
     lambda x, s, t0, r: scale_seasonal(x, s)),
    ('seasonality_down_all', 'seasonality', 'seasonality', 'global', (0.75, 0.5, 0.25), 'factor',
     'a weaker typical daily pattern (average-day component x k)',
     lambda x, s, t0, r: scale_seasonal(x, s)),
    # --- noise
    ('noise_white_all', 'noise', 'noise', 'global', (0.25, 0.5, 1.0), 'x SD', 'added white noise on every sensor',
     lambda x, s, t0, r: add_noise(x, s, r)),
]
PROBE = {p[0]: dict(zip(('name', 'property', 'family', 'scope', 'strengths', 'unit', 'text', 'fn'), p)) for p in PROBES}
assert len(PROBE) == len(PROBES), 'duplicate probe name'

def make_edit(x, probe, s, t0, seed):
    y = x.astype(np.float64)                              # a copy
    probe['fn'](y, s, t0, np.random.default_rng(seed))
    return np.clip(y, LO, HI).astype(np.float32)

def _smooth_noise(r, n, sigma=4.0):                       # [n, T] smooth random patterns (Gaussian-filtered noise)
    k = np.exp(-0.5 * (np.arange(-12, 13) / sigma) ** 2)
    w = r.standard_normal((n, T + 24))
    L = T + 48                                            # full linear convolution length: no wrap-around
    full = np.fft.irfft(np.fft.rfft(w, L, axis=1) * np.fft.rfft(k, L)[None], L, axis=1)
    return full[:, 24:24 + T]

def _near(m, half=3):                                     # m [..., T] bool -> True within `half` steps of a True
    pad = [(0, 0)] * (m.ndim - 1) + [(half + 1, half)]
    c = np.cumsum(np.pad(m.astype(np.int32), pad), axis=-1)
    return (c[..., 2 * half + 1:] - c[..., :-(2 * half + 1)]) > 0

# ---- shams (v3) ----------------------------------------------------------------------------------------------------
# A sham is the control an edit has to beat: a change of about the same size that does NOT carry the tested property.
# The random-phase surrogate (below) is right for time-local properties and amplitude, but a tone, white noise or a
# shift has the same spectrum as its random-phase copy, so those probes get a sham without the property instead.
def hann_env(t0, half):
    u = (_t() - t0[:, None]) / half
    return np.where(np.abs(u) < 1, 0.5 * (1 + np.cos(np.pi * u)), 0.0)

def add_signed(x, d, signs):                              # d [n, T] in SD units, signs [n, C] (+1 / -1 per sensor)
    x += d[:, :, None] * (SD[None, :] * signs)[:, None, :]

def smooth_noise_sensors(x, s, r, width=9):               # independent smooth noise on every sensor (box filter)
    w = r.standard_normal((x.shape[0], T + width - 1, x.shape[2])).astype(np.float32)
    c = np.cumsum(np.pad(w, ((0, 0), (1, 0), (0, 0))), axis=1)
    x += s * SD[None, None, :] * (c[:, width:] - c[:, :-width]) / np.sqrt(width)

def shift_random_sensors(x, lag, r):                      # as many sensors as the big cluster, from the other clusters
    out = np.flatnonzero(~IN_BIG)
    for i in range(len(x)):
        pick_ = r.choice(out, min(int(IN_BIG.sum()), len(out)), replace=False)
        m = np.zeros(C, bool)
        m[pick_] = True
        shift_day(x[i:i + 1], lag, m)

REF_OFF = np.roll(REF, T // 2, axis=0)                    # the average day moved by 12 h: a pattern that is not typical
SHAM = {
    # name: (fn(x, s, t0, rng) -> changes x in place, energy matched per 'sensor' (and day) or per 'day', description)
    'level_up_all': (lambda x, s, t0, r: add_signed(x, s * ones(x), r.choice([-1.0, 1.0], (len(x), C))), 'sensor',
                     'same shift, random sign per sensor'),
    'level_down_all': (lambda x, s, t0, r: add_signed(x, -s * ones(x), r.choice([-1.0, 1.0], (len(x), C))), 'sensor',
                       'same shift, random sign per sensor'),
    'trend_up_all': (lambda x, s, t0, r: add_all(x, -s * ramp()), 'sensor', 'the falling trend'),
    'trend_down_all': (lambda x, s, t0, r: add_all(x, s * ramp()), 'sensor', 'the rising trend'),
    'frequency_tone_4cpd_all': (lambda x, s, t0, r: add_all(x, r.standard_normal((len(x), T))), 'sensor',
                                'white noise of the same energy'),
    'frequency_tone_24cpd_all': (lambda x, s, t0, r: add_all(x, r.standard_normal((len(x), T))), 'sensor',
                                 'white noise of the same energy'),
    'frequency_burst_24cpd_all': (lambda x, s, t0, r: add_all(x, hann_env(t0, 6) * r.standard_normal((len(x), T))),
                                  'sensor', 'a burst of white noise, same envelope and energy'),
    'phase_shift_later_all': (lambda x, s, t0, r: shift_day(x, -s), 'sensor', 'the day shifted earlier'),
    'phase_shift_earlier_all': (lambda x, s, t0, r: shift_day(x, s), 'sensor', 'the day shifted later'),
    'phase_shift_cluster_later': (lambda x, s, t0, r: shift_random_sensors(x, s, r), 'day',
                                  'random sensors of the other clusters shifted later'),
    'seasonality_up_all': (lambda x, s, t0, r: scale_seasonal(x, s, REF_OFF), 'sensor',
                           'a non-typical daily pattern scaled the same way'),
    'seasonality_down_all': (lambda x, s, t0, r: scale_seasonal(x, s, REF_OFF), 'sensor',
                             'a non-typical daily pattern scaled the same way'),
    'noise_white_all': (lambda x, s, t0, r: smooth_noise_sensors(x, s, r), 'sensor', 'smooth noise of the same energy'),
}
assert set(SHAM) <= set(PROBE), set(SHAM) - set(PROBE)

def _fit_energy(x, d, s, per='sensor'):
    # x [n, T, C] day, d [n, C, T] the edit's (clipped) change, s [n, C, T] the sham's change pattern. Returns the clipped
    # sham day with the energy of the edit per sensor and day (per='sensor') or per day (per='day'), measured AFTER
    # clipping: occupancy is near 0 at night, so clipping removes much more of a random-sign sham than of most edits.
    # The gain is raised (at most 4 rounds, at most x4) until the clipped sham changes as much as the edit did.
    ax = (2,) if per == 'sensor' else (1, 2)
    xt = x.transpose(0, 2, 1).astype(np.float64)
    e_d = (d ** 2).sum(ax, keepdims=True)
    g = np.sqrt(e_d / np.maximum((s ** 2).sum(ax, keepdims=True), 1e-30))
    g0 = g.copy()
    for _ in range(4):
        e_s = ((np.clip(xt + g * s, LO, HI) - xt) ** 2).sum(ax, keepdims=True)
        g = np.minimum(g * np.sqrt(e_d / np.maximum(e_s, 1e-30)), 4 * g0)
    return np.clip(xt + g * s, LO, HI).transpose(0, 2, 1).astype(np.float32)

def make_sham(x, y, seed, probe=None, strength=None, t0=None):
    r = np.random.default_rng(seed + 7919)
    d = (y.astype(np.float64) - x).transpose(0, 2, 1)                       # [n, C, T]
    if probe is not None and probe['name'] in SHAM:
        fn, per, _ = SHAM[probe['name']]
        z = x.astype(np.float64)                                            # a copy, unclipped
        fn(z, strength, t0, r)
        return _fit_energy(x, d, (z - x).transpose(0, 2, 1), per)
    # Default: for every sensor, a change with the same energy, on the same time steps and with the same frequency
    # content as the edit, but with random phases and no mean shift. The random phases are drawn once per day and
    # shared by all sensors, so a change that is coherent across the network gets a sham that is just as coherent.
    # A change that is almost only a constant shift gets smooth noise instead (also shared by the sensors of a day).
    m = np.abs(d) > np.maximum(1e-6, 1e-3 * np.abs(d).max(2, keepdims=True))
    X = np.fft.rfft(d, axis=2)
    P = np.abs(X) ** 2
    dc_only = (P[..., 1:].sum(2) < 1e-3 * np.maximum(P.sum(2), 1e-30)) & m.any(2)
    X[..., 0] = 0
    ph = np.exp(2j * np.pi * r.random((len(d), 1, X.shape[2])))            # one phase per day and frequency
    s = np.fft.irfft(np.abs(X) * ph, n=T, axis=2)
    del X, P
    if dc_only.any():
        s = np.where(dc_only[..., None], _smooth_noise(r, len(d))[:, None, :], s)
    local = m.mean(2) < 0.8                                                  # local edit: same time steps
    s = np.where(local[..., None], s * _near(m), s)
    s = np.where(m.any(2, keepdims=True), s, 0.0)
    return _fit_energy(x, d, s, 'sensor')

# picture of every probe on one day (strongest strength): mean occupancy of the edited sensors
HOURS = np.arange(T) / 6.0
k0 = int(np.flatnonzero(site.y_true[BASE['label']] == 0)[0])
x1 = site.x_raw[BASE['label'][[k0]]]
t01 = T0['label'][[k0]]
_rows = int(math.ceil(len(PROBE) / 6))
fig, axes = plt.subplots(_rows, 6, figsize=(20, 2.7 * _rows), constrained_layout=True)
for axp, (nm, p) in zip(axes.flat, PROBE.items()):
    y1 = make_edit(x1, p, p['strengths'][-1], t01, 0)
    ed = np.abs(y1 - x1)[0].max(0) > 0
    ed = ed if ed.any() else np.ones(C, bool)
    axp.plot(HOURS, x1[0][:, ed].mean(1), color='#9aa5b1', lw=1.2, label='original')
    axp.plot(HOURS, y1[0][:, ed].mean(1), color='#1f5fa8', lw=1.2, label='edited')
    if p['scope'] == 'local':
        axp.axvline(HOURS[t01[0]], color='#b23b2e', lw=0.8, ls='--')
    axp.set_title('{}\\nmean of {} sensors ({} {})'.format(nm, int(ed.sum()), p['strengths'][-1], p['unit']), fontsize=9)
    axp.tick_params(labelsize=7)
for axp in axes.flat[len(PROBE):]:
    axp.axis('off')
axes.flat[0].legend(fontsize=7, frameon=False)
axes.flat[0].set_xlabel('hour of the day', fontsize=8)
plt.show()
print(len(PROBE), 'probes x 3 strengths x (edit + sham), on', sum(len(v) for v in BASE.values()), 'days')'''

EXAMPLES_MD = '''## 8. Examples: the latent over the day, original vs edited
For the strongest response of each probe family, the plot uses the **MI-test** day (a day not used to find the
response) of the latent's group where the latent moved most. The top panel shows the mean occupancy of the edited
sensors and the bottom panel shows the latent's ReLU value before and after the edit; for local probes `t0` is dashed.'''

EXAMPLES = '''def group_mask(split, group):
    return GM[split][GROUPS.index(group)]

shown = PL[~PL.broad].drop_duplicates('families').head(SHOW_EXAMPLES)
for _, r in shown.iterrows():
    p = PROBE[r.top_probe]
    j = int(r.latent)
    key = 'loc' if p['scope'] == 'local' else 'glob'
    cand = np.flatnonzero(group_mask('check', r.top_group))
    resp = np.sign(r.top_eff) * arr('check', r.top_probe, 2, 'edit', key)[cand, j]
    i = int(cand[int(np.argmax(resp))])
    x0 = site.x_raw[BASE['check'][[i]]]
    t0 = T0['check'][[i]]
    y1 = make_edit(x0, p, p['strengths'][-1], t0, 1)
    f0, _ = encode(runner.acts(x0)); f1, _ = encode(runner.acts(y1))
    ed = np.abs(y1 - x0)[0].max(0) > 0
    ed = ed if ed.any() else np.ones(C, bool)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True, constrained_layout=True)
    a1.plot(HOURS, x0[0][:, ed].mean(1), color='#9aa5b1', label='original')
    a1.plot(HOURS, y1[0][:, ed].mean(1), color='#1f5fa8', label='edited')
    a1.set_ylabel('occupancy\\n(mean of {} sensors)'.format(int(ed.sum()))); a1.legend(frameon=False, fontsize=8)
    a2.plot(HOURS, f0[0, :, j].cpu().numpy(), color='#9aa5b1', label='latent, original')
    a2.plot(HOURS, f1[0, :, j].cpu().numpy(), color='#b23b2e', label='latent, edited')
    a2.set_ylabel('latent {}'.format(j)); a2.set_xlabel('hour of the day'); a2.legend(frameon=False, fontsize=8)
    if p['scope'] == 'local':
        for a in (a1, a2):
            a.axvline(HOURS[t0[0]], color='#444', ls='--', lw=0.8)
    a1.set_title('latent {}: {}\\n(MI-test day, sample {}, {})'.format(
        j, r.probe_label, BASE['check'][i], site.class_names[y_base['check'][i]]), loc='left', fontsize=9)
    plt.show()'''

# section 10: probe family -> (property prefixes, channels or None = any) of the STANDARD property set. Channels of the
# PEMS-SF analysis: occ_mean, occ_spread, cluster_0..3. Classic names (seasonal_dev, time_shift, ...) are kept too.
FAM_PROPS = '''# probe family -> (property prefixes, channels or None = any) of the STANDARD property set (classic names kept too);
# 'best' looks like 'seasonal_deviation[occ_mean,point]'. PEMS-SF channels: occ_mean, occ_spread, cluster_0..3.
DEV = ['seasonal_deviation', 'seasonal_dev']
FAM_PROPS = {'spike': (['spike', 'value', 'local_extremum', 'max_abs_slope', 'peak_to_peak', 'envelope'], None),
             'jam': (['value', 'level', 'local_extremum', 'envelope', 'amplitude'] + DEV, None),
             'step': (['level_shift', 'level', 'value', 'max_abs_slope', 'rate_of_change'] + DEV, None),
             'level': (['level', 'value'] + DEV, None),
             'trend': (['trend_slope', 'trend_strength', 'rate_of_change', 'slope', 'line_r2'], None),
             'amplitude': (['amplitude', 'peak_to_peak', 'envelope', 'seasonal_amplitude', 'seasonal_amp'], None),
             'outage': (['value', 'level', 'level_shift', 'local_extremum', 'max_abs_slope', 'volatility_change',
                         'amplitude'] + DEV, None),
             'frequency': (['band_power', 'dominant_frequency', 'dom_freq', 'spectral_centroid', 'spectral_entropy',
                            'spec_entropy', 'zero_crossing_rate'], None),
             'shift': (['phase_shift', 'time_shift', 'day_shift', 'phase'], None),
             'cluster_shift': (['phase_shift', 'lag_vs_mean'], ['cluster_{}'.format(BIG)]),
             'seasonality': (['seasonal_strength', 'seasonal_amplitude', 'seasonal_amp', 'periodicity', 'acf_peak']
                             + DEV, None),
             'noise': (['roughness', 'spectral_entropy', 'spec_entropy', 'permutation_entropy', 'autocorr_lag1'],
                       None)}
'''


def text_fixes():
    """(cell index, old, new) replacements in shared cells: UCI HAR wording -> PEMS-SF wording."""
    return [
        (5, "assert site.dataset == 'UCIHAR' and site.kind == 'time', 'this notebook handles UCI HAR time-token sites only'",
            "assert site.dataset == 'PEMS-SF' and site.kind == 'time', 'this notebook handles PEMS-SF time-token sites only'"),
        (10, 'the change of the mean over the window', 'the change of the mean over the day'),
        (12, 'Most latents are active in one activity only, so a response is measured **inside each activity** as well '
             'as over all\nwindows. Averaging over all six activities (the first version) diluted a response present '
             'in one class about 6 times.',
             'A latent may respond on some weekdays only (for example on working days but not at the weekend), so a '
             'response is\nmeasured **inside each day of the week** as well as over all days.'),
        (12, '`all`, or the activity whose windows carry the response.', '`all`, or the day of the week whose days carry the response.'),
        (12, "over the group's windows (50 per class on MI-train)", "over the group's days (up to `N_BASE_PER_CLASS` per weekday on MI-train)"),
        (12, 'Same group on MI-test (25 windows per class)', 'Same group on MI-test (up to `N_CHECK_PER_CLASS` days per weekday)'),
        (12, "Share of the group's windows where", "Share of the group's days where"),
        (14, 'roll + and roll -', 'trend up and trend down'),
        (15, "s += ', in every activity'", "s += ', on every day of the week'"),
        (15, "s += ', in {} windows'.format(' + '.join(cls))", "s += ', on {}'.format(' + '.join(cls))"),
        (15, "s += ', across activities'", "s += ', across weekdays'"),
    ]
