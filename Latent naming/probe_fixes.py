"""Fixes applied by make_probe_notebooks.py to every synthetic-probe notebook (v3).

Why (the v2 runs on Vanilla, TST and GTN UCI HAR found only sharp-transition and amplitude latents):

1. The random-phase sham cannot be beaten by probes whose property IS the spectrum: a tone with a random phase is the
   same tone, white noise with random phases is white noise, and a cadence / phase / periodicity change has the same
   frequencies as its random-phase copy. On GTN these edits and their shams changed the activations by exactly the same
   amount. v3 gives these probes (and level / trend) a sham of about the same size WITHOUT the tested property.
2. The double-centred SAE removes each sample's mean activation over its tokens. On GTN that part carries ~96% of the
   change made by a gravity tilt (level) and ~80% of a slow tilt (drift), so the SAE cannot see them. v3 adds
   section 6b: a small TopK dictionary trained on those per-sample means, probed with the same response rule.

Cells are addressed by their index in the template (sae-synthetic-probes-vanilla-uci-har-l2.ipynb).
"""

# ------------------------------------------------------------------------------------------------------------------
# RUN cell: settings of the window-level dictionary (inserted after SHOW_EXAMPLES)
RUN_EXTRA = '''W_SAE = {w_sae:<17}# section 6b: latents of the dictionary of sample means (whole-sample properties)
W_TOPK = 4                   # ... latents active per sample (TopK)
W_STEPS = 3000               # ... training steps
C6_PROBES = None             # section 6c: probes tested (None = all), e.g. ['frequency_tone_2hz_acc_x']
AUC_MIN = 0.65               # section 6c: a part "carries" a probe when edit vs sham is separable with AUC >= this
'''

# ------------------------------------------------------------------------------------------------------------------
# UCI HAR header: the sham bullet and a note on the two levels
UCI_SHAM_BULLET_OLD = ('3. Make a **sham** for every edit: a change of the same size, on the same channels and time '
                       'steps, with the same\n   frequency content but random phases and no consistent direction.')
UCI_SHAM_BULLET_NEW = ('3. Make a **sham** for every edit: a change of about the same size that does **not** carry '
                       'the property under test.\n   The sham depends on the property (section 3 lists them): for a '
                       'spike it is the same change with random phases,\n   for a tone it is noise of the same energy, '
                       'for a tilt it is the same angle in a random direction.')
TWO_LEVELS = '''
**Two levels (v3).** The centred SAE never sees each sample's mean activation over its tokens: the centring removes
it. Properties of the whole sample (a tilt of the device, the overall level) live mostly in that mean, so the token
SAE cannot label them. Section 6b trains a small dictionary on the per-sample means and applies the same test to it.
A latent label therefore says which level it comes from: **token** (how a time step differs from the rest of its
sample) or **sample** (the sample as a whole).
'''

# ------------------------------------------------------------------------------------------------------------------
# UCI HAR probes cell: periodicity() takes the harmonic mask as an argument (the sham moves energy between random bins)
UCI_PERIODICITY = [('def periodicity(x, s, up, rng_):', 'def periodicity(x, s, up, rng_, m=None):'),
                   ('    m = gait_bins(x)\n    rest = ~m', '    m = gait_bins(x) if m is None else m\n    rest = ~m')]

# replaces the template's make_sham (from "def make_sham(x, y, seed):" up to "# picture of every probe")
UCI_SHAMS = '''# ---- shams -----------------------------------------------------------------------------------------------------
# A sham is the control an edit has to beat: a change of about the same size that does NOT carry the tested property.
# - time-local properties (transitions, dropout) and amplitude: the edit's change with random phases (`surrogate`);
# - frequency, noise, cadence, phase, seasonality: a random-phase copy has the SAME spectrum as these edits (a tone
#   with a random phase is still that tone), so it cannot be beaten. They get a change without the property instead;
# - level / drift of gravity: the same tilt angle about a random tilt axis (a tilt, but no consistent direction);
# - trends in body_acc: the same ramp in the other direction.
# Unless marked otherwise, the sham's change is scaled to the energy of the edit's change in every window.

def _reflect(src_):
    src_ = np.where(src_ < 0, -src_, src_)
    return np.where(src_ > T - 1, 2 * (T - 1) - src_, src_)

def hann_env(t0, half):
    u = (_t() - t0[:, None]) / half
    return np.where(np.abs(u) < 1, 0.5 * (1 + np.cos(np.pi * u)), 0.0)

def tilt_random(x, ang, r):
    # gravity (total_acc - body_acc) rotated by ang ([n, 1] or [n, T] radians) about a random axis perpendicular to
    # the window's mean gravity: a tilt of the same angle as the edit, in a random direction
    g = x[:, :, A0_:A0_ + 3] - x[:, :, B0:B0 + 3]
    gm = g.mean(1)
    gm = gm / (np.linalg.norm(gm, axis=1, keepdims=True) + 1e-12)
    v = r.standard_normal(gm.shape)
    k = v - (v * gm).sum(1, keepdims=True) * gm
    k = (k / (np.linalg.norm(k, axis=1, keepdims=True) + 1e-12))[:, None, :]
    c, s_ = np.cos(ang)[..., None], np.sin(ang)[..., None]
    g_new = g * c + np.cross(k, g) * s_ + k * (k * g).sum(2, keepdims=True) * (1 - c)   # Rodrigues
    x[:, :, A0_:A0_ + 3] = x[:, :, B0:B0 + 3] + g_new

def shift_motion(x, lags):                                # body motion and rotation of window i delayed by lags[i]
    t = np.arange(T)
    for i, lag in enumerate(lags):
        src_ = _reflect(t - int(lag))
        for ax in range(3):
            body_add(x[i:i + 1], ax, x[i:i + 1, src_, B0 + ax] - x[i:i + 1, :, B0 + ax])
            gyro_add(x[i:i + 1], ax, x[i:i + 1, src_, G0 + ax] - x[i:i + 1, :, G0 + ax])

def shift_all(x, lag):                                    # every channel delayed by lag: no lag between gyro and acc
    x[:] = x[:, _reflect(np.arange(T) - int(lag))]

def random_bins(x, r):
    # as many rfft bins as the gait harmonics of each window, drawn at random among the other bins (DC excluded)
    g = gait_bins(x)
    out = np.zeros_like(g)
    for i in range(len(g)):
        cand = np.flatnonzero(~g[i])
        cand = cand[cand > 0]
        out[i, r.choice(cand, min(int(g[i].sum()), len(cand)), replace=False)] = True
    return out

_tilt_level = lambda x, s, t0, r: tilt_random(x, np.full((len(x), 1), s * deg), r)
SHAM = {
    # name: (fn(x, s, t0, rng) -> changes x in place, scale to the edit's energy?, short description)
    'level_gravity_roll_plus': (_tilt_level, True, 'same tilt angle, random direction'),
    'level_gravity_roll_minus': (_tilt_level, True, 'same tilt angle, random direction'),
    'level_gravity_pitch_plus': (_tilt_level, True, 'same tilt angle, random direction'),
    'level_gravity_pitch_minus': (_tilt_level, True, 'same tilt angle, random direction'),
    'trend_gravity_pitch': (lambda x, s, t0, r: tilt_random(x, np.broadcast_to(s * deg * (ramp() + 0.5), (len(x), T)), r),
                            True, 'same slow tilt, random direction'),
    'trend_up_acc_x': (lambda x, s, t0, r: body_add(x, 0, -s * sd[0] * ramp()), True, 'the falling trend'),
    'trend_down_acc_x': (lambda x, s, t0, r: body_add(x, 0, s * sd[0] * ramp()), True, 'the rising trend'),
    'frequency_tone_2hz_acc_x': (lambda x, s, t0, r: body_add(x, 0, r.standard_normal((len(x), T))), True,
                                 'white noise of the same energy'),
    'frequency_tone_8hz_acc_x': (lambda x, s, t0, r: body_add(x, 0, r.standard_normal((len(x), T))), True,
                                 'white noise of the same energy'),
    'frequency_burst_5hz_acc_x': (lambda x, s, t0, r: body_add(x, 0, hann_env(t0, 12) * r.standard_normal((len(x), T))),
                                  True, 'a burst of white noise, same envelope and energy'),
    'frequency_down_motion': (lambda x, s, t0, r: shift_motion(x, r.choice([-1, 1], len(x)) * r.integers(4, 13, len(x))),
                              True, 'the motion shifted 4-12 steps (same cadence), same energy'),
    'phase_shift_gyro_lag': (lambda x, s, t0, r: shift_all(x, s), False,
                             'every channel shifted by the same lag (gyro-acc lag unchanged)'),
    'phase_shift_gyro_lead': (lambda x, s, t0, r: shift_all(x, -s), False,
                              'every channel shifted by the same lead (gyro-acc lag unchanged)'),
    'seasonality_up_motion': (lambda x, s, t0, r: periodicity(x, s, True, r, random_bins(x, r)), True,
                              'the same share of energy moved into random non-gait bins'),
    'seasonality_down_motion': (lambda x, s, t0, r: periodicity(x, s, False, r, random_bins(x, r)), True,
                                'the same share of energy moved out of random non-gait bins'),
    'noise_white_body_acc': (lambda x, s, t0, r: [body_add(x, ax, sd[ax] * _smooth_noise(r, (len(x), T)))
                                                  for ax in range(3)], True, 'smooth noise of the same energy'),
}
assert set(SHAM) <= set(PROBE), set(SHAM) - set(PROBE)

def _matched(x, z, y):
    # z rescaled so that its change from x has the energy of the edit's change (y - x), window by window
    d, e = y - x, z - x
    g = np.sqrt((d ** 2).sum((1, 2)) / np.maximum((e ** 2).sum((1, 2)), 1e-30))
    return x + g[:, None, None] * e

def make_sham(x, y, seed, probe=None, s=None, t0=None):
    r = np.random.default_rng(seed + 7919)
    if probe is not None and probe['name'] in SHAM:
        fn, match, _ = SHAM[probe['name']]
        x64 = x.astype(np.float64)
        z = x64.copy()
        fn(z, s, t0, r)
        return (_matched(x64, z, y.astype(np.float64)) if match else z).astype(np.float32)
    # default: on every edited channel, a surrogate of the edit's change (same size, time steps and frequency content;
    # random phases; no mean shift). Body changes are added to total_acc as well, and the gravity part of a total_acc
    # change gets its own surrogate.
    d = (y - x).astype(np.float64)
    z = x.astype(np.float64).copy()
    noise_like = lambda dd: surrogate(dd, r)
    for ax in range(3):
        nb = noise_like(d[:, :, B0 + ax])
        z[:, :, B0 + ax] += nb
        z[:, :, A0_ + ax] += nb + noise_like(d[:, :, A0_ + ax] - d[:, :, B0 + ax])
        z[:, :, G0 + ax] += noise_like(d[:, :, G0 + ax])
    return z.astype(np.float32)

print('shams:', len(SHAM), 'probes have a property-specific sham; the others use the random-phase surrogate')

'''

UCI_SHAM_TABLE = '''

**Shams (v3).** Each edit is compared with a sham of about the same size that does not carry the tested property:

| Probes | Sham |
|---|---|
| sharp transitions, `amplitude_*` | the edit's change with random phases (same size, time steps and frequencies; no consistent timing or direction) |
| `level_gravity_*`, `trend_gravity_pitch` | the same tilt angle about a random tilt axis (a tilt, but in no consistent direction) |
| `trend_up_acc_x` / `trend_down_acc_x` | the same ramp in the other direction |
| `frequency_tone_*` | white noise of the same energy in body_acc_x |
| `frequency_burst_5hz_acc_x` | a burst of white noise with the same envelope and energy |
| `frequency_down_motion` | the motion shifted by 4-12 steps (same cadence), same energy |
| `phase_shift_gyro_*` | every channel shifted by the same lag, so the lag between gyro and acceleration does not change |
| `seasonality_*` | the same share of energy moved into / out of random non-gait frequency bins |
| `noise_white_body_acc` | smooth noise of the same energy (rough vs smooth) |

The random-phase sham of v2 has the same spectrum as a tone, white noise or a cadence change, so those probes could
never beat it.'''

# ------------------------------------------------------------------------------------------------------------------
# section 4 (model run): keep each sample's mean activation over its tokens; pass the probe to make_sham
CELL11 = [
    ('@torch.no_grad()\ndef base_pass(split):', 'WM0 = {}                                                 # split -> '
     '[n, d] mean activation over the tokens (section 6b)\n\n@torch.no_grad()\ndef base_pass(split):'),
    ('    acts = runner.acts(x)\n    A, ve = [], []', '    acts = runner.acts(x)\n    WM0[split] = acts.mean(1).astype(np.float32)\n    A, ve = [], []'),
    ('    return dict(loc=torch.cat(loc), far=torch.cat(far), glob=torch.cat(glob_), ve=_ve(ve), flips=flips)',
     '    return dict(loc=torch.cat(loc), far=torch.cat(far), glob=torch.cat(glob_), ve=_ve(ve), flips=flips,\n'
     '                wm=torch.from_numpy(acts.mean(1).astype(np.float32)))'),
    ("condition(split, make_sham(x0, y, seed), A0s, T0[split], pred0)",
     "condition(split, make_sham(x0, y, seed, p, s, T0[split]), A0s, T0[split], pred0)"),
]

# ------------------------------------------------------------------------------------------------------------------
# section 5: the response rule as a function, so section 6b applies the very same rule to the sample-level dictionary
CELL13_OLD_START, CELL13_OLD_END = 'rows = []\nfor nm, p in PROBE.items():', 'EFF = pd.DataFrame(rows)\n'
CELL13_NEW = '''def response_table(key_of, scale_, n_lat, local=True):
    # one row per latent and probe: effect, z, sham, dose, MI-test check, rate, locality; `responds` = rule passes
    rows = []
    for nm, p in PROBE.items():
        key = key_of(p)
        eff1, eff2 = (gstats('label', nm, k, key)[0] / scale_ for k in (0, 1))
        D3, Z3, H3 = gstats('label', nm, 2, key)
        Dc, Zc, _ = gstats('check', nm, 2, key)
        eff3, sham_eff, effc = D3 / scale_, H3 / scale_, Dc / scale_
        sgn = np.sign(eff3)
        dose = ((np.sign(eff1) == sgn) & (np.sign(eff2) == sgn) & (sgn * eff2 >= 0.8 * sgn * eff1)
                & (sgn * eff3 >= 0.8 * sgn * eff2))
        passes = ((np.abs(eff3) >= EFF_MIN) & (np.abs(Z3) >= Z_MIN) & (np.abs(eff3) >= 2 * np.abs(sham_eff)) & dose
                  & (np.sign(Dc) == sgn) & (np.abs(Zc) >= Z_CHECK))                       # [G, L]
        e3, h3 = arr('label', nm, 2, 'edit', key), arr('label', nm, 2, 'sham', key)
        rate = np.stack([((sgn[g] * e3[m] >= EFF_MIN * scale_).mean(0) - (sgn[g] * h3[m] >= EFF_MIN * scale_).mean(0))
                         for g, m in enumerate(GM['label'])])
        if local and p['scope'] == 'local':
            F3 = gstats('label', nm, 2, 'far')[0]
            local_ratio = np.abs(D3) / (np.abs(F3) + 0.02 * scale_)
        else:
            local_ratio = np.full(D3.shape, np.nan)
        pick = np.where(passes.any(0), np.argmax(np.where(passes, np.abs(eff3), -1), 0), np.argmax(np.abs(Z3), 0))
        for j in range(n_lat):
            g = int(pick[j])
            rows.append(dict(latent=j, probe=nm, property=p['property'], family=p['family'], scope=p['scope'],
                             group=GROUPS[g], eff=eff3[g, j], eff_1=eff1[g, j], eff_2=eff2[g, j], z=Z3[g, j],
                             z_check=Zc[g, j], eff_check=effc[g, j], sham_eff=sham_eff[g, j], dose=bool(dose[g, j]),
                             rate=rate[g, j], local_ratio=local_ratio[g, j], responds=bool(passes[g, j]),
                             groups_passing=' + '.join(GROUPS[q] for q in np.flatnonzero(passes[:, j]))))
    return pd.DataFrame(rows)

EFF = response_table(lambda p: 'loc' if p['scope'] == 'local' else 'glob', scale, L)
'''

# ------------------------------------------------------------------------------------------------------------------
# section 6b: sample-level dictionary (inserted after section 6)
WINDOW_MD = '''## 6b. Sample-level latents: what the centring removes
The centred SAE encodes `x - mean over the tokens of the sample` (and a fixed per-position offset). The removed part,
each sample's **mean activation over its tokens**, is where the model keeps properties of the sample as a whole. A
probe that changes mostly that part (in the v2 runs, ~96% of the change made by a device tilt on GTN) cannot move a
token latent.

This section trains a small **TopK dictionary** (`W_SAE` latents, `W_TOPK` active per sample) on the per-sample means
of every MI-train sample in the capture file, checks it on the MI-test samples, and then applies **exactly the section-5
rule** to it: each probe's change of a sample-level latent against the same shams, the same dose, z and MI-test checks.

| Output | Contents |
|---|---|
| `window_sae.pt` | the sample-level dictionary (weights, input mean and scale) |
| `window_probe_effects.csv.gz` | every sample-level latent x probe, same columns as `probe_effects.csv.gz` |
| `window_probe_labels.csv` | one row per sample-level latent that responds, with the class where it is most active |

The "by level" table puts both levels side by side: how many token latents and how many sample latents respond to each
probe. The plots of sections 7-9 show **token latents only**; the same three plots for the **sample-level latents** follow
here: latents x probes (row label: latent and the class where it is most active), examples (the edited signal and the
latent's value on that sample at each strength and for the sham), and dose-response.'''

WINDOW_CODE = '''W_SAE = globals().get('W_SAE', 32 if site.dataset == 'PEMS-SF' else 64)  # RUN-cell settings; defaults if the
W_TOPK = globals().get('W_TOPK', 4)                                        # RUN cell is older
W_STEPS = globals().get('W_STEPS', 3000)

# ---- the per-sample means of all captured samples ----------------------------------------------------------------
def sample_means(idx):
    return np.concatenate([site.load_acts(idx[s0:s0 + 256]).astype(np.float32).mean(1)
                           for s0 in range(0, len(idx), 256)])

ID_TR, ID_TE = np.flatnonzero(site.mi_split == 0), np.flatnonzero(site.mi_split == 1)
WM_TR, WM_TE = sample_means(ID_TR), sample_means(ID_TE)
W_MU = WM_TR.mean(0)
W_SCALE = float(np.sqrt(((WM_TR - W_MU) ** 2).sum(1).mean()))
_W_MU_T = torch.as_tensor(W_MU, device=DEV)

class TopKSAE(torch.nn.Module):
    def __init__(self, d, m, k):
        super().__init__()
        W = torch.randn(m, d)
        W = W / W.norm(dim=1, keepdim=True)
        self.W_dec = torch.nn.Parameter(W.clone())
        self.W_enc = torch.nn.Parameter(W.t().clone())
        self.b_enc = torch.nn.Parameter(torch.zeros(m))
        self.b_dec = torch.nn.Parameter(torch.zeros(d))
        self.k = k

    def encode(self, x):
        pre = torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        v, i = pre.topk(self.k, dim=1)
        return torch.zeros_like(pre).scatter(1, i, v)

    def forward(self, x):
        f = self.encode(x)
        return f, f @ self.W_dec + self.b_dec

torch.manual_seed(SEED)
Xw = torch.as_tensor((WM_TR - W_MU) / W_SCALE, device=DEV)
Xv = torch.as_tensor((WM_TE - W_MU) / W_SCALE, device=DEV)
wsae = TopKSAE(Xw.shape[1], W_SAE, W_TOPK).to(DEV)
opt = torch.optim.Adam(wsae.parameters(), lr=1e-3)
for it in range(W_STEPS):
    b = Xw[torch.randint(0, len(Xw), (min(256, len(Xw)),), device=DEV)]
    f, xh = wsae(b)
    loss = ((xh - b) ** 2).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        wsae.W_dec /= wsae.W_dec.norm(dim=1, keepdim=True)
        if it in (W_STEPS // 4, W_STEPS // 2):             # restart dead latents on the worst-reconstructed samples
            f_all, xh_all = wsae(Xw)
            dead = torch.nonzero((f_all > 0).sum(0) == 0).flatten()
            if len(dead):
                err = xh_all - Xw
                worst = err.pow(2).sum(1).topk(min(len(dead), len(Xw))).indices
                v = -err[worst] / err[worst].norm(dim=1, keepdim=True).clamp_min(1e-8)
                wsae.W_dec[dead[:len(v)]] = v
                wsae.W_enc[:, dead[:len(v)]] = v.t()
                wsae.b_enc[dead[:len(v)]] = 0

@torch.no_grad()
def wencode(wm):                                          # [n, d] sample means -> [n, W_SAE] latent values (numpy)
    x = (torch.as_tensor(np.asarray(wm, dtype=np.float32), device=DEV) - _W_MU_T) / W_SCALE
    return wsae.encode(x).cpu().numpy()

@torch.no_grad()
def wve(X):
    xh = wsae(X)[1]
    return float(1 - ((xh - X) ** 2).sum() / (X ** 2).sum())

FW_TR = wencode(WM_TR)
alive_w = (FW_TR > 0).any(0)
scale_w = np.array([np.percentile(c[c > 0], 99) if (c > 0).any() else np.nan for c in FW_TR.T])
scale_w = np.where(np.isfinite(scale_w), scale_w, np.nanmedian(scale_w))
print('sample-level dictionary: {} latents (TopK {}), alive {} | variance explained of the sample means: MI-train {:.3f}, '
      'MI-test {:.3f}'.format(W_SAE, W_TOPK, int(alive_w.sum()), wve(Xw), wve(Xv)))
torch.save(dict(state=wsae.state_dict(), mu=W_MU, scale=W_SCALE, k=W_TOPK), os.path.join(OUT, 'window_sae.pt'))

# ---- the probes, read at the sample level --------------------------------------------------------------------------
WF0 = {s: wencode(WM0[s]) for s in BASE}
for (split, nm, k, kind), v in RES.items():
    v['win'] = torch.from_numpy(wencode(v['wm'].numpy()) - WF0[split])

EFF_W = response_table(lambda p: 'win', scale_w, W_SAE, local=False)
EFF_W = EFF_W[alive_w[EFF_W.latent.values]]
EFF_W.to_csv(os.path.join(OUT, 'window_probe_effects.csv.gz'), index=False, compression='gzip')
R_W = EFF_W[EFF_W.responds]

# class where each sample-level latent is most active (mean value per class, MI-train)
y_tr = site.y_true[ID_TR]
cls_mean = np.stack([FW_TR[y_tr == k].mean(0) for k in range(K)])          # [K, W_SAE]
most_active = [site.class_names[int(np.argmax(cls_mean[:, j]))] for j in range(W_SAE)]
cls_share = cls_mean.max(0) / np.maximum(cls_mean.sum(0), 1e-12)

def describe_w(r):
    p = PROBE[r.probe]
    s = '[{}] {} {}'.format(p['property'], 'rises with' if r.eff > 0 else 'drops with', p['text'])
    cls = [g for g in r.groups_passing.split(' + ') if g and g != 'all']
    if len(cls) == K:
        s += ', in every class'
    elif cls:
        s += ', in {}'.format(' + '.join(cls))
    return s

lab_w = []
for j, g in R_W.groupby('latent'):
    g = g.reindex(g.eff.abs().sort_values(ascending=False).index)
    fam = g.drop_duplicates('family')
    label = describe_w(fam.iloc[0])
    if len(fam) > 1 and abs(fam.iloc[1].eff) >= 0.5 * abs(fam.iloc[0].eff):
        label += '; also ' + describe_w(fam.iloc[1])
    lab_w.append(dict(latent=j, probe_label=('broad: ' if len(fam) >= 5 else '') + label, n_families=len(fam),
                      properties=', '.join(dict.fromkeys(fam.property)), families=', '.join(fam.family),
                      top_probe=fam.iloc[0].probe, top_group=fam.iloc[0].group, top_eff=fam.iloc[0].eff,
                      top_z=fam.iloc[0].z, top_z_check=fam.iloc[0].z_check, most_active_in=most_active[j],
                      class_share=cls_share[j], broad=len(fam) >= 5))
PL_W = (pd.DataFrame(lab_w).sort_values('top_eff', key=np.abs, ascending=False) if lab_w else
        pd.DataFrame(columns=['latent', 'probe_label', 'n_families', 'properties', 'families', 'top_probe', 'top_group',
                              'top_eff', 'top_z', 'top_z_check', 'most_active_in', 'class_share', 'broad']))
PL_W.to_csv(os.path.join(OUT, 'window_probe_labels.csv'), index=False)
print('sample-level latents with a confirmed response: {} / {} alive'.format(R_W.latent.nunique(), int(alive_w.sum())))
display(PL_W.head(40))

# both levels side by side
both = pd.DataFrame({'token_latents': R.groupby('probe').latent.nunique(),
                     'sample_latents': R_W.groupby('probe').latent.nunique()}).reindex(list(PROBE)).fillna(0).astype(int)
both.insert(0, 'property', [PROBE[nm]['property'] for nm in both.index])
print('latents that respond to each probe, by level (token: centred SAE; sample: section 6b):')
display(both)
fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
xs_ = np.arange(len(both))
ax.bar(xs_ - 0.2, both.token_latents, 0.4, color='#1f5fa8', label='token level (centred SAE)')
ax.bar(xs_ + 0.2, both.sample_latents, 0.4, color='#e07b2a', label='sample level (6b)')
ax.set_xticks(xs_); ax.set_xticklabels(both.index, rotation=40, ha='right', fontsize=8)
ax.set_ylabel('latents (confirmed on MI-test)'); ax.legend(frameon=False)
ax.set_title('Which level responds to each probe', loc='left'); plt.show()

# ---- the same plots as sections 7-9, for the sample-level latents -------------------------------------------------
if len(PL_W):
    # (a) latents x probes (as section 7). Row label: latent (class where it is most active); * = broad
    topw = PL_W.latent.astype(int).tolist()[:60]
    sub = EFF_W[EFF_W.latent.isin(topw)]
    M = sub.pivot(index='latent', columns='probe', values='eff').loc[topw, list(PROBE)]
    ok = sub.pivot(index='latent', columns='probe', values='responds').loc[topw, list(PROBE)]
    Mv = np.where(ok.values.astype(bool), M.values, np.nan)
    lim = np.nanpercentile(np.abs(Mv), 95) if np.isfinite(Mv).any() else 1
    broad_w = dict(zip(PL_W.latent.astype(int), PL_W.broad.astype(bool)))
    fig, ax = plt.subplots(figsize=(12, max(3, 0.3 * len(topw))), constrained_layout=True)
    im = ax.imshow(Mv, cmap='RdBu', vmin=-lim, vmax=lim, aspect='auto')
    ax.set_xticks(range(len(PROBE))); ax.set_xticklabels(list(PROBE), rotation=50, ha='right', fontsize=8)
    ax.set_yticks(range(len(topw)))
    ax.set_yticklabels(['{}{} ({})'.format(j, '*' if broad_w[j] else '', most_active[j]) for j in topw], fontsize=7)
    ax.set_ylabel('sample-level latent (most active in)')
    fig.colorbar(im, ax=ax, label="eff (share of the latent's typical active value)")
    ax.set_title('Sample-level latents x probes (* = broad)', loc='left'); plt.show()

    # (b) examples (as section 8): the strongest response of each probe family, on the MI-test sample of the latent's
    # group where the latent moved most. Left: the edited signal; right: the latent's value on that sample.
    gm_ = lambda split, group: GM[split][GROUPS.index(group)]
    for _, r in PL_W.drop_duplicates('families').head(SHOW_EXAMPLES).iterrows():
        p, j = PROBE[r.top_probe], int(r.latent)
        cand = np.flatnonzero(gm_('check', r.top_group))
        resp = np.sign(r.top_eff) * arr('check', r.top_probe, 2, 'edit', 'win')[cand, j]
        i = int(cand[int(np.argmax(resp))])
        x0 = site.x_raw[BASE['check'][[i]]]
        t0 = T0['check'][[i]]
        y1 = make_edit(x0, p, p['strengths'][-1], t0, 1)
        ed = np.abs(y1 - x0)[0].max(0) > 0
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 3.2), gridspec_kw=dict(width_ratios=[2.2, 1]),
                                     constrained_layout=True)
        if site.C > 12:                                   # many channels: mean of the edited ones
            ed = ed if ed.any() else np.ones(site.C, bool)
            a1.plot(x0[0][:, ed].mean(1), color='#9aa5b1', label='original')
            a1.plot(y1[0][:, ed].mean(1), color='#1f5fa8', label='edited')
            a1.set_ylabel('mean of {} edited channels'.format(int(ed.sum())))
        else:
            ch = int(np.argmax(np.abs(y1 - x0)[0].sum(0)))
            a1.plot(x0[0, :, ch], color='#9aa5b1', label='original')
            a1.plot(y1[0, :, ch], color='#1f5fa8', label='edited')
            a1.set_ylabel(site.channel_names[ch])
        if p['scope'] == 'local':
            a1.axvline(t0[0], color='#444', ls='--', lw=0.8)
        a1.set_xlabel('time step'); a1.legend(frameon=False, fontsize=8)
        v0 = WF0['check'][i, j]
        vals = [v0] + [v0 + arr('check', r.top_probe, k, 'edit', 'win')[i, j] for k in range(3)] \\
               + [v0 + arr('check', r.top_probe, 2, 'sham', 'win')[i, j]]
        names_ = ['original'] + ['edit {}'.format(s) for s in p['strengths']] + ['sham {}'.format(p['strengths'][-1])]
        a2.bar(range(len(vals)), vals, color=['#9aa5b1', '#9ec5e8', '#5b9bd5', '#1f5fa8', '#e07b2a'])
        a2.set_xticks(range(len(vals))); a2.set_xticklabels(names_, rotation=30, ha='right', fontsize=8)
        a2.set_ylabel('sample latent {}'.format(j))
        a1.set_title('sample latent {} (most active in {}): {}\\n(MI-test sample {}, {})'.format(
            j, most_active[j], r.probe_label, BASE['check'][i], site.class_names[y_base['check'][i]]),
            loc='left', fontsize=9)
        plt.show()

    # (c) dose-response (as section 9): the sample-level latent with the largest confirmed |eff| for each probe.
    # Solid = edit, dashed = sham; blue = MI-train, orange = MI-test
    probes_w = [nm for nm in PROBE if (R_W.probe == nm).any()]
    cols = 6
    fig, axes = plt.subplots(int(math.ceil(len(probes_w) / cols)), cols,
                             figsize=(3.2 * cols, 2.6 * math.ceil(len(probes_w) / cols)), constrained_layout=True,
                             squeeze=False)
    for axp, nm in zip(axes.flat, probes_w):
        p = PROBE[nm]
        rr = R_W[R_W.probe == nm].iloc[np.argmax(np.abs(R_W[R_W.probe == nm].eff.values))]
        j = int(rr.latent)
        for split, colr in (('label', '#1f5fa8'), ('check', '#e07b2a')):
            m = gm_(split, rr.group)
            e = [arr(split, nm, k, 'edit', 'win')[m, j].mean() / scale_w[j] for k in range(3)]
            h = [arr(split, nm, k, 'sham', 'win')[m, j].mean() / scale_w[j] for k in range(3)]
            axp.plot(p['strengths'], e, 'o-', color=colr, lw=1.5)
            axp.plot(p['strengths'], h, 'o--', color=colr, lw=0.8, alpha=0.6)
        axp.axhline(0, color='#999', lw=0.6)
        axp.set_title('{} -> sample latent {}\\n({})'.format(nm, j, rr.group), fontsize=9)
        axp.set_xlabel(p['unit'], fontsize=8); axp.tick_params(labelsize=7)
    for axp in axes.flat[len(probes_w):]:
        axp.axis('off')
    plt.show()
'''


# ------------------------------------------------------------------------------------------------------------------
# section 6c: where does each probe's information live, and does the decision go through it? (inserted after 6b)
WHERE_MD = '''## 6c. Where the information lives: model, SAE or SAE error?
"The model uses a property but no latent responds to it" has three explanations: the information is not at this
site (another layer or tower), it is here but the SAE does not keep it (it sits in the SAE's **error**), or the SAE
keeps it but spread over many latents (none passes the section-5 rule alone). This section separates them.

The layer's activation is split exactly into three parts that add up to it:
**sample** (the per-sample mean the centring removes, section 6b) + **sae** (the token SAE's reconstruction) +
**error** (what the token SAE does not reconstruct). For every probe at its strongest strength:

1. **Is it encoded here, and in which part?** A linear classifier learns to tell the edit's change from the sham's
   change in each part (MI-train samples) and is scored on the MI-test samples (AUC; 0.5 = chance). `all` uses the
   whole activation.
2. **Does the decision go through here, and through which part?** The specific effect on the logits is
   `mean |logit change| of the edit - the same for the sham` (z over samples). Each part, or the whole activation,
   is then reset to its value on the unedited sample inside the model, and the share of the specific effect that
   disappears is reported (`through_*`). A share near 1 means the effect goes through that part; `through_site` near 0
   means it reaches the output another way (another tower, or a path that skips this layer).

| `reading` | Meaning |
|---|---|
| not used for the decision | the edit changes the logits no more than its sham |
| used, mostly not through this site | resetting the whole activation here leaves most of the effect: look at another layer or tower |
| used, through the SAE error | **the SAE misses it**: the effect goes through what the SAE does not reconstruct |
| used, through the token SAE (spread) | the SAE keeps it, but no single latent passes the rule: look at latent groups |
| used, through the token SAE latents found | consistent with the section-5 labels |
| used, through the sample mean | the 6b level; see the 6b labels |

Output: `where_info_lives.csv`.'''

WHERE_CODE = '''C6_PROBES = globals().get('C6_PROBES')                   # RUN-cell settings; defaults if the RUN cell is older
AUC_MIN = globals().get('AUC_MIN', 0.65)
CLS_ = site.cls_position is not None and site.kind != 'channel'
D_IN = W_dec.shape[1]
PARTS = ('sample', 'sae', 'error')

@torch.no_grad()
def split_parts(acts):
    # acts [n, T, d] torch (CLS dropped) -> sample part, token SAE reconstruction, SAE error: they add up to acts
    xc = an.sw.center(acts)
    f = torch.relu((xc.reshape(-1, D_IN) * SCALE) @ W_enc + b_enc)
    rec = ((f @ W_dec + b_dec) / SCALE).view_as(acts)
    return acts - xc, rec, xc - rec

def parts_np(x):                                          # raw samples -> {part: [n, T, d] float32 numpy}
    acts, out = runner.acts(x), {q: [] for q in PARTS}
    for s0 in range(0, len(x), 64):
        for q, v in zip(PARTS, split_parts(torch.as_tensor(acts[s0:s0 + 64], device=DEV))):
            out[q].append(v.cpu().numpy())
    return {q: np.concatenate(v) for q, v in out.items()}

def patched_logits(x_new, base, part):
    # logits of x_new with one part ('all' = the whole activation) reset, inside the model, to its value on the
    # unedited sample
    out, B = [], runner.batch
    for s0 in range(0, len(x_new), B):
        keep = {q: torch.as_tensor(base[q][s0:s0 + B], device=DEV) for q in PARTS}
        def fn(a, keep=keep):
            body = a[:, 1:] if CLS_ else a
            if part == 'all':
                new = keep['sample'] + keep['sae'] + keep['error']
            else:
                P = dict(zip(PARTS, split_parts(body.float())))
                P[part] = keep[part]
                new = P['sample'] + P['sae'] + P['error']
            new = new.to(a.dtype)
            return torch.cat([a[:, :1], new], 1) if CLS_ else new
        out.append(runner.logits(x_new[s0:s0 + B], replace_fn=fn))
    return np.concatenate(out)

def auc(pos, neg):
    r = pd.Series(np.concatenate([pos, neg])).rank().values
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def fit_auc(tr_e, tr_s, te_e, te_s, steps=300):
    # [n, m, k] change vectors (m rows per sample): logistic regression edit vs sham on MI-train samples; the score of
    # an MI-test sample is the mean logit of its rows -> AUC on MI-test
    Xtr = torch.as_tensor(np.concatenate([tr_e, tr_s]).reshape(-1, tr_e.shape[-1]), device=DEV)
    ytr = torch.cat([torch.ones(tr_e.shape[0] * tr_e.shape[1]), torch.zeros(tr_s.shape[0] * tr_s.shape[1])]).to(DEV)
    mu, sdv = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sdv
    w = torch.zeros(Xtr.shape[1], device=DEV, requires_grad=True)
    b = torch.zeros(1, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + b, ytr) + 1e-3 * (w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        score = lambda Z: (((torch.as_tensor(Z, device=DEV) - mu) / sdv) @ w + b).mean(1).cpu().numpy()
        return auc(score(te_e), score(te_s))

t6 = time.time()
BASE_PARTS = {sp: parts_np(site.x_raw[BASE[sp]]) for sp in BASE}
L0 = {sp: runner.logits(site.x_raw[BASE[sp]]) for sp in BASE}
_chk = patched_logits(site.x_raw[BASE['check'][:8]], {q: v[:8] for q, v in BASE_PARTS['check'].items()}, 'error')
print('splice check: resetting a part of an unedited sample to itself changes the logits by at most {:.1e}'.format(
    float(np.abs(_chk - L0['check'][:8]).max())))
n_tok = R.groupby('probe').latent.nunique()
n_smp = R_W.groupby('probe').latent.nunique()
rows6 = []
for nm in (list(PROBE) if C6_PROBES is None else list(C6_PROBES)):
    p = PROBE[nm]
    k = len(p['strengths']) - 1
    s = p['strengths'][k]
    D, dl = {}, {}
    for sp in BASE:
        x0 = site.x_raw[BASE[sp]]
        seed = SEED * 1000 + zlib.crc32('{}|{}|{}'.format(sp, nm, k).encode()) % 100000      # as in section 4
        y = make_edit(x0, p, s, T0[sp], seed)
        for kind, xk in (('edit', y), ('sham', make_sham(x0, y, seed, p, s, T0[sp]))):
            P = parts_np(xk)
            dd = dict(sample=(P['sample'] - BASE_PARTS[sp]['sample'])[:, :1],          # the same at every token
                      sae=(P['sae'] - BASE_PARTS[sp]['sae'])[:, ::4],
                      error=(P['error'] - BASE_PARTS[sp]['error'])[:, ::4])
            dd['all'] = dd['sample'] + dd['sae'] + dd['error']
            D[(sp, kind)] = dd
            dl[(sp, kind, 'none')] = np.abs(runner.logits(xk) - L0[sp]).mean(1)
            for q in ('all',) + PARTS:
                dl[(sp, kind, q)] = np.abs(patched_logits(xk, BASE_PARTS[sp], q) - L0[sp]).mean(1)
            del P
    A = {q: fit_auc(D[('label', 'edit')][q], D[('label', 'sham')][q], D[('check', 'edit')][q], D[('check', 'sham')][q])
         for q in ('all',) + PARTS}
    cat = lambda kind, q: np.concatenate([dl[(sp, kind, q)] for sp in BASE])
    spec = cat('edit', 'none') - cat('sham', 'none')                                        # per sample
    z = float(spec.mean() / (spec.std(ddof=1) / np.sqrt(len(spec)) + 1e-12))
    used = z >= 3
    thr = {q: float(1 - (cat('edit', q) - cat('sham', q)).mean() / spec.mean()) if used else np.nan
           for q in ('all',) + PARTS}
    nt, ns = int(n_tok.get(nm, 0)), int(n_smp.get(nm, 0))
    if not used:
        reading = 'not used for the decision' + (' (but encoded here)' if A['all'] >= AUC_MIN else '')
    elif thr['all'] < 0.5:
        reading = 'used, mostly not through this site'
    else:
        route = max(PARTS, key=lambda q: thr[q])
        reading = {'error': 'used, through the SAE error (the SAE misses it)',
                   'sae': ('used, through the token SAE latents found' if nt else
                           'used, through the token SAE (spread over latents)'),
                   'sample': 'used, through the sample mean' + (' (6b latents found)' if ns else ' (no 6b latent)')}[route]
    rows6.append(dict(probe=nm, property=p['property'], token_latents=nt, sample_latents=ns,
                      auc_all=A['all'], auc_sample=A['sample'], auc_sae=A['sae'], auc_error=A['error'],
                      dlogit_edit=float(cat('edit', 'none').mean()), dlogit_sham=float(cat('sham', 'none').mean()),
                      specific_z=z, through_site=thr['all'], through_sample=thr['sample'], through_sae=thr['sae'],
                      through_error=thr['error'], reading=reading))
    print('{:<32} done ({:.0f} s)'.format(nm, time.time() - t6))
WHERE = pd.DataFrame(rows6).set_index('probe')
WHERE.to_csv(os.path.join(OUT, 'where_info_lives.csv'))
display(WHERE.round(2))
print(WHERE.reading.value_counts().to_string())
'''


# ------------------------------------------------------------------------------------------------------------------
def _src(c):
    return ''.join(c['source'])


def _put(c, s):
    c['source'] = s.splitlines(keepends=True)


def _rep(s, old, new):
    assert s.count(old) == 1, (old[:80], s.count(old))
    return s.replace(old, new)


def _cell(kind, text):
    c = {'cell_type': kind, 'metadata': {}, 'source': []}
    if kind == 'code':
        c.update(outputs=[], execution_count=None)
    _put(c, text)
    return c


def apply(C, dataset):
    """Apply the v3 fixes to the template cells C (list, changed in place) after the dataset-specific cells are in.
    Indices are those of the template; section 6b is inserted last, so they stay valid until then."""
    RUN, PROBES_MD, PROBES, MODEL_RUN, RULE, LABELS = 2, 8, 9, 11, 13, 15
    if dataset == 'UCIHAR':
        _put(C[0], _rep(_src(C[0]), UCI_SHAM_BULLET_OLD, UCI_SHAM_BULLET_NEW))
        s = _src(C[0])
        i = s.index('\n**Kaggle inputs.**')
        _put(C[0], s[:i] + TWO_LEVELS + s[i:])
        _put(C[PROBES_MD], _src(C[PROBES_MD]) + UCI_SHAM_TABLE)
        s = _src(C[PROBES])
        for old, new in UCI_PERIODICITY:
            s = _rep(s, old, new)
        a, b = s.index('def make_sham(x, y, seed):'), s.index('# picture of every probe')
        assert s.count('def make_sham(') == 1
        _put(C[PROBES], s[:a] + UCI_SHAMS + s[b:])
    s = _src(C[RUN])
    w_sae = 64 if dataset == 'UCIHAR' else 32
    _put(C[RUN], _rep(s, 'SHOW_EXAMPLES = 4\n', 'SHOW_EXAMPLES = 4\n' + RUN_EXTRA.format(w_sae=w_sae)))
    s = _src(C[MODEL_RUN])
    for old, new in CELL11:
        s = _rep(s, old, new)
    _put(C[MODEL_RUN], s)
    s = _src(C[RULE])
    a, b = s.index(CELL13_OLD_START), s.index(CELL13_OLD_END) + len(CELL13_OLD_END)
    _put(C[RULE], s[:a] + CELL13_NEW + s[b:])
    C[LABELS + 1:LABELS + 1] = [_cell('markdown', WINDOW_MD), _cell('code', WINDOW_CODE),
                                _cell('markdown', WHERE_MD), _cell('code', WHERE_CODE)]
