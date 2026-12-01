"""
Checks of the centred-SAE path (sae.Config.center / pre_bias) on the fixtures of tests/make_fixture.py.

    python tests/test_centering.py --fx <fixture folder>      (the folder written by make_fixture.py --small)

Trains a small double-centred ReLU SAE (center='both', pre_bias=True) on the vanilla UCI HAR fixture, writes it next
to the fixture's own (uncentred) SAE, and checks:
  * training: the saved SAE is in the plain form (pre_bias folded) and carries the centring map
  * Step 1: SAE_CENTER picks the right SAE; the recomputed validation variance explained equals the training log
  * encoding: SAEWrap.pre on whole samples == the SAE applied to the centred rows of training (sae.ActivationData)
  * what centring removes: no decoder direction matches the planted sample-level latent (3) or the position-only
    latent (4), while the planted token-level latents 0 (rising acc_norm) and 2 (gyro spikes) are found
  * Steps 4-7 run on the centred SAE, and the latent that matches planted latent 2 gets a gyro_norm property
  * ablation: single and family ablation remove exactly the decoder contribution (fake linear read-out model)
  * bottom-up views: triggered averages (time tower and channel tower) and latent families run; the uncentred
    fixture SAE's latent 0 shows rising acc_norm after its peak
  * layer-0 decomposition still reproduces the pre-activations for a centring SAE
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path[:0] = [PKG, os.path.dirname(PKG), HERE]

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import sae  # noqa: E402
import sae_props as sp  # noqa: E402
import sae_analysis as sa  # noqa: E402
import sae_discover as sd  # noqa: E402
import make_fixture as mf  # noqa: E402

FAILED = []


def check(name, ok, detail=''):
    print('[{}] {} {}'.format('PASS' if ok else 'FAIL', name, detail), flush=True)
    if not ok:
        FAILED.append(name)


def train_centred(fx, steps):
    h5 = os.path.join(fx, 'input', 'capture', 'vanilla_UCIHAR.h5')
    out = os.path.join(fx, 'input', 'sae_vanilla_UCIHAR_layer2_centred', 'sae_out')
    cfg = sae.Config(data_path=h5, acts_key='middle', mi_split=0, drop_cls=True, val_frac=0.05, center='both',
                     pre_bias=True, expansion=4, l1_coeff=1.0, lr=1e-3, batch_size=1024, total_steps=steps,
                     log_every=100, eval_every=steps // 2, ckpt_every=steps // 2, device='cpu', out_dir=out)
    data = sae.load_data(cfg)
    model, final = sae.train(cfg, data, verbose=False)
    print('centred SAE: val var explained {:.3f} (full {:.3f}), L0 {:.1f}, near-duplicates {}'.format(
        final['val_var_explained'], final['val_var_explained_full'], final['val_l0'], final['near_duplicates']))
    return cfg, data, out


class FakeRunner:
    """A linear read-out on the fixture's activations ([CLS] + tokens), for exact ablation checks."""

    def __init__(self, fx, d, n_classes, seed=0):
        self.fn = mf.vanilla_model_fn(fx)
        self.R = np.random.default_rng(seed).standard_normal((d, n_classes)).astype(np.float32)
        self.net = 'fake'

    def logits(self, x, replace_fn=None):
        a = torch.from_numpy(self.fn(x))
        a = torch.cat([torch.zeros(a.shape[0], 1, a.shape[2]), a], 1)          # a [CLS] token at position 0
        if replace_fn is not None:
            a = replace_fn(a)
        return (a[:, 1:].mean(1).numpy() @ self.R).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fx', required=True)
    ap.add_argument('--steps', type=int, default=3000)
    a = ap.parse_args()
    fx = a.fx
    cfg, data, out = train_centred(fx, a.steps)
    ck = torch.load(os.path.join(out, 'sae_final.pt'), map_location='cpu', weights_only=False)
    check('saved SAE is in the plain form and carries the centring map',
          ck.get('pre_bias_folded') is True and (ck.get('centering') or {}).get('mode') == 'both')

    s = sp.Settings()
    s.n_null_runs, s.n_boot = 30, 100
    an = sa.Analysis('vanilla', 'UCIHAR', 2, input_root=os.path.join(fx, 'input'),
                     out_dir=os.path.join(fx, 'test_centring_out'), settings=s)
    try:
        an.step1_scope(sae_choice='final')
        check('two SAEs fit and none chosen -> clear error', False)
    except ValueError as err:
        check('two SAEs fit and none chosen -> clear error', 'SAE_CENTER' in str(err))
    r1 = an.step1_scope(sae_choice='final', center='both')
    ch = r1['chosen']
    check('SAE_CENTER=both picks the centred SAE', ch['center'] == 'both' and 'centred' in ch['path'], ch['path'])
    check('variance explained (centred) matches the log', bool(ch['ve_matches_log']),
          '{:.5f} vs {:.5f}'.format(ch['val_var_explained'], ch['logged_val_var_explained']))
    check('full-space variance explained >= centred one', ch['val_var_explained_full'] >= ch['val_var_explained'] - 1e-6,
          '{:.3f} vs {:.3f}'.format(ch['val_var_explained_full'], ch['val_var_explained']))

    # encoding == training rows
    idx = data.val_idx[:8]
    rows = data.read(idx)                                                       # centred rows from training
    m, scale = sae.load_sae(os.path.join(out, 'sae_final.pt'))
    f_train = m.encode(rows * scale)
    pre = an.sw.pre(an.site.load_acts(idx).astype(np.float32)).cpu()
    check('SAEWrap.pre on whole samples == SAE on the training rows',
          torch.allclose(torch.relu(pre), f_train, atol=2e-3 * float(f_train.abs().max())),
          'max diff {:.2e}'.format(float((torch.relu(pre) - f_train).abs().max())))
    try:
        an.sw.pre(an.site.load_acts(idx).reshape(-1, an.site.d_in))
        check('rows rejected for a centring SAE', False)
    except ValueError:
        check('rows rejected for a centring SAE', True)

    # what centring removes / keeps (planted directions of the fixture generator)
    g = np.load(os.path.join(fx, 'vanilla_generator.npz'))
    dirs = torch.nn.functional.normalize(torch.from_numpy(g['dirs']).float(), dim=1)
    cos = (torch.nn.functional.normalize(m.W_dec, dim=1) @ dirs.T).max(0).values.numpy()
    print('best decoder cosine per planted direction:', np.round(cos[:6], 3))
    check('planted token-level latents 0 and 2 found (cos > 0.8)', cos[0] > 0.8 and cos[2] > 0.8,
          '{:.3f} {:.3f}'.format(cos[0], cos[2]))
    check('sample-level latent 3 and position latent 4 removed (cos < 0.5)', cos[3] < 0.5 and cos[4] < 0.5,
          '{:.3f} {:.3f}'.format(cos[3], cos[4]))
    j2 = int((torch.nn.functional.normalize(m.W_dec, dim=1) @ dirs[2]).argmax())

    an.step4_encode()
    counts = an.step5_latents(n_first=8, must=[j2])
    print('categories:', counts)
    check('few sample-level latents after centring', counts.get('sample-level', 0) <= 0.1 * m.d_sae, str(counts))
    an.step6_properties(check=False)
    an.step7_score(verbose=False)
    b2 = an.results.get(j2, {}).get('best') or an.results.get(j2, {}).get('top') or ''
    check('latent matching planted gyro spikes -> a gyro_norm property', 'gyro_norm' in str(b2), str(b2))

    # ablation: exact removal of the decoder contribution
    runner = FakeRunner(fx, an.site.d_in, len(an.site.class_names))
    import sae_edits as se
    rng = np.random.default_rng(an.settings.seed + 5)
    n_s = 64
    abl = se.ablation_effect(an, runner, [j2, [j2, int(an.first_round[0])]], n_samples=n_s)
    idx = np.sort(rng.choice(an.lab.samples, min(n_s, an.lab.n), replace=False))
    acts = torch.from_numpy(runner.fn(an.site.x_raw[idx]))
    exp = []
    for ids in ([j2], [j2, int(an.first_round[0])]):
        f = torch.relu(an.sw.pre(acts, ids).cpu())                                    # [n*T, k]
        contrib = (f @ an.sw.W_dec[ids].cpu() / an.sw.scale).reshape(acts.shape)
        exp.append(float(np.abs(-(contrib.mean(1).numpy() @ runner.R)).mean()))
    got = abl.mean_abs_dlogit.values
    check('single and family ablation remove exactly the decoder contribution',
          np.allclose(got, exp, rtol=1e-3, atol=1e-6), 'got {} expected {}'.format(np.round(got, 6), np.round(exp, 6)))

    # bottom-up views
    tab = sd.triggered_table(an, an.first_round[:4])
    check('triggered table on the centred SAE', len(tab) > 0, str(tab[['latent', 'hint']].head(3).to_dict('records')))
    fam = sd.latent_families(an)
    check('latent families run', fam is not None)

    a0 = sa.Analysis('vanilla', 'UCIHAR', 2, input_root=os.path.join(fx, 'input'),
                     out_dir=os.path.join(fx, 'test_centring_out'), settings=s)
    a0.step1_scope(sae_choice='final', center='none')
    a0.step4_encode()
    a0.step5_latents(n_first=6, must=list(range(6)))
    a0.step6_properties(check=False)
    r = sd.triggered_average(a0, 0, show=False, save=True)
    e = r['effects']
    acc = r['channels'].get('acc_norm')
    rise = acc is not None and np.nanmean(acc['z'][r['half'] + 4:r['half'] + 9]) > np.nanmean(acc['z'][r['half'] - 8:r['half'] - 3])
    check('uncentred fixture latent 0: acc_norm rises across its peak', bool(rise),
          str(e.head(3)[['channel', 'effect_sd', 'offset']].to_dict('records')))

    gt = sa.Analysis('gtn', 'UCIHAR', 4, 'channel', input_root=os.path.join(fx, 'input'),
                     out_dir=os.path.join(fx, 'test_centring_out'), settings=s)
    gt.step1_scope()
    gt.step4_encode()
    gt.step5_latents(n_first=3, must=[0, 1])
    rc = sd.triggered_average(gt, 0, show=False, save=True)
    check('channel-tower triggered average runs', rc['n_events'] > 0 and len(rc['effects']) > 0,
          str(rc['effects'].head(2)[['channel', 'effect_sd']].to_dict('records')))

    # layer 0 with a centring SAE: re-save the fixture's exact SAE with a fitted centring map
    if os.path.isfile(os.path.join(fx, 'input', 'capture', 'tst-ft_PEMS-SF.h5')):
        src = os.path.join(fx, 'input', 'sae_tst-ft_PEMS-SF_layer0', 'sae_out', 'sae_final.pt')
        ck0 = torch.load(src, map_location='cpu', weights_only=False)
        c0 = sae.Config(**{k: v for k, v in ck0['config'].items() if k in sae.Config.__dataclass_fields__})
        c0 = sae.Config(**{**c0.__dict__, 'data_path': os.path.join(fx, 'input', 'capture', 'tst-ft_PEMS-SF.h5'),
                           'center': 'both'})
        d0 = sae.load_data(c0)
        m0, s0 = sae.load_sae(src)
        dst = Path(fx) / 'input' / 'sae_tst-ft_PEMS-SF_layer0_centred' / 'sae_out'
        dst.mkdir(parents=True, exist_ok=True)
        c0 = sae.Config(**{**c0.__dict__, 'data_path': ck0['config']['data_path']})
        sae.save_final(dst / 'sae_final.pt', m0, s0, c0, centering=d0.centering)
        d0.acts.file.close()
        s_ = sp.Settings()
        s_.n_null_runs, s_.n_boot = 10, 50
        z = sa.Analysis('tst-ft', 'PEMS-SF', 0, input_root=os.path.join(fx, 'input'),
                        out_dir=os.path.join(fx, 'test_centring_out'), settings=s_)
        z.step1_scope(sae_choice='final', center='both')
        z.step4_encode()
        z.step5_latents(n_first=4, must=[0, 1, 2, 3])
        dd = z.layer0_decomposition([0, 1, 2, 3])
        check('layer-0 decomposition reproduces the pre-activations (centring SAE)',
              dd['pre_max_abs_err'] < 1e-2 * max(dd['pre_max_abs'], 1), '{:.3g}'.format(dd['pre_max_abs_err']))

    print('\n{} failed: {}'.format(len(FAILED), FAILED) if FAILED else '\nall checks passed')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
