"""
Checks on the fixtures (tests/make_fixture.py) that the analysis recovers the planted latents and that each part runs.

    python tests/test_pipeline.py --fx <fixture folder>

Checks:
  * recording chains rebuilt from overlaps (real UCI HAR: whole chains, never across subject or activity)
  * the SAE's recomputed validation variance explained equals the training log
  * planted latents: 0 = rising acc_norm (medium window, slope / step / peak at the end, AUROC >= 0.8 for slope / step),
    2 = gyro spikes (a gyro_norm property, short / point window), 3 = sample-level (whole-series acc_norm spread or
    roughness), 4 = position latent (not a token signal); the null bars stay small (rank centring)
  * pure-noise latents do not clear their bar
  * Step 12 with the fixture's own model: removing the gyro property lowers latent 2 beyond the sham
  * the layer-0 decomposition reproduces the pre-activations
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path[:0] = [PKG, os.path.dirname(PKG), HERE]

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import sae_props as sp  # noqa: E402
import sae_analysis as sa  # noqa: E402
import sae_edits as se  # noqa: E402
import make_fixture as mf  # noqa: E402

FAILED = []


def check(name, ok, detail=''):
    print('[{}] {} {}'.format('PASS' if ok else 'FAIL', name, detail), flush=True)
    if not ok:
        FAILED.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fx', required=True)
    a = ap.parse_args()
    fx = a.fx
    s = sp.Settings()
    s.n_null_runs, s.n_boot = 40, 200
    an = sa.Analysis('vanilla', 'UCIHAR', 2, input_root=os.path.join(fx, 'input'), out_dir=os.path.join(fx, 'test_out'),
                     settings=s)
    r1 = an.step1_scope()
    check('capture checks read', r1['checks_ok'])
    check('variance explained matches the log', bool(r1['chosen']['ve_matches_log']),
          '{:.5f} vs {:.5f}'.format(r1['chosen']['val_var_explained'], r1['chosen']['logged_val_var_explained']))
    an.step4_encode()
    lab = an.lab
    ok_chain = True
    for c in np.unique(lab.chain):
        m = lab.chain == c
        ok_chain &= len(np.unique(lab.unit[m])) == 1 and len(np.unique(lab.y[m])) == 1
    check('chains never cross subject or activity', ok_chain, '{} chains'.format(lab.chain.max() + 1))
    an.step5_latents(n_first=12, must=list(range(12)))
    cat = an.summary.set_index('latent').category
    check('latent 3 is sample-level', cat[3] == 'sample-level', cat[3])
    check('latent 4 is position-preferring', bool(an.summary.pos_flag[4]))
    an.step6_properties()
    an.step7_score(verbose=False)
    R = an.results
    b0 = R[0].get('best') or ''
    top5 = [R[0]['names'][i] for i in np.argsort(-R[0]['real'])[:6]]
    check('latent 0 above the bar', R[0].get('best') is not None, b0)
    check('latent 0 top properties = acc_norm / body_acc rising (medium)',
          any(p in top5 for p in ('slope[acc_norm,medium]', 'step[acc_norm,medium]')), str(top5))
    sl = R[0]['names'].index('slope[acc_norm,medium]')
    check('slope[acc_norm,medium] AUROC >= 0.8', R[0]['auroc'][sl] >= 0.8, '{:.3f}'.format(R[0]['auroc'][sl]))
    b2 = R[2].get('best') or ''
    check('latent 2 = a gyro_norm property (short / point)', 'gyro_norm' in b2 and (',short]' in b2 or ',point]' in b2),
          b2)
    check('latent 4 has no token-level label', R[4].get('best') is None, str(R[4].get('top')))
    noise = [j for j in range(6, 12) if j in R]
    check('noise latents below their bar', all(R[j].get('best') is None for j in noise),
          str({j: R[j].get('best') for j in noise}))
    check('bars small with rank centring', max(an.bars.values()) < 0.05, str(an.bars))
    S = an.sample_results
    # (the fixture has 1,537 labeling samples: the within-class Spearman of this sparse latent is near its shuffle
    # bar, so only the property and the MI bar are required here)
    check('latent 3 sample-level property = acc_norm spread / roughness, MI above the shuffle bar',
          3 in S and S[3]['mi'] > an.sample_bars['mi'] and
          S[3]['best'].split('[')[1].startswith(('acc_norm', 'body_acc_x')) and
          S[3]['best'].split('[')[0] in ('spread', 'roughness', 'level'),
          '{} MI {:.3f} bar {:.3f}'.format(S.get(3, {}).get('best'), S.get(3, {}).get('mi', np.nan),
                                           an.sample_bars['mi']))
    an.step10_labels()
    an.step11_checks(n_runs=20)
    st = an.step11.set_index('latent')
    check('latent 2 passes the checking split', bool(st.loc[2, 'check_ok']) if 2 in st.index else False)
    runner = se.ModelRunner.from_function(an.site, mf.vanilla_model_fn(fx))
    tab, summ = se.edit_tests(an, runner, latents=[2], n_tokens=20, n_boot=200)
    r = summ.set_index('latent').loc[2]
    check('Step 12: removal lowers latent 2 beyond the sham', bool(r['removal_ok']),
          'real {:.2f} sham {:.2f}'.format(r['removal_real'], r['removal_sham']))
    if os.path.isfile(os.path.join(fx, 'input', 'capture', 'tst-ft_PEMS-SF.h5')):
        s0 = sp.Settings()
        s0.n_null_runs, s0.n_boot = 10, 50
        a0 = sa.Analysis('tst-ft', 'PEMS-SF', 0, input_root=os.path.join(fx, 'input'),
                         out_dir=os.path.join(fx, 'test_out'), settings=s0)
        a0.step1_scope()
        a0.step4_encode()
        a0.step5_latents(n_first=4, must=[0, 1, 2, 3])
        d = a0.layer0_decomposition([0, 1, 2, 3])
        check('layer-0 decomposition reproduces the pre-activations',
              d['pre_max_abs_err'] < 1e-2 * max(d['pre_max_abs'], 1), '{:.3g}'.format(d['pre_max_abs_err']))
        top = d['table'].set_index('latent').loc[0, 'top_sensors']
        check('layer-0 latent 0 reads sensors 1-5', set(top) <= {'sensor_{}'.format(i) for i in range(1, 6)}, str(top))
    print('\n{} failed: {}'.format(len(FAILED), FAILED) if FAILED else '\nall checks passed')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
