"""
Executes generated notebooks locally on the fixtures (tests/make_fixture.py), the way Kaggle would run them.

    python tests/run_notebooks.py --fx <fixture folder> [--sites pilot vanilla_UCIHAR_layer2 gtn_UCIHAR_layer4_channel]
    python tests/run_notebooks.py --fx <fixture folder> --centred --sites pilot vanilla_UCIHAR_layer2
        (the notebooks of make_centred_analysis_notebooks.py; the fixture needs a centred SAE, e.g. the one
        tests/test_centering.py trains)

The code files are copied into <fx>/input/code (like the Kaggle code dataset); runs and bootstraps are reduced through
SETTINGS_OVERRIDE so the run takes minutes. The pilot's frozen_settings.json is copied into <fx>/input/pilot so the
site notebooks find it. Executed notebooks are written to <fx>/executed/.
"""
import argparse
import os
import shutil
import sys

import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
RELU = os.path.dirname(PKG)
FAST = "SETTINGS_OVERRIDE = {'n_null_runs': 20, 'n_boot': 100}"


def run(nb_path, fx, out_dir, n_first=None, timeout=3600):
    nb = nbformat.read(nb_path, as_version=4)
    src = nb.cells[2].source
    assert 'SETTINGS_OVERRIDE = {}' in src
    src = src.replace('SETTINGS_OVERRIDE = {}', FAST)
    if n_first:
        src = src.replace('N_FIRST_ROUND = None', 'N_FIRST_ROUND = {}'.format(n_first))
    nb.cells[2].source = src
    nb.cells.insert(0, nbformat.v4.new_code_cell("import matplotlib; matplotlib.use('Agg')"))
    os.environ['SAE_INPUT_ROOT'] = os.path.join(fx, 'input')
    os.environ['SAE_OUTPUT_DIR'] = os.path.join(fx, 'nb_out')
    client = NotebookClient(nb, timeout=timeout, kernel_name='python3',
                            resources={'metadata': {'path': os.path.join(fx, 'work')}})
    os.makedirs(os.path.join(fx, 'work'), exist_ok=True)
    try:
        client.execute()
    finally:
        os.makedirs(out_dir, exist_ok=True)
        nbformat.write(nb, os.path.join(out_dir, os.path.basename(nb_path)))
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fx', required=True)
    ap.add_argument('--sites', nargs='*', default=['pilot', 'vanilla_UCIHAR_layer2'])
    ap.add_argument('--n_first', type=int, default=12)
    ap.add_argument('--centred', action='store_true', help='run notebooks_centred/analyze_<site>_centred.ipynb')
    a = ap.parse_args()
    code = os.path.join(a.fx, 'input', 'code')
    os.makedirs(code, exist_ok=True)
    for f in ('sae_props.py', 'sae_scoring.py', 'sae_analysis.py', 'sae_pages.py', 'sae_edits.py', 'sae_discover.py', 'sae_standard.py'):
        shutil.copy(os.path.join(PKG, f), code)
    shutil.copy(os.path.join(RELU, 'sae.py'), code)
    exe = os.path.join(a.fx, 'executed')
    for site in a.sites:
        folder = 'notebooks_centred' if a.centred and site != 'pilot' else 'notebooks'
        name = ('pilot_vanilla_UCIHAR_layer2.ipynb' if site == 'pilot' else
                'analyze_{}{}.ipynb'.format(site, '_centred' if a.centred else ''))
        print('running', name, flush=True)
        run(os.path.join(PKG, folder, name), a.fx, exe, n_first=None if site == 'pilot' else a.n_first)
        if site == 'pilot':
            src = os.path.join(a.fx, 'nb_out', 'frozen_settings.json')
            dst = os.path.join(a.fx, 'input', 'pilot')
            os.makedirs(dst, exist_ok=True)
            shutil.copy(src, dst)
        print('  ok', flush=True)


if __name__ == '__main__':
    sys.exit(main())
