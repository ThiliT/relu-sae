"""Build the synthetic-probe notebook for every UCI HAR and PEMS-SF time-token site from the Vanilla UCI HAR layer-2
notebook (the template).

UCI HAR: the probes edit the 9 UCI HAR channels (body_acc, body_gyro, total_acc; T = 128), so the template works for
every model whose tokens are time steps (Vanilla, TST supervised / fine-tuned, GTN step tower). Only the RUN cell
(MODEL / LAYER / TOWER) and the header text change.

PEMS-SF: the dataset-specific cells (header, RUN, base days, probes, examples, section-10 mapping, wording) are replaced
by the ones in pems_probe_cells.py. The model run, the response rule, the labels and the plots are shared.

The Kaggle input names are taken from each site's centred analysis notebook
(signal_analysis/notebooks_centred/analyze_<site>_centred.ipynb), so the two stay in step.

Not covered: GTN channel towers (tokens are channels, so local probes have no time step), the TST PEMS-SF layer-0 site
(input embedding, not a time-token block output) and FordA (no capture file; the analysis code does not support it).

    python make_probe_notebooks.py            # writes probe_notebooks/*.ipynb
"""
import copy, json, os, re

import pems_probe_cells as pems
import probe_fixes as fixes

HERE = os.path.dirname(os.path.abspath(__file__))
# frozen v2 template (the generated Vanilla UCI HAR layer-1 notebook of v2, outputs cleared). Do not overwrite it with a
# run notebook: Kaggle downloads of the probe notebooks are saved under their own names in this folder.
TEMPLATE = os.path.join(HERE, 'probe_template_v2.ipynb')
TEMPLATE_SITE = 'vanilla_UCIHAR_layer1'
ANALYSIS = os.path.join(HERE, '..', 'signal_analysis', 'notebooks_centred')
OUT = os.path.join(HERE, 'probe_notebooks')

# time-token sites with a centred training notebook (relu_sae/notebooks_centred). Vanilla UCI HAR L2 is the template.
SITES = [('UCIHAR', 'vanilla', 1, None), ('UCIHAR', 'vanilla', 2, None), ('UCIHAR', 'vanilla', 3, None),
         ('UCIHAR', 'tst-ft', 1, None), ('UCIHAR', 'tst-ft', 2, None), ('UCIHAR', 'tst-ft', 4, None),
         ('UCIHAR', 'tst-sup', 1, None), ('UCIHAR', 'tst-sup', 2, None), ('UCIHAR', 'tst-sup', 4, None),
         ('UCIHAR', 'gtn', 1, 'step'), ('UCIHAR', 'gtn', 4, 'step'), ('UCIHAR', 'gtn', 8, 'step'),
         ('PEMS-SF', 'vanilla', 1, None), ('PEMS-SF', 'vanilla', 2, None), ('PEMS-SF', 'vanilla', 3, None),
         ('PEMS-SF', 'tst-ft', 1, None),
         ('PEMS-SF', 'tst-sup', 1, None), ('PEMS-SF', 'tst-sup', 2, None), ('PEMS-SF', 'tst-sup', 3, None),
         ('PEMS-SF', 'gtn', 1, 'step'), ('PEMS-SF', 'gtn', 4, 'step'), ('PEMS-SF', 'gtn', 8, 'step')]

# template cell indices
H, RUN, CHECK, BASE_MD, BASE, PROBES_MD, PROBES, EX_MD, EX, FAM = 0, 2, 5, 6, 7, 8, 9, 18, 19, 23


def site_name(dataset, model, layer, tower):
    return '{}_{}_layer{}{}'.format(model, dataset, layer, '_' + tower if tower else '')


def file_name(dataset, model, layer, tower):
    return 'sae-synthetic-probes-{}-{}-l{}{}.ipynb'.format(model, {'UCIHAR': 'uci-har', 'PEMS-SF': 'pems-sf'}[dataset],
                                                         layer, '-' + tower if tower else '')


def src(cell):
    return ''.join(cell['source'])


def put(cell, s):
    cell['source'] = s.splitlines(keepends=True)


def rep(s, old, new):
    assert s.count(old) == 1, (old[:70], s.count(old))
    return s.replace(old, new)


def analysis_header(site):
    """(display name, inputs 1, 2 and 5) from the site's centred analysis notebook."""
    nb = json.load(open(os.path.join(ANALYSIS, 'analyze_{}_centred.ipynb'.format(site)), encoding='utf-8'))
    head = src(nb['cells'][0])
    title = head.splitlines()[0].split(': ', 1)[1]          # e.g. "TST (pretrained + fine-tuned) UCIHAR, layer 2"
    item = {k: re.search(r'^{}\. (.*)$'.format(k), head, re.M).group(1) for k in (1, 2, 5)}
    sae_out = item[2].replace('the output of the centred SAE training notebook', 'the SAE training output', 1)
    run = item[5].replace('for Step 12 and the ablation only: ', '', 1).rstrip('.;')
    for code in ('tst-custom-code', 'gtn-custom'):            # the run output does not contain the model code
        run = run.replace('and `{}`'.format(code), '**and** the model code `{}` (a separate dataset, the one the '
                          'capture notebook used: the run output does not contain the code)'.format(code))
    return title, item[1], sae_out, run


def uci_cells(C, model, layer, tower, site, title, capture, sae_out, run):
    s = src(C[H])
    first, rest = s.split('\n', 1)
    assert first.startswith('# Synthetic probes of ReLU-SAE latents: '), first
    s = '# Synthetic probes of ReLU-SAE latents: {} (centred SAE, v3)\n'.format(title) + rest
    assert s.count(TEMPLATE_SITE) == 3, s.count(TEMPLATE_SITE)     # centred-SAE paragraph (2) + input 2 (replaced below)
    s = s.replace('`train_sae_{}_centred`'.format(TEMPLATE_SITE), '`train_sae_{}_centred`'.format(site))
    s = s.replace('`analyze_{}_centred`'.format(TEMPLATE_SITE), '`analyze_{}_centred`'.format(site))
    lines = s.splitlines(keepends=True)
    for i, ln in enumerate(lines):
        if ln.startswith('1. the capture output'):
            lines[i] = '1. ' + capture + '\n'
        elif ln.startswith('2. the SAE training output'):
            lines[i] = '2. ' + sae_out + '\n'
        elif ln.startswith('5. the Vanilla run output'):
            lines[i] = '5. {}: **required** here because the model is re-run;\n'.format(run)
    put(C[H], ''.join(lines))

    s = src(C[RUN])
    s = rep(s, "MODEL = 'vanilla'  ", "MODEL = {!r}  ".format(model).ljust(len("MODEL = 'vanilla'  ")))
    s = rep(s, '\nLAYER = 1\n', '\nLAYER = {}\n'.format(layer))
    s = rep(s, "TOWER = None ", "TOWER = {!r} ".format(tower).ljust(len("TOWER = None ")))
    put(C[RUN], s)
    assert '2. ' + sae_out in src(C[H]) and TEMPLATE_SITE not in src(C[H]).replace(site, ''), site


def pems_cells(C, model, layer, tower, site, title, capture, sae_out, run):
    put(C[H], pems.HEADER.format(title=title, site=site, capture=capture, sae_out=sae_out, run=run))
    put(C[RUN], pems.RUN.format(model=model, layer=layer, tower=tower))
    put(C[BASE_MD], pems.BASE_MD)
    put(C[BASE], pems.BASE)
    put(C[PROBES_MD], pems.PROBES_MD)
    put(C[PROBES], pems.PROBES)
    put(C[EX_MD], pems.EXAMPLES_MD)
    put(C[EX], pems.EXAMPLES)
    s = src(C[FAM])
    a, b = s.index('# probe family ->'), s.index('hits = sorted(')
    put(C[FAM], s[:a] + pems.FAM_PROPS + s[b:])
    for i, old, new in pems.text_fixes():
        put(C[i], rep(src(C[i]), old, new))


def build(template, dataset, model, layer, tower):
    nb = copy.deepcopy(template)
    C = nb['cells']
    assert src(C[PROBES]).count('PROBES = [') == 1 and src(C[EX]).startswith('def group_mask'), 'template layout changed'
    site = site_name(dataset, model, layer, tower)
    args = (C, model, layer, tower, site) + analysis_header(site)
    (uci_cells if dataset == 'UCIHAR' else pems_cells)(*args)
    fixes.apply(C, dataset)                                    # v3: property-specific shams + sample-level section 6b
    if model != 'vanilla':
        assert 'vanilla' not in src(C[H]).lower(), site
    if dataset == 'PEMS-SF':                                   # no UCI HAR wording left in the PEMS-SF notebooks
        for c in C:
            left = [w for w in ('body_acc', 'gyro', 'activity', 'activities', 'subject', 'UCIHAR', 'UCI HAR')
                    if w in src(c)]
            assert not left, (site, left, src(c)[:80])

    for c in C:                                                # clear outputs: these notebooks have not been run
        c.get('metadata', {}).pop('papermill', None)
        c.get('metadata', {}).pop('execution', None)
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
    nb['metadata'].pop('papermill', None)
    return nb


def main():
    template = json.load(open(TEMPLATE, encoding='utf-8'))
    os.makedirs(OUT, exist_ok=True)
    for dataset, model, layer, tower in SITES:
        nb = build(template, dataset, model, layer, tower)
        fn = file_name(dataset, model, layer, tower)
        with open(os.path.join(OUT, fn), 'w', encoding='utf-8', newline='\n') as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
        print('wrote', fn)


if __name__ == '__main__':
    main()
