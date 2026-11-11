"""Summary of iface_v2_graphcheck.py (MERFISH v1-vs-v2 graph attribution; diagnostic, added after the run2 MERFISH
result was seen).  Nominal, uncalibrated, descriptive
within one dataset (one mouse; the 12 AP positions are not independent animals; stCCC was trained with the evaluated LR
resource; fixed existing baseline outputs, not re-tuned).
  pairs.csv     serial agreement (iface_v2_summary.serial_rho) per serial pair, input (model / magic / scvi) and source
                (v1_s0, v1_s1, v2_s0, v2_s1; references paper_v1 = RESULTS/nar_iface_pairs.csv and run2 = run2 summary pairs.csv)
  graph_diff.csv  per input and seed: rho(v2) - rho(v1) on the same serial pair (paired; pairs higher, mean, two-sided
                Wilcoxon), and the seed difference rho(s1) - rho(s0) per graph (Monte Carlo reference)
  compare.csv   per source: stCCC minus MAGIC / scVI on the serial pairs where BOTH are finite (means, difference, pairs
                higher and one-sided Wilcoxon all on that same paired set; excluded pairs counted)
Usage: STCCC_DATASET=abca1 python iface_v2_graphcheck_summary.py <run2_summary_dir> -> RESULTS/interface_v2/run4_graphcheck_summary_<time>/"""
import os, sys, json, time, hashlib, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.pop('STCCC_ABCA1', None); os.environ['STCCC_DATASET'] = 'abca1'
import datasets
from iface_v2_summary import serial_rho, safe_wilcoxon, EXPECTED
from iface_v2_graphcheck import INPUTS, SEEDS, RUN_OUT
assert list(datasets.SECTIONS) == EXPECTED['abca1'] and len(datasets.ADJ) == 12
R = datasets.RESULTS; src = f'{R}/interface_v2/{RUN_OUT}'; r2 = sys.argv[1]
i2 = json.load(open(f'{r2}/info.json'))
assert (i2['dataset'], i2['run']) == ('abca1', 'run2'), ('reference is not the MERFISH run2 summary', r2)
KEY = ['sample', 'input', 'boundary', 'ligand', 'receptor', 'graph', 'seed']
parts, scripts = [], set()
for s in datasets.SECTIONS:
    m = json.load(open(f'{src}/done_sample_{s}.json'))                         # completion record must exist
    assert (m['sample'], m['dataset'], m['run'], m['completion']) == (f'sample_{s}', 'abca1', RUN_OUT, 'done'), ('done record', s)
    assert m['sha256']['inputs_match_run2'] and m['seeds'] == list(SEEDS) and m['inputs'] == INPUTS
    scripts.add(m['sha256']['script'])
    for g in ('v1', 'v2'):
        for sd in SEEDS:
            d = pd.read_csv(f'{src}/z_{g}_s{sd}_sample_{s}.csv')
            assert len(d) == m[f'{g}_s{sd}']['rows'] == m[f'{g}_s{sd}']['expected'], ('row count', s, g, sd)
            assert (d['sample'] == f'sample_{s}').all() and (d.graph == g).all() and (d.seed == sd).all(), ('file identity', s, g, sd)
            if len(d):
                ks = {i: set(map(tuple, x[['boundary', 'ligand', 'receptor']].values)) for i, x in d.groupby('input')}
                assert set(ks) == set(INPUTS) and all(k == ks['model'] for k in ks.values()), ('hypotheses differ between inputs', s, g, sd)
            parts.append(d)
assert len(scripts) == 1, 'graphcheck script differs between sections'
Z = pd.concat(parts); assert not Z.duplicated(KEY).any() and not np.isinf(Z.z).any()
Z['sec'] = Z['sample'].str.split('_').str[-1].astype(int); Z['hyp'] = Z.ligand + '-' + Z.receptor + ' @ ' + Z.boundary
rows = []
for (g, sd, inp), d in Z.groupby(['graph', 'seed', 'input']):
    W = d.pivot_table(index='hyp', columns='sec', values='z')
    for a, b in datasets.ADJ:
        rho, n, st = serial_rho(W, a, b); rows.append(dict(source=f'{g}_s{sd}', graph=g, seed=sd, input=inp, pair=f'{a}-{b}', rho=rho, n_hyp=n, status=st))
v1 = pd.read_csv(f'{R}/nar_iface_pairs.csv'); v1 = v1[v1.input.isin(INPUTS)]
rows += [dict(source='paper_v1', input=r.input, pair=str(r.pair), rho=r.rho, status='reference') for r in v1.itertuples()]
p2 = pd.read_csv(f'{r2}/pairs.csv'); p2 = p2[(p2.z == 'z') & p2.input.isin(INPUTS)]
rows += [dict(source='run2', input=r.input, pair=str(r.pair), rho=r.rho, n_hyp=r.n_hyp, status='reference') for r in p2.itertuples()]
PR = pd.DataFrame(rows)
for srcn in ('paper_v1', 'run2'):
    got = PR[PR.source == srcn]
    assert set(got.input) == set(INPUTS) and all(len(x) == 12 for _, x in got.groupby('input')), ('reference incomplete', srcn)
gd = []
for inp in INPUTS:
    for sd in SEEDS:                                                           # graph effect, same seed (paired draws)
        W = PR[(PR.input == inp) & (PR.seed == sd)].pivot(index='pair', columns='graph', values='rho')
        x = (W['v2'] - W['v1']).dropna(); p, st = safe_wilcoxon(x, 'two-sided')
        gd.append(dict(contrast='v2_minus_v1', input=inp, seed=sd, n=len(x), excluded=int(len(W) - len(x)), higher=int((x > 0).sum()),
                       mean_diff=x.mean(), p_two_sided=p, status=st))
    for g in ('v1', 'v2'):                                                     # Monte Carlo reference
        W = PR[(PR.input == inp) & (PR.graph == g)].pivot(index='pair', columns='seed', values='rho')
        x = (W[SEEDS[1]] - W[SEEDS[0]]).dropna(); p, st = safe_wilcoxon(x, 'two-sided')
        gd.append(dict(contrast=f's{SEEDS[1]}_minus_s{SEEDS[0]}_{g}', input=inp, seed=np.nan, n=len(x), excluded=int(len(W) - len(x)),
                       higher=int((x > 0).sum()), mean_diff=x.mean(), mean_abs_diff=x.abs().mean(), p_two_sided=p, status=st))
G = pd.DataFrame(gd)
cmp = []
for srcn, d in PR.groupby('source'):
    W = d.pivot(index='pair', columns='input', values='rho')
    for o in ('magic', 'scvi'):
        pr = W[['model', o]].dropna(); x = pr['model'] - pr[o]; p, st = safe_wilcoxon(x, 'greater')
        cmp.append(dict(source=srcn, other=o, n=len(x), excluded=int(len(W) - len(x)), model_higher=int((x > 0).sum()),
                        mean_model=pr['model'].mean(), mean_other=pr[o].mean(), mean_diff=x.mean(), p_greater=p, status=st))
C = pd.DataFrame(cmp)
E = Z.groupby(['graph', 'sample']).n_edges.first().unstack(0); B = Z.groupby(['graph', 'sample', 'boundary']).n_bedges.first().unstack(0)
out = f'{R}/interface_v2/run4_graphcheck_summary_{time.strftime("%Y%m%d-%H%M%S")}'; os.makedirs(out)
NOTE = 'diagnostic; nominal, uncorrected, within-dataset descriptive (one mouse); added after run2 was seen'
for df, fn in ((PR, 'pairs.csv'), (G, 'graph_diff.csv'), (C, 'compare.csv')):
    with open(f'{out}/{fn}', 'x') as fh:
        df.assign(note=NOTE).to_csv(fh, index=False)
with open(f'{out}/info.json', 'x') as fh:
    json.dump(dict(run2_summary=r2, graphcheck_script_sha256=scripts.pop(),
                   script_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
                   edges_v2_over_v1_median=float((E['v2'] / E['v1']).median()),
                   boundary_edges_v2_over_v1_median=float((B['v2'] / B['v1']).median()),
                   hypotheses={g: int(Z[(Z.graph == g) & (Z.seed == SEEDS[0]) & (Z.input == 'model')].hyp.nunique()) for g in ('v1', 'v2')},
                   note=NOTE), fh, indent=1)
print(PR.pivot_table(index='source', columns='input', values='rho', aggfunc='mean').round(3).to_string())
print(G.round(4).to_string(index=False)); print(C.round(4).to_string(index=False)); print('->', out)
