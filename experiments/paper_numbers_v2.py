"""Paper numbers of the v2 interface scan as LaTeX macros and table bodies.

Reads only the finished v2 outputs (run2 summaries, decoy summaries, decoy rank, MERFISH graph check, run2 section files)
and writes, inside paper/sections/ only:
  numbers_v2.tex        \\nvdef{key}{value} for every number of the v2 scan quoted in the text; \\nv{key} prints it and
                        stops compilation on an unknown key
  tab_interface_v2.tex  rows of main-text Table 2 (top ten, >= 8-section family)
  supp_interface.tex    Supplementary Table S7 (all nominal discoveries, >= 8-section family, both inputs)
  supp_pairspec.tex     Supplementary Table S12 (matched null, pooled partner-swap null, both one-gene nulls)
  supp_decoy.tex        Supplementary Table S13 (random non-LR pairs; descriptive, exploratory)
Nothing under results/ is written. Every value is computed here from the result files; nothing is typed in by hand.
Usage: python paper_numbers_v2.py            (writes the five files; refuses if a target is outside paper/sections)
"""
import os, sys, json, hashlib
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, norm
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
NAR = os.path.dirname(HERE)
R = f'{NAR}/results'
OUT = os.path.realpath(f'{NAR}/paper/sections')
SRC = {
    'dl': dict(summ=f'{R}/interface_v2/run2_summary_20261212-141129', decoy=f'{R}/interface_v2/run2_decoy_summary_20261212-141145',
               name='dlpfc'),
    'mf': dict(summ=f'{R}/abca1/interface_v2/run2_summary_20261212-142926',
               decoy=f'{R}/abca1/interface_v2/run2_decoy_summary_20261212-142936', name='abca1'),
    'her': dict(summ=f'{R}/her2/interface_v2/run2_summary_20261212-141135',
                decoy=f'{R}/her2/interface_v2/run2_decoy_summary_20261212-141152', name='her2'),
}
RANK = f'{R}/interface_v2/run2_decoyrank_20261212-145916'
GCHECK = f'{R}/abca1/interface_v2/run4_graphcheck_summary_20261212-152110'
INPUTS = ['norm', 'smooth_r', 'magic', 'scvi', 'model', 'noGate', 'noCCC', 'lr_noGate', 'magic_sp', 'model_xnbr', 'model_xall']
LABEL = {'norm': 'Normalised + residualised', 'smooth_r': 'Smoothing + residualised', 'magic': 'MAGIC + residualised',
         'scvi': 'scVI + residualised', 'model': 'stCCC'}
DSNAME = {'dl': 'DLPFC', 'mf': 'MERFISH', 'her': 'Breast cancer'}

class Nums(dict):                                            # keys are stored and looked up without underscores
    def __getitem__(self, k):
        return dict.__getitem__(self, k.replace('_', ''))


V = Nums()        # key -> LaTeX string
SRCOF = {}        # key -> source file (for the comments of numbers_v2.tex)


def put(key, val, src):
    key = key.replace('_', '')                                  # input names such as smooth_r -> smoothr in keys
    assert key not in V, f'duplicate key {key}'
    assert all(c.isalnum() or c in '-.' for c in key), key
    V[key] = str(val); SRCOF[key] = os.path.relpath(src, NAR)


def r2(x):
    """Correlation-type values to two decimals; never prints -0.00."""
    assert np.isfinite(x), x
    s = f'{x:.2f}'
    return '0.00' if s == '-0.00' else s


def fp(p):
    """P-values in the style of the paper: <0.001 as a x 10^-k (two significant figures), <0.01 one significant figure,
    <0.1 two significant figures, otherwise two decimals."""
    assert 0 < p <= 1, p
    if p < 1e-3:
        m, e = f'{p:.1e}'.split('e'); return f'{m}\\times10^{{{int(e)}}}'
    if p < 0.01:
        return f'{p:.3f}'
    if p < 0.1:
        return f'{p:.2g}'
    return f'{p:.2f}'


def fq(q):
    return '$<10^{-4}$' if q < 1e-4 else '$<10^{-3}$' if q < 1e-3 else f'{q:.3f}'


def bnd(b):
    return '/'.join(x.replace('Layer', 'L') for x in b.split('/'))


LRMAP = {}                                                   # 'LIG-REC' -> (ligand, receptor), filled from the scan table


def lr(h):
    a, b = LRMAP[h]
    return f'{a}--{b}'


# ---------------------------------------------------------------- per dataset: serial agreement, comparisons, discoveries
P = {}
for ds, s in SRC.items():
    pr = pd.read_csv(f'{s["summ"]}/pairs.csv'); assert (pr.status == 'ok').all(), ds
    cm = pd.read_csv(f'{s["summ"]}/compare.csv'); assert (cm.status == 'ok').all(), ds
    dc = pd.read_csv(f'{s["summ"]}/discoveries.csv')
    sw = pd.read_csv(f'{s["summ"]}/swap.csv'); assert (sw.status == 'ok').all(), ds
    P[ds] = pr
    M = pr.groupby(['z', 'input']).rho.mean()
    W = pr[pr.z == 'z'].pivot(index='pair', columns='input', values='rho')
    npairs = len(W); put(f'{ds}-npairs', npairs, f'{s["summ"]}/pairs.csv')
    for zc, tag in [('z', 'ser'), ('z_pair', 'pair'), ('z_pmin', 'pmin')]:
        for inp in INPUTS:
            put(f'{ds}-{tag}-{inp}', r2(M[(zc, inp)]), f'{s["summ"]}/pairs.csv')
        for _, r in cm[cm.z == zc].iterrows():
            Wz = pr[pr.z == zc].pivot(index='pair', columns='input', values='rho')
            d = (Wz['model'] - Wz[r.other]).dropna(); assert (d != 0).all() and len(d) == r.n == npairs
            assert int((d > 0).sum()) == r.model_higher
            put(f'{ds}-{tag}win-{r.other}', int(r.model_higher), f'{s["summ"]}/compare.csv')
            put(f'{ds}-{tag}loss-{r.other}', int(r.n - r.model_higher), f'{s["summ"]}/compare.csv')
            put(f'{ds}-{tag}pgt-{r.other}', fp(r.p_greater), f'{s["summ"]}/compare.csv')
            put(f'{ds}-{tag}plt-{r.other}', fp(r.p_less), f'{s["summ"]}/compare.csv')
            if tag == 'ser':
                put(f'{ds}-diff-{r.other}', ('+' if r.mean_diff > 0 else '$-$') + f'{abs(r.mean_diff):.3f}', f'{s["summ"]}/compare.csv')
    for _, r in dc.iterrows():
        put(f'{ds}-disc-{r.input}-{r.min_sections}', int(r.disc), f'{s["summ"]}/discoveries.csv')
        put(f'{ds}-discj-{r.input}-{r.min_sections}', int(r.disc_partner_joint), f'{s["summ"]}/discoveries.csv')
    for mn, g in dc.groupby('min_sections'):
        assert g.n_hyp.nunique() == 1; put(f'{ds}-nhyp-{mn}', f'{int(g.n_hyp.iloc[0]):,}', f'{s["summ"]}/discoveries.csv')
    for _, r in sw.iterrows():
        put(f'{ds}-swaphi-{r.variant}', int(r.higher), f'{s["summ"]}/swap.csv')
        put(f'{ds}-swapp-{r.variant}', fp(r.p_two_sided), f'{s["summ"]}/swap.csv')
    # comparisons between variants that compare.csv does not carry (one-sided, as in the paper)
    for a, b in [('noCCC', 'noGate'), ('noGate', 'magic'), ('model', 'noGate')]:
        d = (W[a] - W[b]).dropna(); assert len(d) == npairs and (d != 0).all()
        put(f'{ds}-cmphi-{a}-{b}', int((d > 0).sum()), f'{s["summ"]}/pairs.csv')
        put(f'{ds}-cmpp-{a}-{b}', fp(wilcoxon(d, alternative='greater').pvalue), f'{s["summ"]}/pairs.csv')
    # range over the three generic denoisers (abstract)
    den = [M[('z', i)] for i in ('smooth_r', 'magic', 'scvi')]
    put(f'{ds}-denmin', r2(min(den)), f'{s["summ"]}/pairs.csv'); put(f'{ds}-denmax', r2(max(den)), f'{s["summ"]}/pairs.csv')
    # discoveries of the denoisers (range)
    for mn in (1, 4, 8):
        x = [int(dc[(dc.input == i) & (dc.min_sections == mn)].disc.iloc[0]) for i in ('smooth_r', 'magic', 'scvi')]
        put(f'{ds}-dendiscmin-{mn}', min(x), f'{s["summ"]}/discoveries.csv'); put(f'{ds}-dendiscmax-{mn}', max(x), f'{s["summ"]}/discoveries.csv')

# comparisons over biological units instead of serial pairs (DLPFC donors, breast-cancer tumours), descriptive
for ds, unit in (('dl', 'donor'), ('her', 'tumour')):
    pr = P[ds]; Wg = pr[pr.z == 'z'].groupby(['group', 'input']).rho.mean().unstack()
    put(f'{ds}-{unit}-n', len(Wg), f'{SRC[ds]["summ"]}/pairs.csv')
    for o in ('magic', 'scvi'):
        d = Wg['model'] - Wg[o]; assert (d != 0).all()
        put(f'{ds}-{unit}-win-{o}', int((d > 0).sum()), f'{SRC[ds]["summ"]}/pairs.csv')
        put(f'{ds}-{unit}-loss-{o}', int((d < 0).sum()), f'{SRC[ds]["summ"]}/pairs.csv')
        put(f'{ds}-{unit}-diffs-{o}', ', '.join(f'{x:+.3f}'.replace('-', '$-$') for x in d.values), f'{SRC[ds]["summ"]}/pairs.csv')
        for alt, tag in (('greater', 'pgt'), ('less', 'plt')):        # exact P with 3-4 units: printed exactly (0.125, 0.0625)
            put(f'{ds}-{unit}-{tag}-{o}', f"{wilcoxon(d, alternative=alt).pvalue:.4g}", f'{SRC[ds]["summ"]}/pairs.csv')

# attention-graph-only exchange over all datasets
xs = {ds: pd.read_csv(f'{s["summ"]}/swap.csv').set_index('variant').loc['model_xnbr'] for ds, s in SRC.items()}
put('xnbr-maxabs', f'{max(abs(x.mean_diff) for x in xs.values()):.3f}', f'{SRC["dl"]["summ"]}/swap.csv')
put('xnbr-minp', fp(min(x.p_two_sided for x in xs.values())), f'{SRC["dl"]["summ"]}/swap.csv')
# breast cancer: the full model is lower than each partial model on the same number of pairs
lows = {o: int(pd.read_csv(f'{SRC["her"]["summ"]}/compare.csv').query('z == "z" and other == @o').eval('n - model_higher').iloc[0])
        for o in ('noGate', 'noCCC', 'lr_noGate')}
assert len(set(lows.values())) == 1, lows
put('her-abl-lower', lows['noGate'], f'{SRC["her"]["summ"]}/compare.csv')
assert V['her-ser-noCCC'] == V['her-ser-lrnoGate']               # quoted as "the two partial models (x each)"
# MERFISH: range of the variants with communication components (full model, gating + attention, full without gating)
abl = [float(V[f'mf-ser-{i}']) for i in ('model', 'noCCC', 'lrnoGate')]
put('mf-abl-min', f'{min(abl):.2f}', f'{SRC["mf"]["summ"]}/pairs.csv'); put('mf-abl-max', f'{max(abl):.2f}', f'{SRC["mf"]["summ"]}/pairs.csv')

# ---------------------------------------------------------------- MERFISH: graph sensitivity (run2 + two seeds of v2, v1 graph)
g = pd.read_csv(f'{GCHECK}/compare.csv'); g = g[g.other == 'magic'].set_index('source')
v2 = g.loc[['run2', 'v2_s0', 'v2_s1']]; v1 = g.loc[['v1_s0', 'v1_s1']]
put('mf-g-winmin', int(v2.model_higher.min()), f'{GCHECK}/compare.csv'); put('mf-g-winmax', int(v2.model_higher.max()), f'{GCHECK}/compare.csv')
put('mf-g-pmin', fp(v2.p_greater.min()), f'{GCHECK}/compare.csv'); put('mf-g-pmax', fp(v2.p_greater.max()), f'{GCHECK}/compare.csv')
assert v1.model_higher.nunique() == 1
put('mf-g-v1win', int(v1.model_higher.iloc[0]), f'{GCHECK}/compare.csv')
gs = pd.read_csv(f'{GCHECK}/compare.csv'); gs = gs[gs.other == 'scvi'].set_index('source')    # pre-specified: all inputs
v2s, v1s = gs.loc[['run2', 'v2_s0', 'v2_s1']], gs.loc[['v1_s0', 'v1_s1']]
put('mf-g-scvi-winmin', int(v2s.model_higher.min()), f'{GCHECK}/compare.csv'); put('mf-g-scvi-winmax', int(v2s.model_higher.max()), f'{GCHECK}/compare.csv')
put('mf-g-scvi-pmin', fp(v2s.p_greater.min()), f'{GCHECK}/compare.csv'); put('mf-g-scvi-pmax', fp(v2s.p_greater.max()), f'{GCHECK}/compare.csv')
assert v1s.model_higher.nunique() == 1
put('mf-g-scvi-v1win', int(v1s.model_higher.iloc[0]), f'{GCHECK}/compare.csv')
gsd = pd.read_csv(f'{GCHECK}/graph_diff.csv').query('contrast == "v2_minus_v1" and input == "scvi"'); assert len(gsd) == 2
put('mf-g-scviup', f'{gsd.mean_diff.mean():.3f}', f'{GCHECK}/graph_diff.csv')
put('mf-g-scviuphi', int(gsd.higher.min()), f'{GCHECK}/graph_diff.csv')
gd = pd.read_csv(f'{GCHECK}/graph_diff.csv').query('contrast == "v2_minus_v1" and input == "magic"')
assert len(gd) == 2
put('mf-g-magicup', f'{gd.mean_diff.mean():.3f}', f'{GCHECK}/graph_diff.csv')
put('mf-g-magicuphi', int(gd.higher.min()), f'{GCHECK}/graph_diff.csv')
gm = pd.read_csv(f'{GCHECK}/graph_diff.csv').query('contrast == "v2_minus_v1" and input == "model"'); assert len(gm) == 2
put('mf-g-modeldiff', f'{gm.mean_diff.abs().max():.3f}', f'{GCHECK}/graph_diff.csv')
put('mf-g-modeldiffp', fp(gm.p_two_sided.min()), f'{GCHECK}/graph_diff.csv')
# partner-swap joint q of NPTX2-NPTXR at L5/L6 (Supplementary Note 10)
put('dl-qj-nptx2-l56', fq(pd.read_csv(f'{SRC["dl"]["summ"]}/table2.csv').set_index('hyp').loc['NPTX2-NPTXR @ Layer5/Layer6'].q_partner_joint),
    f'{SRC["dl"]["summ"]}/table2.csv')

# ---------------------------------------------------------------- DLPFC Table 2 and Supplementary Table S7
from iface_v2_summary import load_run, combine
datasets, man, df, _, done = load_run('dlpfc', 'run2')
df['sec'] = df['sample'].str.split('_').str[-1].astype(int); df['hyp'] = df.ligand + '-' + df.receptor + ' @ ' + df.boundary
for (a, b), _ in df.groupby(['ligand', 'receptor']):
    assert LRMAP.setdefault(f'{a}-{b}', (a, b)) == (a, b), (a, b)
T2 = pd.read_csv(f'{SRC["dl"]["summ"]}/table2.csv').set_index('hyp')
full = {}
for inp in ('model', 'norm'):
    Wz = df[df.input == inp].pivot_table(index='hyp', columns='sec', values='z')
    for mn in (1, 8):
        keep = Wz.index[Wz.notna().sum(axis=1) >= mn]
        zc, dz = combine(Wz.loc[keep], datasets.GROUP); q = multipletests(norm.sf(zc), method='fdr_bh')[1]
        G = dz.reindex(columns=sorted(set(datasets.GROUP.values())))
        full[(inp, mn)] = pd.DataFrame(dict(z=zc, q=q, min_group_z=dz.min(axis=1), n_groups=dz.notna().sum(axis=1),
                                            all_tested=(dz.gt(0) | dz.isna()).all(axis=1) & dz.notna().any(axis=1),
                                            all_groups=(G.notna() & G.gt(0)).all(axis=1),
                                            n_sec=Wz.loc[keep].notna().sum(axis=1), n_pos=(Wz.loc[keep] > 0).sum(axis=1)),
                                       index=keep).sort_values('z', ascending=False)
F8 = full[('model', 8)]
assert np.allclose(F8.z.values, T2.loc[F8.index].z.values) and np.allclose(F8.q.values, T2.loc[F8.index].q.values)
D = int(pd.read_csv(f'{SRC["dl"]["summ"]}/discoveries.csv').query('input == "model" and min_sections == 8').disc.iloc[0])
assert int((F8.q < 0.05).sum()) == D
Wn = df[df.input == 'norm'].pivot_table(index='hyp', columns='sec', values='z')
top = F8.head(10)
rows, npos_m, npos_n, ntot = [], 0, 0, 0
for h, r in top.iterrows():
    l, b = h.split(' @ ')
    wn = Wn.loc[h]; n = int(r.n_sec); assert int(wn.notna().sum()) == n
    pn = int((wn > 0).sum()); npos_m += int(r.n_pos); npos_n += pn; ntot += n
    alld = 'yes' if r.all_groups else ('yes$^{a}$' if r.all_tested else 'no')
    rows.append(f'{lr(l)} & {bnd(b)} & {r.z:.2f} & {r.min_group_z:.2f} & {fq(r.q)} & {alld} & {int(r.n_pos)}/{n} & {pn}/{n} \\\\')
put('dl-top-pos-model', npos_m, f'{R}/interface_v2/run2'); put('dl-top-pos-norm', npos_n, f'{R}/interface_v2/run2')
put('dl-top-tot', ntot, f'{R}/interface_v2/run2')
# leading hypotheses quoted in the text
F1 = full[('model', 1)]
H52, H51 = 'NPTX2-NPTXR @ Layer5/Layer6', 'NPTX1-NPTXR @ Layer5/Layer6'
for k, h in [('nptx2', H52), ('nptx1', H51)]:
    put(f'dl-{k}-z', f'{F8.loc[h].z:.1f}', f'{SRC["dl"]["summ"]}/table2.csv')
    put(f'dl-{k}-minz', f'{F8.loc[h].min_group_z:.1f}', f'{SRC["dl"]["summ"]}/table2.csv')
    put(f'dl-{k}-rank1', int(list(F1.index).index(h)) + 1, f'{R}/interface_v2/run2')
    assert F1.loc[h].q < 1e-4
put('dl-top-full-n', max(int(V['dl-nptx2-rank1']), int(V['dl-nptx1-rank1'])), f'{R}/interface_v2/run2')
first = F1.index[0]; put('dl-full-first', lr(first.split(' @ ')[0]).replace('--', '}--\\textit{').join(['\\textit{', '}']),
                         f'{R}/interface_v2/run2')
put('dl-full-first-bnd', bnd(first.split(' @ ')[1]), f'{R}/interface_v2/run2')
put('dl-full-first-nsec', int(F1.loc[first].n_sec), f'{R}/interface_v2/run2')
put('dl-full-first-ngrp', int(F1.loc[first].n_groups), f'{R}/interface_v2/run2')
put('dl-nptx2-l23-qfull', f'{F1.loc["NPTX2-NPTXR @ Layer2/Layer3"].q:.3f}', f'{R}/interface_v2/run2')
put('dl-nptx1-l6wm-q', f'{F8.loc["NPTX1-NPTXR @ Layer6/WM"].q:.3f}', f'{SRC["dl"]["summ"]}/table2.csv')
for k, h in [('nptx1-l56', H51), ('calm1-l56', 'CALM1-PDE1A @ Layer5/Layer6'), ('calm3-l56', 'CALM3-PDE1A @ Layer5/Layer6')]:
    put(f'dl-qj-{k}', f'{T2.loc[h].q_partner_joint:.3f}' if T2.loc[h].q_partner_joint < 0.1 else f'{T2.loc[h].q_partner_joint:.2f}',
        f'{SRC["dl"]["summ"]}/table2.csv')
# normalised input: its discoveries in the >= 8 family (Table S7) and its top point in Figure 5D
N8 = full[('norm', 8)]
s7 = []
for inp, Fx in (('model', F8), ('norm', N8)):
    for h, r in Fx[Fx.q < 0.05].iterrows():
        l, b = h.split(' @ ')
        qs = f'{r.q:.1e}'.replace('e-0', 'e-') if r.q < 1e-3 else f'{r.q:.3f}'
        s7.append(f'{LABEL[inp]} & {lr(l)} & {bnd(b)} & {r.z:.2f} & {r.min_group_z:.2f} & {qs} & '
                  f'{"yes" if r.all_tested else "no"} & {fq(T2.loc[h].q_partner_joint)} \\\\' if inp == 'model' else
                  f'{LABEL[inp]} & {lr(l)} & {bnd(b)} & {r.z:.2f} & {r.min_group_z:.2f} & {qs} & '
                  f'{"yes" if r.all_tested else "no"} & -- \\\\')
assert int((N8.q < 0.05).sum()) == int(V['dl-disc-norm-8'])

# ---------------------------------------------------------------- decoys (Supplementary Table S13) and decoy rank
s13, s14 = [], []
for ds, s in SRC.items():
    dd = pd.read_csv(f'{s["decoy"]}/discoveries.csv'); sz = pd.read_csv(f'{s["decoy"]}/section_z.csv')
    se = pd.read_csv(f'{s["decoy"]}/serial_agreement_EXPLORATORY.csv'); assert (se.status == 'ok').all()
    assert (dd.status == 'ok').all()
    sem = se.groupby(['input', 'kind']).rho.mean()
    # serial agreement on real pairs must equal the run2 summary (same scan)
    for inp in LABEL:
        assert abs(sem[(inp, 'real')] - P[ds].query('z == "z" and input == @inp').rho.mean()) < 1e-12, (ds, inp)
    Wd = se[se.kind == 'decoy'].pivot(index='pair', columns='input', values='rho')
    for o in ('norm', 'smooth_r', 'magic', 'scvi'):
        d = (Wd['model'] - Wd[o]).dropna(); assert (d != 0).all()
        put(f'{ds}-dec-win-{o}', int((d > 0).sum()), f'{s["decoy"]}/serial_agreement_EXPLORATORY.csv')
    s13.append(f'\\multicolumn{{9}}{{l}}{{\\textbf{{{DSNAME[ds]}}}}} \\\\')
    for inp in LABEL:
        z = sz.set_index(['input', 'kind'])
        f8 = dd.set_index(['input', 'kind', 'min_sections'])
        cells = [f'{sem[(inp, k)]:.2f}' for k in ('real', 'decoy')]
        cells += [f'{z.loc[(inp, k)].frac_gt_1645:.3f}' for k in ('real', 'decoy')]
        for k in ('real', 'decoy'):
            r = f8.loc[(inp, k, 8)]; cells.append(f'{int(r.disc):,}/{int(r.n_hyp):,} ({100 * r.frac_disc:.1f}\\%)')
        cells += [f'{f8.loc[(inp, k, 8)].sd_combined_z:.2f}' for k in ('real', 'decoy')]
        s13.append(f'\\quad {LABEL[inp]} & ' + ' & '.join(cells) + ' \\\\')
    s14.append(f'\\multicolumn{{11}}{{l}}{{\\textbf{{{DSNAME[ds]}}}}} \\\\')
    zz = sz.set_index(['input', 'kind'])
    for inp in LABEL:
        c = []
        for k in ('real', 'decoy'):
            r = zz.loc[(inp, k)]
            c += [f'{int(r.n):,}', f'{r["mean"]:.3f}'.replace('-0.000', '0.000'), f'{r.sd:.3f}', f'{r.frac_gt_1645:.3f}',
                  f'{r.frac_gt_2326:.3f}']
        s14.append(f'\\quad {LABEL[inp]} & ' + ' & '.join(c) + ' \\\\')
    for inp in LABEL:
        put(f'{ds}-dec-ser-{inp}', r2(sem[(inp, 'decoy')]), f'{s["decoy"]}/serial_agreement_EXPLORATORY.csv')
    r8 = dd.set_index(['input', 'kind', 'min_sections'])
    for k in ('real', 'decoy'):
        put(f'{ds}-dec-frac8-{k}', f'{100 * r8.loc[("model", k, 8)].frac_disc:.1f}', f'{s["decoy"]}/discoveries.csv')
    put(f'{ds}-dec-nhyp8', f'{int(r8.loc[("model", "decoy", 8)].n_hyp):,}', f'{s["decoy"]}/discoveries.csv')
ZA = pd.concat([pd.read_csv(f'{s["decoy"]}/section_z.csv') for s in SRC.values()])        # ranges quoted in Note 13
ZSRC = f'{R}/interface_v2/run2_decoy_summary_20261212-141145/section_z.csv'                  # (and the two other datasets)
assert len(ZA) == 3 * 2 * len(LABEL)
for col, key, f in (('sd', 'zsd', '{:.2f}'), ('frac_gt_1645', 'zf1645', '{:.1%}'), ('frac_gt_2326', 'zf2326', '{:.1%}')):
    put(f'dec-{key}-min', f.format(ZA[col].min()).replace('%', '\\%'), ZSRC)
    put(f'dec-{key}-max', f.format(ZA[col].max()).replace('%', '\\%'), ZSRC)
put('dec-zmean-min', f'{ZA["mean"].min():.3f}'.replace('-', '$-$'), ZSRC)
put('dec-zmean-max', f'{ZA["mean"].max():.3f}'.replace('-', '$-$'), ZSRC)
rk = pd.read_csv(f'{RANK}/rank.csv').query('dataset == "dlpfc" and input == "model"')
dist = pd.read_csv(f'{RANK}/decoy_dist.csv').query('input == "model"').set_index(['dataset', 'min_sections'])
for mn in (1, 4, 8):
    x = rk[rk.min_sections == mn].set_index('hyp')
    for k, h in [('nptx2', H52), ('nptx1', H51)]:
        put(f'dl-rank-{k}-ge-{mn}', int(x.loc[h].decoys_ge), f'{RANK}/rank.csv')
        put(f'dl-rank-{k}-emp-{mn}', f'{x.loc[h].emp:.2g}', f'{RANK}/rank.csv')
    put(f'dl-rank-ndecoy-{mn}', f'{int(x.n_decoy.iloc[0]):,}', f'{RANK}/rank.csv')
for ds, s in SRC.items():                                    # SD (ddof=1) of the combined z of decoys, >= 8 family
    r = pd.read_csv(f'{s["decoy"]}/discoveries.csv').set_index(['input', 'kind', 'min_sections']).loc[('model', 'decoy', 8)]
    put(f'{ds}-decoy-sd8', f'{r.sd_combined_z:.2f}', f'{s["decoy"]}/discoveries.csv')
assert abs(dist.loc[('dlpfc', 8)].sd - float(V['dl-decoy-sd8'])) < 0.006      # the rank file agrees on DLPFC

# ---------------------------------------------------------------- Supplementary Table S12
s12 = []
for inp in LABEL:
    c = []
    for ds in SRC:
        c += [V[f'{ds}-ser-{inp}'], V[f'{ds}-pair-{inp}'], V[f'{ds}-pmin-{inp}']]
    s12.append(f'{LABEL[inp]} & ' + ' & '.join(c) + ' \\\\')
s12.append('\\midrule')
for o, nm in (('magic', 'MAGIC'), ('scvi', 'scVI')):
    c = []
    for ds in SRC:
        n = V[f'{ds}-npairs']; c += [f'{V[f"{ds}-{t}win-{o}"]}/{n}' for t in ('ser', 'pair', 'pmin')]
    s12.append(f'stCCC higher than {nm} (pairs) & ' + ' & '.join(c) + ' \\\\')
s12.append('\\midrule')
for inp in ('model', 'magic', 'scvi', 'norm'):
    c = []
    for ds in SRC:
        c += [V[f'{ds}-disc-{inp}-8'], '--', V[f'{ds}-discj-{inp}-8']]
    s12.append(f'Discoveries, {LABEL[inp]} & ' + ' & '.join(c) + ' \\\\')


# ---------------------------------------------------------------- write
def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]


HDR = ('% GENERATED by experiments/paper_numbers_v2.py -- do not edit by hand; rerun the script.\n'
       f'% script sha256 {sha(os.path.abspath(__file__))}; sources: v2 interface scan run2 summaries (see numbers_v2.tex)\n')


PENDING = {}


def write(fn, text):                                         # collected first, written together at the end
    p = os.path.realpath(f'{OUT}/{fn}')
    assert os.path.dirname(p) == OUT, f'refusing to write outside paper/sections: {p}'
    PENDING[p] = HDR + text


src_files = sorted({v for v in SRCOF.values()})
nums = ['% sources:'] + [f'%   {f}' for f in src_files]
nums += ['\\makeatletter',
         '\\providecommand{\\nvdef}[2]{\\expandafter\\def\\csname nv@#1\\endcsname{#2}}',
         '\\providecommand{\\nv}[1]{\\ifcsname nv@#1\\endcsname\\csname nv@#1\\endcsname\\else'
         '\\errmessage{numbers_v2: unknown key #1}\\fi}',
         '\\makeatother']
for k in sorted(V):
    nums.append(f'\\nvdef{{{k}}}{{{V[k]}}}')
write('numbers_v2.tex', '\n'.join(nums) + '\n')
write('tab_interface_v2.tex', '\n'.join(rows) + '\n\\bottomrule\n')   # \bottomrule inside: \input cannot precede \noalign
write('supp_interface.tex', '\\begin{tabular}{lllrrrcr}\n\\toprule\n'
      'Input & LR pair & Boundary & Donor $z$ & Min & $q$ & All donors & $q_{\\mathrm{swap}}$ \\\\\n\\midrule\n'
      + '\n'.join(s7) + '\n\\bottomrule\n\\end{tabular}\n')
write('supp_pairspec.tex', '\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n'
      ' & \\multicolumn{3}{c}{DLPFC} & \\multicolumn{3}{c}{MERFISH} & \\multicolumn{3}{c}{Breast cancer} \\\\\n'
      '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n'
      'Input & Matched & Pooled & Both & Matched & Pooled & Both & Matched & Pooled & Both \\\\\n\\midrule\n'
      + '\n'.join(s12) + '\n\\bottomrule\n\\end{tabular}\n')
write('supp_decoy.tex', '\\begin{tabular}{lrrrrrrrr}\n\\toprule\n'
      ' & \\multicolumn{2}{c}{Serial agreement} & \\multicolumn{2}{c}{Section $z>1.645$} & '
      '\\multicolumn{2}{c}{Nominal discoveries ($\\geq$8 sections)} & \\multicolumn{2}{c}{SD of combined $z$} \\\\\n'
      '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n'
      'Input & LR & Random & LR & Random & LR & Random & LR & Random \\\\\n\\midrule\n'
      + '\n'.join(s13) + '\n\\bottomrule\n\\end{tabular}\n')
print(len(V), 'numbers')
write('supp_decoy_z.tex', '\\begin{tabular}{lrrrrrrrrrr}\n\\toprule\n'
      ' & \\multicolumn{5}{c}{Annotated LR pairs} & \\multicolumn{5}{c}{Random non-LR pairs} \\\\\n'
      '\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\n'
      'Input & $n$ & Mean & SD & $>1.645$ & $>2.326$ & $n$ & Mean & SD & $>1.645$ & $>2.326$ \\\\\n\\midrule\n'
      + '\n'.join(s14) + '\n\\bottomrule\n\\end{tabular}\n')
# every value is computed before anything is written; then each file is written to a unique temporary name and renamed
# (each rename is atomic, the set of renames is not: do not run two copies at once)
TMP = {p: f'{p}.{os.getpid()}.tmp' for p in PENDING}
for p, text in PENDING.items():
    with open(TMP[p], 'x') as fh:
        fh.write(text)
for p in PENDING:
    os.replace(TMP[p], p); print('wrote', os.path.relpath(p, NAR))
