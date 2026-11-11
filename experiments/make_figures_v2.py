"""Main-text Figures 5 (fig_interface) and 6 (fig_specificity) from the interface scan used in the paper (v2, run2),
with the plotting code of make_figures.py / make_figures_nar.py unchanged. What is swapped in, all inside a fresh
temporary directory:
  * a symlink overlay of results/ in which interface/sample_*.csv point to results/interface_v2/run2/real_sample_*.csv,
    interface/combined_{model,norm}.csv are recomputed for the >= 8-section family (two-level Stouffer + BH) and checked
    against the run2 summary, and nar_iface_pairs.csv / nar_summary.csv:lrspec come from the run2 summaries
  * panel E/F edge scores on iface_v2.graph (hexagonal first ring) instead of the first 6-NN graph
  * the top ten of Table 2 from the run2 summary
Reads results/ only (dataset subfolders of the overlay are real directories, every write is checked to stay inside the
temporary directory). Writes <out>/fig_interface.{pdf,png} and <out>/fig_specificity.{pdf,png}.
Usage: python make_figures_v2.py [--out DIR]      (default DIR: paper/figures)"""
import os, sys, glob, argparse, tempfile
import numpy as np, pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
HERE = os.path.dirname(os.path.abspath(__file__)); NAR = os.path.dirname(HERE); R = f'{NAR}/results'
sys.path.insert(0, HERE)
V2 = {'': 'interface_v2/run2_summary_20261212-141129', 'abca1/': 'abca1/interface_v2/run2_summary_20261212-142926',
      'her2/': 'her2/interface_v2/run2_summary_20261212-141135'}
ap = argparse.ArgumentParser(); ap.add_argument('--out', default=f'{NAR}/paper/figures'); a = ap.parse_args()
OUTDIR = os.path.realpath(a.out); os.makedirs(OUTDIR, exist_ok=True)
S = os.path.realpath(tempfile.mkdtemp(prefix='stccc_figs_v2_'))
O = f'{S}/res_v2'


def safe(path):
    rp = os.path.realpath(path); assert rp.startswith(S + '/'), f'refusing to write outside the temporary directory: {rp}'
    return path


# ------------------------------------------------------------------ overlay of results/ (Figure 6 inputs)
SUB = [p.rstrip('/') for p in V2 if p]
for pre in V2:
    d = f'{O}/{pre}'; os.makedirs(d, exist_ok=True); safe(d + '/x')
    for b in os.listdir(f'{R}/{pre}'):
        if b in ('nar_iface_pairs.csv', 'nar_summary.csv') or (pre == '' and b in SUB) or os.path.lexists(f'{d}/{b}'):
            continue
        os.symlink(f'{R}/{pre}{b}', f'{d}/{b}')
for pre, v2 in V2.items():
    old = pd.read_csv(f'{R}/{pre}nar_iface_pairs.csv'); b = pd.read_csv(f'{R}/{v2}/pairs.csv')
    b = b[b.z == 'z'].copy(); b['input'] = b.input.replace({'norm': 'norm_r'})
    b = b[b.input.isin(old.input.unique())][['input', 'pair', 'group', 'rho']]
    assert set(b.input) == set(old.input) and len(b) == len(old) and b.rho.notna().all(), pre
    assert set(zip(old.input, old.pair)) == set(zip(b.input, b.pair))
    b.to_csv(safe(f'{O}/{pre}nar_iface_pairs.csv'), index=False)
    s = pd.read_csv(f'{R}/{pre}nar_summary.csv').set_index('method')
    s['lrspec'] = b.groupby('input').rho.mean().reindex(s.index)
    s.reset_index().to_csv(safe(f'{O}/{pre}nar_summary.csv'), index=False)

# ------------------------------------------------------------------ interface overlay (Figure 5 inputs)
SUMM = f'{R}/{V2[""]}'
I = f'{O}/interface'
if os.path.islink(I):
    os.unlink(I)                                             # removes the link only, never its target
os.makedirs(I, exist_ok=True); safe(I + '/x')
files = sorted(glob.glob(f'{R}/interface_v2/run2/real_sample_*.csv')); assert len(files) == 12
for f in files:
    os.symlink(f, f'{I}/' + os.path.basename(f).replace('real_', ''))
import make_figures_extra as mfe, make_figures as mf, make_figures_nar as mn, iface_v2
DONOR = mfe.DONOR
df = pd.concat([pd.read_csv(f) for f in files]); df['sec'] = df['sample'].str[-6:].astype(int)
df['hyp'] = df.ligand + '-' + df.receptor + ' @ ' + df.boundary
for inp in ('model', 'norm'):
    W = df[df.input == inp].pivot_table(index='hyp', columns='sec', values='z'); V = W[W.notna().sum(1) >= 8]
    cols = {k: [c for c in V if DONOR(c) == k] for k in ['Br5292', 'Br5595', 'Br8100']}
    dz = pd.concat({k: (V[c].sum(1) / np.sqrt(V[c].notna().sum(1))).where(V[c].notna().sum(1) > 0) for k, c in cols.items()}, axis=1)
    z = dz.sum(1) / np.sqrt(dz.notna().sum(1)); p = norm.sf(z); q = multipletests(p, method='fdr_bh')[1]
    C = pd.DataFrame(dict(hyp=V.index, stouffer=z.values, donor_z=z.values, p=p, q=q, min_donor_z=dz.min(1).values)).sort_values('q')
    C.to_csv(safe(f'{I}/combined_{inp}.csv'), index=False)
    if inp == 'model':
        T = pd.read_csv(f'{SUMM}/table2.csv').set_index('hyp'); m = C.set_index('hyp').loc[T.index]
        assert np.allclose(m.donor_z, T.z) and np.allclose(m.q, T.q), 'combined differs from table2.csv'
Dsum = pd.read_csv(f'{SUMM}/discoveries.csv')
T10 = pd.read_csv(f'{SUMM}/table2.csv').head(10)
TOP = [(h.split(' @ ')[0].split('-')[0], h.split(' @ ')[0].split('-')[1], h.split(' @ ')[1]) for h in T10.hyp]


def edge_scores_v2(s, lig, rec):
    X, genes, xy, y = mfe.load(s); gi = {}
    for i, g in enumerate(genes):
        gi.setdefault(g, i)
    lib = X.sum(1); per10k = lambda E: np.log1p(E / E.sum(1, keepdims=True) * 1e4)
    ei, ej = iface_v2.graph(xy, 'dlpfc', 6)
    ll = np.log(lib + 1.0); D = np.stack([np.ones(len(ei)), ll[ei] + ll[ej], np.abs(ll[ei] - ll[ej])], 1); Dp = np.linalg.pinv(D)
    out = {}
    for name, E in [('model', per10k(np.load(f'{R}/denoised/sample_{s}.npy').astype('float64'))), ('norm', per10k(X))]:
        L, Rr = E[:, gi[lig]], E[:, gi[rec]]
        yv = np.log1p(L[ei] * Rr[ej] + L[ej] * Rr[ei]); yv = yv - D @ (Dp @ yv)
        sv = np.zeros(len(xy)); n = np.zeros(len(xy)); np.add.at(sv, ei, yv); np.add.at(sv, ej, yv); np.add.at(n, ei, 1); np.add.at(n, ej, 1)
        out[name] = sv / np.maximum(n, 1); out[name + '_edge'] = yv
    return xy, y, ei, ej, out


mf.RES = O; mf.OUT = OUTDIR; mf.TOP = TOP; mf.edge_scores = edge_scores_v2
_, A, Dd = mf.interface_stats()
for inp in ('model', 'norm'):
    got = Dd[Dd.inp == inp].set_index('mn').d.to_dict(); want = Dsum[Dsum.input == inp].set_index('min_sections').disc.to_dict()
    assert got == want, (inp, got, want)
mf.fig_interface()
mn.RES = O; mn.OUT = OUTDIR; mn.fig_specificity()
print('wrote fig_interface and fig_specificity to', OUTDIR, '(temporary overlay', S, ')')
