"""Attribution check for the v1 -> v2 change in MERFISH serial agreement (diagnostic; Supplementary Note 10).

Observed: from v1 (paper) to v2 (run2), MERFISH serial agreement of MAGIC rose in 12/12 serial pairs (mean +0.042) and of
scVI in 10/12, while stCCC changed by -0.003; stCCC's lead over MAGIC fell from 11/12 to 9/12 pairs.  For MERFISH, v1 -> v2
changed (a) the graph: v1 kept directed kNN edges with ei < ej (interface_scan.py:60-61), v2 takes the symmetrised union;
(b) the null sampling (v1: draws per (pair, boundary); v2: one set per pair shared across boundaries, other RNG stream).
This script holds everything else at v2 (iface_v2.py functions, imported) and compares the two graphs under ONE fixed new
both-genes null sequence per seed (the same draws for both graphs = paired design), for the main both-genes-replaced z and
the inputs model / magic / scvi, null seeds 0 and 1 (two seeds: a rough Monte Carlo reference only).  It does NOT reproduce
run2's random sequence (run2 consumed one-gene draws first), so v2_s0 matches run2 only up to Monte Carlo noise
(test on sample_24: r = 0.992-0.995 between v2_s0 z and run2 z).
  graph v2 : iface_v2.graph (symmetrised kNN union; self excluded by index)
  graph v1 : interface_scan.py lines 60-61 verbatim (directed kNN, keep ei < ej; drops the FIRST neighbour as "self", which
             differs from index-based exclusion where coordinates are duplicated: 9 MERFISH sections have one duplicated
             coordinate row).  So v1 vs v2 here = ei<ej filtering + symmetrisation + that self-neighbour detail.
Added after the run2 MERFISH result was seen; all 24 sections, both graphs, both seeds and all three inputs are reported;
no seed or graph is picked by result.
Writes RESULTS/interface_v2/run4_graphcheck/z_<graph>_s<seed>_<sample>.csv and done_<sample>.json (written last, after all
four CSVs are complete; CSVs are written as .part and renamed).  Diagnostic only; nominal, uncalibrated.
Usage: STCCC_DATASET=abca1 python iface_v2_graphcheck.py --samples sample_X [...]"""
import os, sys, argparse, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from iface_v2 import NNULL, per10k, load_section, lr_db, section_pool, graph, stats, zv
INPUTS, SEEDS, RUN_OUT = ['model', 'magic', 'scvi'], (0, 1), 'run4_graphcheck'


def graph_v1(xy, k):
    from sklearn.neighbors import NearestNeighbors
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy)
    ei = np.repeat(np.arange(len(xy)), k); ej = idx[:, 1:].ravel(); m = ei < ej
    return ei[m], ej[m]


def run(S, D, gname, odir, info):
    DBP = lr_db(D.DB)
    raw, genes, xy, lab = load_section(S, D.DATA)
    gi, P, lrg = section_pool(raw, genes, DBP); lgi = {g: i for i, g in enumerate(lrg)}
    ei, ej = graph(xy, D.NAME, D.SCAN_K) if gname == 'v2' else graph_v1(xy, D.SCAN_K)
    ta, tb = lab[ei], lab[ej]; ll = np.log(raw.sum(1) + 1.0)
    Dm = np.stack([np.ones(len(ei)), ll[ei] + ll[ej], np.abs(ll[ei] - ll[ej])], 1); Dp = np.linalg.pinv(Dm)
    B = []
    for A, Bn in D.BOUNDS:
        bm = ((ta == A) & (tb == Bn)) | ((ta == Bn) & (tb == A)); wm = ((ta == A) & (tb == A)) | ((ta == Bn) & (tb == Bn))
        if bm.sum() >= 30 and wm.sum() >= 30:
            B.append((f'{A}/{Bn}', bm, wm))
    print(S, gname, 'edges', len(ei), 'boundaries', len(B), [int(b[1].sum()) for b in B], flush=True)
    for seed in SEEDS:
        rows = []
        for name in INPUTS if B else []:
            f = f'{D.RESULTS}/denoised/{S}.npy' if name == 'model' else f'{D.RESULTS}/denoised_{name}/{S}.npy'
            E = np.load(f).astype('float64'); E = per10k(E) if name == 'model' else E
            assert E.shape == raw.shape
            Xd = E[:, [gi[g] for g in lrg]]
            dq = pd.Series(pd.qcut(Xd.mean(0), 10, labels=False, duplicates='drop')).fillna(-1).astype(int).values; bydec = {}
            for j, d in enumerate(dq):
                bydec.setdefault(d, []).append(j)
            rng = np.random.default_rng(seed); jobs = []
            for p, (l, r) in enumerate(P):
                a, b = lgi[l], lgi[r]
                jobs.append((a, b)); jobs += list(zip(rng.choice(bydec[dq[a]], NNULL), rng.choice(bydec[dq[b]], NNULL)))
            R = stats(Xd, ei, ej, Dm, Dp, B, np.array(jobs)).reshape(len(B), len(P), 1 + NNULL)
            Z = zv(R[:, :, 0], R[:, :, 1:])
            for t, (bn, bm, _) in enumerate(B):
                for p, (l, r) in enumerate(P):
                    rows.append(dict(sample=S, input=name, boundary=bn, ligand=l, receptor=r, graph=gname, seed=seed,
                                     z=Z[t, p], n_bedges=int(bm.sum()), n_edges=len(ei)))
        fn = f'{odir}/z_{gname}_s{seed}_{S}.csv'
        with open(fn + '.part', 'x') as fh:
            pd.DataFrame(rows, columns=['sample', 'input', 'boundary', 'ligand', 'receptor', 'graph', 'seed', 'z', 'n_bedges',
                                        'n_edges']).to_csv(fh, index=False)
        assert not os.path.exists(fn); os.rename(fn + '.part', fn)
        info[f'{gname}_s{seed}'] = dict(rows=len(rows), expected=len(INPUTS) * len(B) * len(P) if B else 0,
                                        not_testable=int(sum(not np.isfinite(r['z']) for r in rows)))
        assert info[f'{gname}_s{seed}']['rows'] == info[f'{gname}_s{seed}']['expected']
    info[f'{gname}_graph'] = dict(edges=int(len(ei)), boundaries={b[0]: int(b[1].sum()) for b in B}, pairs=len(P))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--samples', nargs='+', required=True); a = ap.parse_args()
    import datasets
    from rel_common import DB
    datasets.DB = DB
    import json, hashlib, subprocess
    assert datasets.NAME == 'abca1', 'diagnostic is for MERFISH (abca1) only'
    odir = os.environ.get('IFACE_GC_TEST_ODIR') or f'{datasets.RESULTS}/interface_v2/{RUN_OUT}'; os.makedirs(odir, exist_ok=True)
    for s in a.samples:                                    # fail early on any path conflict
        for fn in [f'z_{g}_s{sd}_{s}.csv' for g in ('v1', 'v2') for sd in SEEDS] + [f'done_{s}.json']:
            assert not os.path.exists(f'{odir}/{fn}') and not os.path.exists(f'{odir}/{fn}.part'), f'exists: {fn}'
    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    inp = lambda s, n: f'{datasets.RESULTS}/denoised/{s}.npy' if n == 'model' else f'{datasets.RESULTS}/denoised_{n}/{s}.npy'
    for s in a.samples:
        m2 = json.load(open(f'{datasets.RESULTS}/interface_v2/run2/manifest_{s}.json'))      # same inputs as run2
        assert (m2['dataset'], m2['sample'], m2['completion']) == ('abca1', s, 'done'), ('run2 manifest', s)
        from v2_provenance import same_code
        assert m2['sha256']['lr_resource'] == sha(DB) and same_code('datasets_py', m2['sha256']['datasets_py'], sha(os.path.join(HERE, 'datasets.py')))
        assert same_code('script', m2['sha256']['script'], sha(os.path.join(HERE, 'iface_v2.py')))
        assert m2['sha256']['counts_h5ad'] == sha(f'{datasets.DATA}/{s}_with_graph.h5ad') and m2['sha256']['labels'] == sha(f'{datasets.DATA}/{s}_labels.npy')
        assert all(m2['sha256']['inputs'][n] == sha(inp(s, n)) for n in INPUTS), ('input differs from run2', s)
        info = dict(sample=s, dataset='abca1', run=RUN_OUT, seeds=list(SEEDS), inputs=INPUTS, n_null=NNULL,
                    sha256=dict(script=sha(os.path.abspath(__file__)), iface_v2=sha(os.path.join(HERE, 'iface_v2.py')),
                                inputs_match_run2=True), git_head=subprocess.run(['git', '-C', HERE, 'rev-parse', 'HEAD'],
                                capture_output=True, text=True).stdout.strip(), numpy=np.__version__, pandas=pd.__version__)
        for g in ('v1', 'v2'):
            run(s, datasets, g, odir, info)
        info['completion'] = 'done'
        with open(f'{odir}/done_{s}.json', 'x') as fh:
            json.dump(info, fh, indent=1)
    print('finished OK')
