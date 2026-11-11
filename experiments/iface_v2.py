"""Interface scan v2 (the laminar-interface scan reported in the manuscript).

Identical to interface_scan.py / iface_pairspec.py in LR pairs, edge score, depth residualisation, boundaries,
expression-decile null (200 draws) and z, except:
  (1) graph: undirected and symmetric, each edge once.
      dlpfc : first-ring neighbours of the Visium hexagonal lattice. obsm['spatial'] holds array (row, col) indices, so
              they are mapped to x = col, y = row*sqrt(3) (col = the axis with the larger range: Visium array_col 0-127,
              array_row 0-77) and spots at distance 2 are joined.  (v1 used a 6-NN graph on the raw indices, in which ~17% of
              edges join spots two rows apart, then kept only directed edges with ei < ej.)
      abca1, her2 : union of the k-NN relation (k = SCAN_K), symmetrised (v1: directed edges with ei < ej only).
  (2) nulls per real pair, drawn once per pair and shared across boundaries:
        z       : both genes replaced (200 draws)                         -> main scan
        z_lkept : ligand kept, receptor replaced (200)  z_rkept : receptor kept, ligand replaced (200)
        z_pair  : the two one-gene sets pooled (400), as in iface_pairspec.py;  z_pmin = min(z_lkept, z_rkept), descriptive only
      One-gene nulls exclude the pair's own genes (iface_pairspec); the both-gene null draws from the full deciles (interface_scan).
      A null without candidates or with zero variance gives NaN (not testable). Empirical exceedance counts are saved too.
  (3) decoys, only with --decoy (Supplementary Note 13: a DESCRIPTIVE check of how often expression-matched random
      gene pairs pass the same scan; no calibration / FDR claims):
      U = union of the sections' LR gene pools; candidates = every ordered pair of distinct U genes that is not an LR pair
      of the resource in either orientation; min(20,000, #candidates) drawn without replacement (seed 1) in a fixed order
      (MERFISH: |U| = 103, so fewer than 20,000 exist and all are kept in shuffled order); in a section the first 2,000
      decoys with both genes in that section's pool are tested exactly like a real pair (both-genes-replaced null, 200).
  Testability: a z is NaN when its null has no candidate gene or zero variance; *_ok flags and exceedance counts follow the
      finite z per boundary (exceed* = NaN where the z is not testable).
Rates are read from results; no model is retrained.
Writes RESULTS/interface_v2/<run>/{real,decoy}_<sample>.csv and manifest_<sample>.json (exclusive create; never overwrites).
All outputs are uncalibrated / exploratory scan scores.
Usage: STCCC_DATASET=<dlpfc|abca1|her2> python iface_v2.py --samples sample_X [...] [--check] [--decoy]"""
import os, sys, argparse, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
NNULL, FRAC, NDEC_UNIV, NDEC_MAX, CHUNK = 200, 0.02, 20000, 2000, 1500
REAL_INPUTS = ['model', 'norm', 'smooth_r', 'magic', 'scvi', 'noCCC', 'noGate', 'lr_noGate', 'magic_sp', 'model_xnbr', 'model_xall']
DECOY_INPUTS = ['model', 'norm', 'smooth_r', 'magic', 'scvi']
DCOLS = ['sample', 'input', 'boundary', 'ligand', 'receptor', 'stat', 'z', 'z_status', 'null_sd', 'exceed', 'n_null', 'n_bedges']
COLS = ['sample', 'input', 'boundary', 'ligand', 'receptor', 'stat', 'z', 'z_lkept', 'z_rkept', 'z_pair', 'z_pmin', 'lkept_ok',
        'rkept_ok', 'lkept_status', 'rkept_status', 'z_status', 'null_sd', 'exceed', 'exceed_lkept', 'exceed_rkept', 'n_null', 'n_bedges']


def per10k(E):
    return np.log1p(E / (E.sum(1, keepdims=True) + 1e-12) * 1e4)


def load_section(S, DATA):
    import scanpy as sc
    ad = sc.read_h5ad(f'{DATA}/{S}_with_graph.h5ad')
    raw = np.rint(ad.X.toarray() if hasattr(ad.X, 'toarray') else np.asarray(ad.X)).astype('float64')
    lab = np.array([str(v) for v in np.load(f'{DATA}/{S}_labels.npy', allow_pickle=True)])
    return raw, list(ad.var_names), np.asarray(ad.obsm['spatial'], 'float64'), lab


def lr_db(DB):
    db = pd.read_csv(DB)
    return sorted({(s, t) for s, t in zip(db['source'], db['target']) if isinstance(s, str) and isinstance(t, str) and s != t})


def section_pool(raw, genes, DBP):
    """As interface_scan.scan: gene index (first occurrence), LR pairs with both genes detected in >= 2% of spots, pool."""
    gi = {}
    for i, g in enumerate(genes):
        gi.setdefault(g, i)
    frac = (raw > 0).mean(0); expressed = {g for g in gi if frac[gi[g]] >= FRAC}
    P = [(s, t) for s, t in DBP if s in expressed and t in expressed]
    lrg = sorted({g for p in P for g in p})
    return gi, P, lrg


def graph(xy, name, k):
    from sklearn.neighbors import NearestNeighbors
    if name == 'dlpfc':
        # Visium array indices: array_col spans 0-127 and same-row neighbours are col +- 2; array_row spans 0-77.
        # The column is the axis with the larger range; (row + col) is even for every spot.
        c = int(np.ptp(xy[:, 1]) > np.ptp(xy[:, 0])); r = 1 - c
        assert np.ptp(xy[:, c]) <= 127 and np.ptp(xy[:, r]) <= 77 and ((xy[:, 0] + xy[:, 1]) % 2 == 0).all()
        Q = np.c_[xy[:, c], xy[:, r] * np.sqrt(3)]
        nb = NearestNeighbors(radius=2.01).fit(Q).radius_neighbors(Q, return_distance=False)
        deg = np.array([len(x) - 1 for x in nb]); assert deg.max() <= 6
        E = {(i, j) for i, n in enumerate(nb) for j in n if i < j}
    else:
        _, idx = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy)
        E = {(min(i, j), max(i, j)) for i, row in enumerate(idx) for j in [x for x in row if x != i][:k]}   # self excluded by index
    E = np.array(sorted(E))
    return E[:, 0], E[:, 1]


def decoy_universe(D):
    """Fixed decoy list for a dataset: union U of the sections' LR gene pools, 20,000 random non-LR gene pairs (seed 1)."""
    DBP = lr_db(D.DB); lr = set(DBP) | {(t, s) for s, t in DBP}
    U = set()
    for s in D.SECTIONS:
        raw, genes, _, _ = load_section(f'sample_{s}', D.DATA); U |= set(section_pool(raw, genes, DBP)[2])
    U = sorted(U)
    cand = [(a, b) for a in U for b in U if a != b and (a, b) not in lr]          # every legal ordered pair, sorted
    take = np.random.default_rng(1).permutation(len(cand))[:min(NDEC_UNIV, len(cand))]   # without replacement, seed 1
    return [cand[i] for i in take], U, len(cand)


def stats(Xd, ei, ej, Dm, Dp, B, J):
    """Boundary statistic for every job (columns of Xd: ligand idx J[:,0], receptor idx J[:,1]).
    mean_boundary(resid(Y)) - mean_within(resid(Y)) is linear in Y, so it is one matrix W' = W - (W Dm) Dp applied to Y."""
    W = np.zeros((len(B), len(ei)))
    for t, (_, bm, wm) in enumerate(B):
        W[t, bm] += 1.0 / bm.sum(); W[t, wm] -= 1.0 / wm.sum()
    W = W - (W @ Dm) @ Dp
    st = np.zeros((len(B), len(J))); XI, XJ = Xd[ei], Xd[ej]
    for c in range(0, len(J), CHUNK):
        a, b = J[c:c + CHUNK, 0], J[c:c + CHUNK, 1]
        st[:, c:c + CHUNK] = W @ np.log1p(XI[:, a] * XJ[:, b] + XJ[:, a] * XI[:, b])
    return st


def zv(obs, n):
    """z of obs against null samples n (last axis); NaN where the null has zero variance (not testable)."""
    sd = n.std(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(sd > 1e-12, (obs - n.mean(-1)) / np.where(sd > 1e-12, sd, 1.0), np.nan)


def run(S, D, DEC, odir, check=False):
    """DEC: decoy list, or [] to skip decoys."""
    DBP = lr_db(D.DB)
    raw, genes, xy, lab = load_section(S, D.DATA)
    gi, P, lrg = section_pool(raw, genes, DBP); lgi = {g: i for i, g in enumerate(lrg)}
    ei, ej = graph(xy, D.NAME, D.SCAN_K)
    ta, tb = lab[ei], lab[ej]; ll = np.log(raw.sum(1) + 1.0)
    Dm = np.stack([np.ones(len(ei)), ll[ei] + ll[ej], np.abs(ll[ei] - ll[ej])], 1); Dp = np.linalg.pinv(Dm)
    B = []
    for A, Bn in D.BOUNDS:
        bm = ((ta == A) & (tb == Bn)) | ((ta == Bn) & (tb == A)); wm = ((ta == A) & (tb == A)) | ((ta == Bn) & (tb == Bn))
        if bm.sum() >= 30 and wm.sum() >= 30:
            B.append((f'{A}/{Bn}', bm, wm))
    pool = set(lrg); dec = [p for p in DEC if p[0] in pool and p[1] in pool][:NDEC_MAX]
    print(S, D.NAME, 'spots', len(xy), 'edges', len(ei), 'mean degree %.2f' % (2 * len(ei) / len(xy)), 'pairs', len(P),
          'pool', len(lrg), 'boundaries', len(B), 'decoys', len(dec), flush=True)
    info = dict(decoys_in_section=len(dec), decoys_tested_finite={})
    if check:
        return 'check', info
    if not B:                                          # header-only table; status recorded in the manifest
        with open(f'{odir}/real_{S}.csv', 'x') as fh:
            pd.DataFrame(columns=COLS).to_csv(fh, index=False)
        return 'no_eligible_boundary', info
    real, drows = [], []; ntest = info['decoys_tested_finite']
    for name in REAL_INPUTS:
        f = f'{D.RESULTS}/denoised/{S}.npy' if name == 'model' else f'{D.RESULTS}/denoised_{name}/{S}.npy'
        if name == 'norm':
            E = per10k(raw)
        elif os.path.exists(f):
            E = np.load(f).astype('float64'); E = per10k(E) if name == 'model' else E
        else:
            raise FileNotFoundError(f'required input missing: {f}')
        assert E.shape == raw.shape, (name, E.shape, raw.shape)
        Xd = E[:, [gi[g] for g in lrg]]
        dq = pd.Series(pd.qcut(Xd.mean(0), 10, labels=False, duplicates='drop')).fillna(-1).astype(int).values; bydec = {}
        for j, d in enumerate(dq):
            bydec.setdefault(d, []).append(j)
        rng = np.random.default_rng(0)

        def draw(j, avoid=()):
            """NNULL genes from the decile of j (with replacement), excluding `avoid`; None if no candidate (not testable)."""
            pl = [x for x in bydec[dq[j]] if x not in avoid]
            return rng.choice(pl, NNULL) if pl else None
        jobs = []                                     # (item, kind, ligand idx, receptor idx); kind 0 obs, 1 receptor
        bad = np.zeros((len(P), 3), bool)            # one-gene / both-gene nulls without candidates
        for p, (l, r) in enumerate(P):                # replaced, 2 ligand replaced, 3 both replaced
            a, b = lgi[l], lgi[r]
            jobs.append((p, 0, a, b))
            xr, xl = draw(b, {a, b}), draw(a, {a, b})                     # one-gene nulls: partner excludes the pair (iface_pairspec)
            ya, yb = draw(a), draw(b)                                    # both-gene null: full decile (interface_scan)
            bad[p] = [xr is None, xl is None, False]
            xr = np.full(NNULL, b) if xr is None else xr; xl = np.full(NNULL, a) if xl is None else xl
            jobs += [(p, 1, a, x) for x in xr]
            jobs += [(p, 2, x, b) for x in xl]
            jobs += [(p, 3, x, y) for x, y in zip(ya, yb)]
        J = np.array(jobs); st = stats(Xd, ei, ej, Dm, Dp, B, J[:, 2:])
        R = st.reshape(len(B), len(P), 1 + 3 * NNULL)            # jobs are contiguous per pair: obs, 200 x kind 1, 2, 3
        assert (J[:, 1].reshape(len(P), -1) == np.repeat([0, 1, 2, 3], [1, NNULL, NNULL, NNULL])).all()
        obs = R[:, :, 0]; N1, N2, N3 = R[:, :, 1:1 + NNULL], R[:, :, 1 + NNULL:1 + 2 * NNULL], R[:, :, 1 + 2 * NNULL:]
        Z, ZL, ZR, ZP = zv(obs, N3), zv(obs, N1), zv(obs, N2), zv(obs, R[:, :, 1:1 + 2 * NNULL])
        ZL[:, bad[:, 0]] = np.nan; ZR[:, bad[:, 1]] = np.nan; ZP[:, bad[:, 0] | bad[:, 1]] = np.nan
        ex = lambda N, Zc: np.where(np.isfinite(Zc), (N >= obs[..., None]).sum(-1), np.nan)   # NaN where not testable
        E3, E1, E2 = ex(N3, Z), ex(N1, ZL), ex(N2, ZR)
        for t, (bn, bm, _) in enumerate(B):
            for p, (l, r) in enumerate(P):
                why = lambda nocand, zc: 'no_candidate' if nocand else ('ok' if np.isfinite(zc) else 'zero_variance')
                real.append(dict(sample=S, input=name, boundary=bn, ligand=l, receptor=r, stat=obs[t, p], z=Z[t, p],
                                 z_lkept=ZL[t, p], z_rkept=ZR[t, p], z_pair=ZP[t, p], z_pmin=np.minimum(ZL[t, p], ZR[t, p]),
                                 lkept_ok=bool(np.isfinite(ZL[t, p])), rkept_ok=bool(np.isfinite(ZR[t, p])),
                                 lkept_status=why(bad[p, 0], ZL[t, p]), rkept_status=why(bad[p, 1], ZR[t, p]),
                                 z_status=why(False, Z[t, p]), null_sd=N3[t, p].std(), exceed=E3[t, p], exceed_lkept=E1[t, p],
                                 exceed_rkept=E2[t, p], n_null=NNULL, n_bedges=int(bm.sum())))
        if name in DECOY_INPUTS and dec:
            rng = np.random.default_rng(2); jobs = []
            for q, (l, r) in enumerate(dec):
                a, b = lgi[l], lgi[r]
                jobs.append((q, 0, a, b)); jobs += [(q, 3, x, y) for x, y in zip(draw(a), draw(b))]
            J = np.array(jobs); st = stats(Xd, ei, ej, Dm, Dp, B, J[:, 2:]).reshape(len(B), len(dec), 1 + NNULL)
            Zd = zv(st[:, :, 0], st[:, :, 1:]); sdd = st[:, :, 1:].std(-1)
            Ed = np.where(np.isfinite(Zd), (st[:, :, 1:] >= st[:, :, :1]).sum(-1), np.nan)
            ntest[name] = int(np.isfinite(Zd).sum())
            for t, (bn, bm, _) in enumerate(B):
                for q, (l, r) in enumerate(dec):
                    drows.append(dict(sample=S, input=name, boundary=bn, ligand=l, receptor=r, stat=st[t, q, 0], z=Zd[t, q],
                                      z_status='ok' if np.isfinite(Zd[t, q]) else 'zero_variance', null_sd=sdd[t, q],
                                      exceed=Ed[t, q], n_null=NNULL, n_bedges=int(bm.sum())))
        print('  done', name, flush=True)
    for sub, rows in (('real', real), ('decoy', drows)):
        if sub == 'decoy' and not DEC:
            continue
        with open(f'{odir}/{sub}_{S}.csv', 'x') as fh:          # exclusive create: never overwrite
            pd.DataFrame(rows, columns=None if rows else (COLS if sub == 'real' else DCOLS)).to_csv(fh, index=False)
    print(S, 'real rows', len(real), 'decoy rows', len(drows), flush=True)
    return 'done', info


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--samples', nargs='+', required=True); ap.add_argument('--check', action='store_true')
    ap.add_argument('--decoy', action='store_true'); ap.add_argument('--run', required=True, help='run tag: RESULTS/interface_v2/<run>/')
    a = ap.parse_args()
    import json, subprocess, sklearn, datasets
    from rel_common import DB
    datasets.DB = DB
    odir = f'{datasets.RESULTS}/interface_v2/{a.run}'
    if not a.check:
        os.makedirs(odir, exist_ok=True)
        for s in a.samples:
            for fn in (f'real_{s}.csv', f'decoy_{s}.csv', f'manifest_{s}.json'):
                assert not os.path.exists(f'{odir}/{fn}'), f'exists: {odir}/{fn}'
    DEC, U, ncand = decoy_universe(datasets) if a.decoy else ([], [], 0); nU = len(U)
    import hashlib
    hsh = lambda xs: hashlib.sha256('|'.join(map(str, xs)).encode()).hexdigest()
    dec_meta = dict(universe_sections=list(datasets.SECTIONS), universe_genes=nU, universe_sha256=hsh(U), legal_candidates=ncand,
                    decoys=len(DEC), decoy_list_sha256=hsh([f'{l}>{r}' for l, r in DEC]), env_STCCC_ABCA1=os.environ.get('STCCC_ABCA1'))
    print('decoy meta', dec_meta, flush=True)
    print('dataset', datasets.NAME, 'decoy universe genes', nU, 'decoys', len(DEC), flush=True)
    for s in a.samples:
        status, info = run(s, datasets, DEC, odir, check=a.check)
        print(s, 'decoy info', info, flush=True)
        if not a.check:
            commit = subprocess.run(['git', '-C', HERE, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
            import hashlib, scanpy as sc
            sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else None
            ad = sc.read_h5ad(f'{datasets.DATA}/{s}_with_graph.h5ad', backed='r')
            inp = {n: sha(f'{datasets.RESULTS}/denoised/{s}.npy' if n == 'model' else f'{datasets.RESULTS}/denoised_{n}/{s}.npy')
                   for n in REAL_INPUTS if n != 'norm'}
            man = dict(sample=s, dataset=datasets.NAME, run=a.run, completion=status,
                       inference='uncalibrated / exploratory scan scores; nominal only',
                       sha256=dict(script=sha(os.path.abspath(__file__)), datasets_py=sha(os.path.join(HERE, 'datasets.py')),
                                   lr_resource=sha(DB), counts_h5ad=sha(f'{datasets.DATA}/{s}_with_graph.h5ad'),
                                   labels=sha(f'{datasets.DATA}/{s}_labels.npy'), inputs=inp),
                       n_obs=int(ad.n_obs), gene_order_sha256=hashlib.sha256('|'.join(map(str, ad.var_names)).encode()).hexdigest(),
                       obs_order_sha256=hashlib.sha256('|'.join(map(str, ad.obs_names)).encode()).hexdigest(),
                       coordinates=('dlpfc: obsm spatial = Visium array (row, col); x = col (axis with larger range), y = row*sqrt(3); '
                                    'first ring at distance 2' if datasets.NAME == 'dlpfc' else f'kNN union, k = {datasets.SCAN_K}, on obsm spatial'),
                       caveats='DLPFC includes development donor Br5292; HER2 labels of unannotated sections transferred with a '
                               'POT implementation of the PASTE objective; stCCC trained with the evaluated LR resource; '
                               'MERFISH from one mouse; HER2 neighbouring pairs share a section',
                       script='experiments/iface_v2.py', git_head=commit, seeds=dict(real_nulls=0, decoy_list=1, decoy_nulls=2),
                       n_null=NNULL, frac=FRAC, decoys=len(DEC), decoy=dict(dec_meta, **info) if a.decoy else None, numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                       inputs=REAL_INPUTS, groups='DLPFC donors; MERFISH AP positions; HER2 tumours',
                       notes='z_pmin descriptive only; one-gene nulls exclude the pair genes, both-gene null drawn from the full decile')
            with open(f'{odir}/manifest_{s}.json', 'x') as fh:
                json.dump(man, fh, indent=1)
