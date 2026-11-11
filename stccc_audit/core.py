"""Core of the reliability audit: count versions, edge-level LR scores, pattern summaries and interface scans.

Every function here reproduces the protocol of the manuscript (experiments/ccc_reliability.py, rel_common.py,
reliability_summary.py, nar_summary.py and, for the interface scan, iface_v2.py) without depending on the dataset layout
of the experiments folder, so that any expression input can be audited on any section."""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------------------------------------------- basics
def knn(xy, k):
    """Indices (N, k) and distances (N, k) of the k nearest neighbours of each unit, self excluded by index (so that a
    duplicate coordinate cannot take the place of the unit itself)."""
    d, idx = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy)
    keep = idx != np.arange(len(idx))[:, None]
    keep[keep.sum(1) > k, -1] = False                       # self not among the k + 1 (ties): drop the farthest instead
    return idx[keep].reshape(len(idx), k), d[keep].reshape(len(idx), k)


def scan_graph(xy, kind='knn', k=6):
    """Undirected interface-scan graph, each edge once, as arrays (ei, ej) with ei < ej, sorted.
      'knn'          symmetrised k-nearest-neighbour graph: an edge wherever either unit is among the other's k nearest
      'visium_array' first ring of the Visium hexagonal lattice; xy must be the array indices in the order
                     (array_row, array_col): x = col, y = row * sqrt(3), spots at distance 2 (no axis is guessed)
      'hex'          first ring from spot-centre coordinates of a hexagonal array (e.g. pixel positions): all pairs closer
                     than 1.25 times the median nearest-neighbour distance
    (The first manuscript version used directed k-NN edges with ei < ej only; that graph is not offered.)"""
    xy = np.asarray(xy, 'float64')
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError('scan graph coordinates must be a finite (N, 2) array')
    if kind == 'knn':
        _, idx = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy)
        E = {(min(i, j), max(i, j)) for i, row in enumerate(idx) for j in [x for x in row if x != i][:k]}
    elif kind in ('visium_array', 'hex'):
        if kind == 'visium_array':
            ok = (np.isfinite(xy).all() and (xy == np.rint(xy)).all() and (xy >= 0).all() and xy[:, 0].max() <= 77
                  and xy[:, 1].max() <= 127 and ((xy[:, 0] + xy[:, 1]) % 2 == 0).all()
                  and len(np.unique(xy, axis=0)) == len(xy))
            if not ok:
                raise ValueError("scan_graph='visium_array' needs unique Visium array indices (array_row 0-77, array_col "
                                 "0-127, row + col even) in the order (array_row, array_col)")
            Q, rad = np.c_[xy[:, 1], xy[:, 0] * np.sqrt(3)], 2.01
        else:
            Q = xy; d1 = NearestNeighbors(n_neighbors=2).fit(Q).kneighbors(Q)[0][:, 1]; rad = 1.25 * float(np.median(d1))
        nb = NearestNeighbors(radius=rad).fit(Q).radius_neighbors(Q, return_distance=False)
        if max(len(x) - 1 for x in nb) > 6:
            raise ValueError(f'scan_graph={kind!r}: a unit has more than six first-ring neighbours; check the coordinates')
        E = {(i, j) for i, n in enumerate(nb) for j in n if i < j}
    else:
        raise ValueError(f'unknown scan_graph {kind!r}')
    E = np.array(sorted(E), dtype=np.int64).reshape(-1, 2)
    return E[:, 0], E[:, 1]


def per10k(C):
    """log1p of counts (or a rate) per 10,000: the scale on which every input is scored."""
    C = np.asarray(C, 'float64')
    return np.log1p(C / (C.sum(1, keepdims=True) + 1e-12) * 1e4)


def lr_pairs(genes, db):
    """LR pairs whose two genes are both in `genes`. `db`: path to a csv with columns source/target, a DataFrame with
    those columns, or an iterable of (ligand, receptor) tuples."""
    if isinstance(db, str):
        db = pd.read_csv(db)
    it = zip(db['source'], db['target']) if isinstance(db, pd.DataFrame) else db
    g = set(genes)
    return sorted({(s, t) for s, t in it if isinstance(s, str) and isinstance(t, str) and s in g and t in g and s != t})


def count_versions(counts, seed=0):
    """full counts, a complementary binomial split into halves A and B = full - A (independent only for Poisson
    counts) and a 25% binomial downsample."""
    rng = np.random.default_rng(seed)
    C = np.rint(np.asarray(counts)).astype(np.int64)
    A = rng.binomial(C, 0.5)
    return dict(full=C.astype('float64'), A=A.astype('float64'), B=(C - A).astype('float64'),
                d25=rng.binomial(C, 0.25).astype('float64'))


def corr(a, b):
    a, b = np.asarray(a, 'float64').ravel(), np.asarray(b, 'float64').ravel()
    m = ~(np.isnan(a) | np.isnan(b))
    return float(spearmanr(a[m], b[m])[0]) if m.sum() > 2 else np.nan


def _depth_design(lib, ei, ej):
    ll = np.log(lib + 1.0)
    return np.stack([np.ones(len(ei)), ll[ei] + ll[ej], np.abs(ll[ei] - ll[ej])], 1)


# ------------------------------------------------------------------------------------------------ section container
@dataclass
class Section:
    """One tissue section. counts: (N, G) integer counts; xy: (N, 2) coordinates; labels: (N,) region or layer labels
    (None/NaN/'NA' = unannotated); genes: G gene symbols. k: neighbours of the scoring graph (8 in the manuscript);
    scan_graph / scan_k: the interface-scan graph (see scan_graph()): 'knn' with scan_k neighbours (6 for single cells,
    8 for a square ST array; the manuscript's MERFISH and breast-cancer scans), 'visium_array' on Visium array indices
    (array_rc, or xy when array_rc is None, in the order array_row, array_col; the manuscript's DLPFC scan), or 'hex'
    for spot-centre coordinates of a hexagonal array. counts must be raw integer counts (checked)."""
    counts: np.ndarray
    xy: np.ndarray
    labels: np.ndarray
    genes: list
    name: str = 'section'
    k: int = 8
    scan_k: int = 6
    scan_graph: str = 'knn'
    array_rc: np.ndarray = None
    nbr: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        C = np.asarray(self.counts.toarray() if hasattr(self.counts, 'toarray') else self.counts, 'float64')
        if C.ndim != 2 or not np.isfinite(C).all() or (C < 0).any() or np.abs(C - np.rint(C)).max(initial=0) > 1e-6:
            raise ValueError('counts must be a finite, non-negative integer (N, G) matrix of raw counts; '
                             'pass the raw-count layer (Section.from_anndata(..., layer=...))')
        self.counts = np.rint(C)
        self.xy = np.asarray(self.xy, 'float64'); self.genes = list(self.genes)
        n, g = self.counts.shape
        if self.xy.shape != (n, 2) or not np.isfinite(self.xy).all() or len(self.labels) != n or len(self.genes) != g:
            raise ValueError(f'shapes disagree: counts {self.counts.shape}, xy {self.xy.shape}, labels {len(self.labels)}, '
                             f'genes {len(self.genes)}')
        if self.array_rc is not None:
            self.array_rc = np.asarray(self.array_rc, 'float64')
            if self.array_rc.shape != (n, 2):
                raise ValueError('array_rc must be (N, 2): array_row, array_col')
        lab = np.array([None if (x is None or (isinstance(x, float) and np.isnan(x)) or str(x) in ('NA', 'nan', 'None')) else str(x)
                        for x in self.labels], dtype=object)
        self.labels = lab
        self.layers = sorted({x for x in lab if x is not None})
        # scoring graph on coordinates rescaled to [0, 20] per axis, as in the manuscript (the interface scan uses raw xy)
        from sklearn.preprocessing import MinMaxScaler
        self.nbr, _ = knn(MinMaxScaler().fit_transform(self.xy) * 20., self.k)
        self._scan = None

    def scan_edges(self):
        """(ei, ej) of the interface-scan graph, undirected, each edge once with ei < ej (cached)."""
        if self._scan is None:
            xy = self.array_rc if (self.scan_graph == 'visium_array' and self.array_rc is not None) else self.xy
            self._scan = scan_graph(xy, self.scan_graph, self.scan_k)
        return self._scan

    @classmethod
    def from_anndata(cls, adata, label_key, spatial_key='spatial', layer=None, array_keys=None, **kw):
        """array_keys: obs columns (array_row, array_col) for scan_graph='visium_array', e.g. ('array_row', 'array_col')."""
        X = adata.layers[layer] if layer else adata.X
        if array_keys is not None:
            kw['array_rc'] = adata.obs[list(array_keys)].to_numpy()
        return cls(counts=X, xy=adata.obsm[spatial_key], labels=adata.obs[label_key].to_numpy(), genes=list(adata.var_names), **kw)


# -------------------------------------------------------------------------------------------------- pattern summary
def summarise(E, sec, pairs, lib, residualise=True):
    """Edge scores y_ij = log1p(L_i R_j + L_j R_i) on the scoring graph, optionally depth-residualised per pair on
    [1, log l_i + log l_j, |log l_i - log l_j|]; returns the per-pair layer means (P x L) and the edge total (N x k)."""
    gi = {}
    for i, g in enumerate(sec.genes):
        gi.setdefault(g, i)
    nbr = sec.nbr; N, k = nbr.shape
    ei = np.repeat(np.arange(N), k); ej = nbr.ravel()
    D = _depth_design(lib, ei, ej); Dp = np.linalg.pinv(D)
    ok = np.array([x is not None for x in sec.labels])
    LM = np.full((len(pairs), len(sec.layers)), np.nan); total = np.zeros((N, k))
    masks = [ok & (sec.labels == lay) for lay in sec.layers]
    for p, (l, r) in enumerate(pairs):
        L, R = E[:, gi[l]], E[:, gi[r]]
        y = np.log1p(L[:, None] * R[nbr] + L[nbr] * R[:, None]).ravel()
        if residualise:
            y = y - D @ (Dp @ y)
        y = y.reshape(N, k); total += y; ym = y.mean(1)
        for q, m in enumerate(masks):
            if m.any():
                LM[p, q] = ym[m].mean()
    return dict(LM=LM, total=total)


def centred(LM):
    return LM - np.nanmean(LM, 1, keepdims=True)


def depth_pattern_share(LM, sec, lib):
    """Share of the centred laminar/regional pattern explained by the regions' mean log library size (R^2_depth)."""
    ll = np.log(lib + 1.0)
    dp = np.array([ll[sec.labels == lay].mean() for lay in sec.layers]); dp -= dp.mean()
    C = centred(LM); C = C[~np.isnan(C).any(1)]
    if not len(C) or dp @ dp == 0:
        return np.nan
    b = (C @ dp) / (dp @ dp)
    return float(1 - ((C - np.outer(b, dp)) ** 2).sum() / (C ** 2).sum())


# --------------------------------------------------------------------------------------------------- interface scan
def default_boundaries(sec, min_edges=30):
    """Every pair of regions joined by at least `min_edges` edges of the scan graph."""
    ei, ej = sec.scan_edges()
    a, b = sec.labels[ei], sec.labels[ej]
    out = []
    for i, A in enumerate(sec.layers):
        for B in sec.layers[i + 1:]:
            if (((a == A) & (b == B)) | ((a == B) & (b == A))).sum() >= min_edges:
                out.append((A, B))
    return out


def _z(obs, null):
    """z of obs against null draws (last axis); NaN where the null has zero variance (not testable)."""
    sd = null.std(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(sd > 1e-12, (obs - null.mean(-1)) / np.where(sd > 1e-12, sd, 1.0), np.nan)


def interface_scan(E, sec, db, boundaries=None, n_null=200, frac=0.02, seed=0, min_edges=30):
    """Boundary-versus-within-region enrichment of every LR pair on the scan graph (Section.scan_edges), standardised
    against expression-decile nulls drawn once per pair and shared by all boundaries (the manuscript's scan):
      z_both  : both genes replaced by random genes from their expression deciles (n_null draws)       -> main scan
      z_lkept : ligand kept, receptor replaced (n_null)   z_rkept : receptor kept, ligand replaced (n_null)
                (partners exclude the pair's own genes)
      z_pair  : the two one-gene nulls pooled (2 n_null); a descriptive score relative to the mixture, not a test that
                the pair exceeds each gene paired at random
      z_pmin  : min(z_lkept, z_rkept), descriptive: high only if the pair exceeds both one-gene nulls
    z-scores use the null mean and SD (a normal-tail reading is an approximation; with n_null draws an empirical p
    cannot be below 1/(n_null + 1)).
    A z is NaN when its null has no candidate gene or zero variance. LR pairs: both genes detected in >= `frac` of the
    units of this section. Returns a DataFrame with one row per boundary and LR pair."""
    C = sec.counts; lib = C.sum(1)
    gi = {}
    for i, g in enumerate(sec.genes):
        gi.setdefault(g, i)
    det = (C > 0).mean(0)
    P = [p for p in lr_pairs(sec.genes, db) if det[gi[p[0]]] >= frac and det[gi[p[1]]] >= frac]
    if not P:
        return pd.DataFrame()
    lrg = sorted({g for p in P for g in p}); lgi = {g: i for i, g in enumerate(lrg)}
    ei, ej = sec.scan_edges()
    ta, tb = sec.labels[ei], sec.labels[ej]
    D = _depth_design(lib, ei, ej); Dp = np.linalg.pinv(D)
    B = []
    for A, Bn in (boundaries or default_boundaries(sec, min_edges)):
        bm = ((ta == A) & (tb == Bn)) | ((ta == Bn) & (tb == A)); wm = ((ta == A) & (tb == A)) | ((ta == Bn) & (tb == Bn))
        if bm.sum() >= min_edges and wm.sum() >= min_edges:
            B.append((f'{A}/{Bn}', bm, wm, int(bm.sum())))
    if not B:
        return pd.DataFrame()
    Xd = np.asarray(E, 'float64')[:, [gi[g] for g in lrg]]
    dq = pd.Series(pd.qcut(Xd.mean(0), 10, labels=False, duplicates='drop')).fillna(-1).astype(int).values; bydec = {}
    for j, d in enumerate(dq):
        bydec.setdefault(d, []).append(j)
    rng = np.random.default_rng(seed)

    def draw(j, avoid=()):
        pool = [x for x in bydec[dq[j]] if x not in avoid]
        return rng.choice(pool, n_null) if pool else None
    jobs, bad = [], np.zeros((len(P), 2), bool)          # kind 0 observed, 1 receptor replaced, 2 ligand replaced, 3 both
    for p, (l, r) in enumerate(P):
        a, b = lgi[l], lgi[r]
        xr, xl = draw(b, {a, b}), draw(a, {a, b}); ya, yb = draw(a), draw(b)
        bad[p] = [xr is None, xl is None]
        xr = np.full(n_null, b) if xr is None else xr; xl = np.full(n_null, a) if xl is None else xl
        jobs.append((p, 0, a, b)); jobs += [(p, 1, a, x) for x in xr] + [(p, 2, x, b) for x in xl]
        jobs += [(p, 3, x, y) for x, y in zip(ya, yb)]
    J = np.array(jobs)
    # mean over boundary edges minus mean over within-region edges of the depth-residualised score is linear in the score
    W = np.zeros((len(B), len(ei)))
    for t, (_, bm, wm, _) in enumerate(B):
        W[t, bm] += 1.0 / bm.sum(); W[t, wm] -= 1.0 / wm.sum()
    W = W - (W @ D) @ Dp
    st = np.zeros((len(B), len(J))); XI, XJ = Xd[ei], Xd[ej]
    for c in range(0, len(J), 1500):
        a, b = J[c:c + 1500, 2], J[c:c + 1500, 3]
        st[:, c:c + 1500] = W @ np.log1p(XI[:, a] * XJ[:, b] + XJ[:, a] * XI[:, b])
    R = st.reshape(len(B), len(P), 1 + 3 * n_null)       # jobs are contiguous per pair
    obs = R[:, :, 0]; N1, N2, N3 = R[:, :, 1:1 + n_null], R[:, :, 1 + n_null:1 + 2 * n_null], R[:, :, 1 + 2 * n_null:]
    Z, ZL, ZR, ZP = _z(obs, N3), _z(obs, N1), _z(obs, N2), _z(obs, R[:, :, 1:1 + 2 * n_null])
    ZL[:, bad[:, 0]] = np.nan; ZR[:, bad[:, 1]] = np.nan; ZP[:, bad[:, 0] | bad[:, 1]] = np.nan
    rows = []
    for t, (bn, _, _, nb) in enumerate(B):
        for p, (l, r) in enumerate(P):
            rows.append(dict(boundary=bn, ligand=l, receptor=r, stat=obs[t, p], n_boundary_edges=nb, z_both=Z[t, p],
                             z_lkept=ZL[t, p], z_rkept=ZR[t, p], z_pair=ZP[t, p], z_pmin=np.minimum(ZL[t, p], ZR[t, p])))
    return pd.DataFrame(rows)
