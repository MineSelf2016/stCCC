"""Summary of interface scan v2 (iface_v2.py), next to the numbers of the first scan graph (v1).
Per dataset, from RESULTS/interface_v2/<run>/real_sample_*.csv (default run: run1):
  pairs.csv        LR-specific serial agreement (Spearman of section z between adjacent sections, all hypotheses tested in
                   both) per serial pair, input and z column (z: both genes replaced; z_pair: pooled one-gene null as in
                   Supp Table S12; z_lkept / z_rkept: each one-gene null alone; z_pmin: min of the two)
  compare.csv      stCCC against every other input: pairs higher, mean difference, one-sided Wilcoxon (as in the paper)
  discoveries.csv  nominal discoveries (q < 0.05) as in the paper: section z combined by Stouffer within groups (donor /
                   AP position / tumour) then across groups, one-sided normal p, BH within the family of hypotheses
                   tested in >= 1, 4, 8 sections; plus the partner-swap joint test: z_lkept and z_rkept combined
                   separately, p_joint = max(p_lkept, p_rkept) (intersection-union), BH in the same family
  table2.csv       stCCC hypotheses tested in >= 8 sections, ranked by combined z (DLPFC: the paper's Table 2)
  swap.csv         neighbourhood exchange: serial agreement of magic_sp, model_xnbr, model_xall vs model / magic
Nominal q-values are not calibrated; all outputs are exploratory.
Usage: IFACE_V2_RUN=run1 python iface_v2_summary.py [dlpfc abca1 her2]   -> RESULTS/interface_v2/<run>_summary/"""
import os, sys, glob, importlib, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon, norm
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ZCOLS = ['z', 'z_pair', 'z_lkept', 'z_rkept', 'z_pmin']


EXPECTED = {'dlpfc': [151507, 151508, 151509, 151510, 151669, 151670, 151671, 151672, 151673, 151674, 151675, 151676],
            'abca1': [24, 25, 28, 29, 34, 35, 40, 41, 46, 47, 52, 53, 58, 59, 64, 65, 68, 69, 76, 77, 84, 85, 88, 89],
            'her2': [11, 21, 31, 41, 51, 52, 53, 61, 62, 63, 71, 72, 73, 81, 82, 83]}       # section sets of the v2 scan jobs
KEY = ['sample', 'input', 'boundary', 'ligand', 'receptor']


def serial_rho(W, a, b):
    """Spearman of section z between sections a and b over hypotheses tested in both; (rho, n, status); NaN if n < 3 or constant."""
    if not {a, b} <= set(W.columns):
        return np.nan, 0, 'section_missing'
    P2 = W[[a, b]].dropna(); n = len(P2)
    if n < 3:
        return np.nan, n, 'too_few_hypotheses'
    if P2[a].nunique() < 2 or P2[b].nunique() < 2:
        return np.nan, n, 'constant'
    return spearmanr(P2[a], P2[b])[0], n, 'ok'


def safe_wilcoxon(x, alternative):
    """(p, status): no valid pairs -> NaN; all differences zero -> p = 1 (conservative, kept and reported); else Wilcoxon."""
    x = pd.Series(x).dropna()
    if not len(x):
        return np.nan, 'no_valid_pairs'
    if (x == 0).all():
        return 1.0, 'all_ties'
    return wilcoxon(x, alternative=alternative).pvalue, 'ok'


def load_run(name, run, decoy=False):
    """Load and validate one dataset of a v2 run: fixed section set, manifests (dataset/sample/run, one script hash and one
    decoy list across sections), every real input present for sections with boundaries, unique keys, decoy finite counts.
    Returns (datasets module, out-of-run dict of manifests, real table, decoy table or None, sections with boundaries)."""
    import json
    os.environ.pop('STCCC_ABCA1', None)                 # fixed 24-section MERFISH configuration (the scan jobs unset it too)
    os.environ['STCCC_DATASET'] = name
    import datasets; importlib.reload(datasets)
    from iface_v2 import REAL_INPUTS, DECOY_INPUTS, COLS, DCOLS
    assert list(datasets.SECTIONS) == EXPECTED[name], ('section set differs from the scan jobs', name)
    src = f'{datasets.RESULTS}/interface_v2/{run}'
    man = {s: json.load(open(f'{src}/manifest_sample_{s}.json')) for s in datasets.SECTIONS}       # every section must exist
    for s, m in man.items():
        assert (m['dataset'], m['sample'], m['run']) == (name, f'sample_{s}', run), ('manifest identity', s)
        assert m['completion'] in ('done', 'no_eligible_boundary'), ('incomplete section', s)
    for k in ('script', 'datasets_py', 'lr_resource'):
        assert len({m['sha256'][k] for m in man.values()}) == 1, f'{k} differs between sections'
    assert len({(m['n_null'], m['frac'], tuple(m['inputs'])) for m in man.values()}) == 1, 'fixed settings differ between sections'
    import hashlib
    cur = hashlib.sha256(open(os.path.join(HERE, 'datasets.py'), 'rb').read()).hexdigest()
    from v2_provenance import same_code
    from iface_v2 import NNULL, FRAC
    m0 = next(iter(man.values()))
    assert same_code('datasets_py', m0['sha256']['datasets_py'], cur), 'datasets.py changed since the scan (GROUP/ADJ may differ)'
    cur_scan = hashlib.sha256(open(os.path.join(HERE, 'iface_v2.py'), 'rb').read()).hexdigest()
    assert same_code('script', m0['sha256']['script'], cur_scan), 'results were written by another version of iface_v2.py'
    assert (m0['n_null'], m0['frac'], list(m0['inputs'])) == (NNULL, FRAC, list(REAL_INPUTS)), 'scan settings differ from iface_v2.py'
    done = [s for s, m in man.items() if m['completion'] == 'done']
    parts = []
    for s in datasets.SECTIONS:
        r = pd.read_csv(f'{src}/real_sample_{s}.csv'); assert list(r.columns) == COLS, ('real columns', s)
        assert (r['sample'] == f'sample_{s}').all(), ('sample label inside file', s)
        assert (len(r) > 0) == (s in done), ('rows vs completion status', s)
        parts.append(r)
    real = pd.concat(parts).astype({c: float for c in ['stat', 'z', 'z_lkept', 'z_rkept', 'z_pair', 'z_pmin']})
    for s in done:
        r = real[real['sample'] == f'sample_{s}']
        assert set(r.input) == set(REAL_INPUTS), ('missing real input', s)
        ks = {i: set(map(tuple, g[['boundary', 'ligand', 'receptor']].values)) for i, g in r.groupby('input')}
        assert all(k == ks['model'] for k in ks.values()), ('hypothesis sets differ between inputs', s)
    assert not real.duplicated(KEY).any(), 'duplicate real rows'
    dec = None
    if decoy:
        assert all(m.get('decoy') for m in man.values()), 'run without decoys'
        assert len({m['decoy']['decoy_list_sha256'] for m in man.values()}) == 1, 'decoy list differs between sections'
        assert all(m['decoy']['universe_sections'] == EXPECTED[name] for m in man.values()), 'decoy universe sections'
        parts = []
        for s in done:
            d = pd.read_csv(f'{src}/decoy_sample_{s}.csv'); m = man[s]['decoy']
            assert list(d.columns) == DCOLS, ('decoy columns', s)
            assert (d['sample'] == f'sample_{s}').all(), ('sample label inside decoy file', s)
            fin = d[np.isfinite(d.z)].groupby('input').size().to_dict()
            want = {k: v for k, v in m['decoys_tested_finite'].items() if v}
            assert fin == want, ('decoy finite count vs manifest', s, fin, want)
            assert m['decoys_in_section'] == 0 or set(d.input) == set(DECOY_INPUTS), ('missing decoy input', s)
            if len(d):
                ks = {i: set(map(tuple, g[['boundary', 'ligand', 'receptor']].values)) for i, g in d.groupby('input')}
                assert all(k == ks[DECOY_INPUTS[0]] for k in ks.values()), ('decoy hypothesis sets differ between inputs', s)
                assert len(ks[DECOY_INPUTS[0]]) == m['decoys_in_section'] * d.boundary.nunique(), ('decoy rows incomplete', s)
            parts.append(d)
        dec = (pd.concat(parts) if parts else pd.DataFrame(columns=DCOLS)).astype({'stat': float, 'z': float})
        assert not dec.duplicated(KEY).any(), 'duplicate decoy rows'
    return datasets, man, real, dec, done


def combine(W, groups):
    """Two-level Stouffer as interface_summary.py / make_figures.interface_stats: within groups, then across.
    Zero columns (nothing testable) -> all-NaN combined z on the same index and an empty group table."""
    if W.shape[1] == 0:
        return pd.Series(np.nan, index=W.index), pd.DataFrame(index=W.index)
    cols = {g: [c for c in W.columns if groups[c] == g] for g in sorted(set(groups[c] for c in W.columns))}
    dz = pd.concat({g: (W[c].sum(axis=1) / np.sqrt(W[c].notna().sum(axis=1))).where(W[c].notna().sum(axis=1) > 0) for g, c in cols.items()}, axis=1)
    return dz.sum(axis=1) / np.sqrt(dz.notna().sum(axis=1)), dz


def run(name):
    import time
    datasets, man, df, _, done = load_run(name, RUN)
    R = datasets.RESULTS
    out = f'{R}/interface_v2/{RUN}_summary_{time.strftime("%Y%m%d-%H%M%S")}'; os.makedirs(out)   # new directory, never reused
    import json, hashlib, scipy, statsmodels
    from iface_v2 import REAL_INPUTS
    def save(D, fn, **k):                                                                          # exclusive create
        with open(f'{out}/{fn}', 'x') as fh:
            D.to_csv(fh, **k)
    with open(f'{out}/info.json', 'x') as fh:
        json.dump(dict(dataset=name, run=RUN, sections=list(man), sections_with_boundaries=done,
                       script_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
                       scan_sha256=next(iter(man.values()))['sha256'], GROUP={str(k): v for k, v in datasets.GROUP.items()},
                       ADJ=[list(x) for x in datasets.ADJ], numpy=np.__version__, pandas=pd.__version__,
                       scipy=scipy.__version__, statsmodels=statsmodels.__version__, note='nominal, uncalibrated (exploratory)'), fh, indent=1)
    empty = [s for s in man if s not in done]
    if not done:                                       # valid state: no section has an eligible boundary
        save(pd.DataFrame([dict(input=i, min_sections=mn, n_hyp=0, disc=0, status='no_eligible_boundary')
                           for i in REAL_INPUTS for mn in (1, 4, 8)]), 'discoveries.csv', index=False)
        print(name, 'no section with an eligible boundary'); return
    print(name, 'sections', len(man), 'without eligible boundary:', empty)
    df['sec'] = df['sample'].str.split('_').str[-1].astype(int); df['hyp'] = df.ligand + '-' + df.receptor + ' @ ' + df.boundary
    assert not np.isinf(df[ZCOLS].values).any(), 'infinite z'
    print(name, 'rows', len(df), 'not testable (NaN) per z column:', df[ZCOLS].isna().sum().to_dict())
    # (1) LR-specific serial agreement
    rows = []
    for zc in ZCOLS:
        for inp, d in df.groupby('input'):
            W = d.pivot_table(index='hyp', columns='sec', values=zc)
            for a, b in datasets.ADJ:
                rho, n, st = serial_rho(W, a, b)
                rows.append(dict(z=zc, input=inp, pair=f'{a}-{b}', group=datasets.GROUP[a], rho=rho, n_hyp=n, status=st,
                                 note='exploratory'))
    PR = pd.DataFrame(rows); save(PR, 'pairs.csv', index=False)
    M = PR.pivot_table(index='input', columns='z', values='rho', aggfunc='mean').reindex(columns=ZCOLS)
    v1 = pd.read_csv(f'{R}/nar_iface_pairs.csv').groupby('input').rho.mean().rename({'norm_r': 'norm'})
    M['v1_z'] = v1.reindex(M.index)
    print(f'== {name}: mean LR-specific serial agreement (v2), v1 for reference'); print(M.round(3).to_string())
    # (2) stCCC vs other inputs
    cmp = []
    for zc in ZCOLS:
        W = PR[PR.z == zc].pivot(index='pair', columns='input', values='rho')
        for o in [c for c in W.columns if c != 'model']:
            x = (W['model'] - W[o]).dropna(); pg, st = safe_wilcoxon(x, 'greater'); pl, _ = safe_wilcoxon(x, 'less')
            cmp.append(dict(z=zc, other=o, n=len(x), model_higher=int((x > 0).sum()), mean_diff=x.mean() if len(x) else np.nan,
                            p_greater=pg, p_less=pl, status=st))
    C = pd.DataFrame(cmp); C['note'] = 'uncorrected, exploratory'; save(C, 'compare.csv', index=False)
    print(C[C.z.isin(['z', 'z_pmin'])].round(4).to_string(index=False))
    # (3) nominal discoveries
    disc, t2 = [], None
    for inp, d in df.groupby('input'):
        Wz = d.pivot_table(index='hyp', columns='sec', values='z')
        Wl = d.pivot_table(index='hyp', columns='sec', values='z_lkept'); Wr = d.pivot_table(index='hyp', columns='sec', values='z_rkept')
        for mn in (1, 4, 8):
            keep = Wz.index[Wz.notna().sum(axis=1) >= mn]                       # family fixed by the both-gene z (as v1)
            if not len(keep):
                disc.append(dict(input=inp, min_sections=mn, n_hyp=0, disc=0, partner_not_testable=0, disc_partner_joint=0,
                                 note='empty family (no hypothesis tested in enough sections)')); continue
            zc, dz = combine(Wz.loc[keep], datasets.GROUP); q = multipletests(norm.sf(zc), method='fdr_bh')[1]
            zl, _ = combine(Wl.reindex(keep), datasets.GROUP); zr, _ = combine(Wr.reindex(keep), datasets.GROUP)
            pl, pr = norm.sf(zl), norm.sf(zr); untest = np.isnan(pl) | np.isnan(pr)
            pj = np.where(untest, 1.0, np.fmax(pl, pr)); qj = multipletests(pj, method='fdr_bh')[1]   # not testable -> p = 1, kept in family
            disc.append(dict(input=inp, min_sections=mn, n_hyp=len(keep), disc=int((q < 0.05).sum()),
                             partner_not_testable=int(untest.sum()), disc_partner_joint=int((qj < 0.05).sum()), note='nominal, uncalibrated'))
            if inp == 'model' and mn == 8:
                G = dz.reindex(columns=sorted(set(datasets.GROUP.values())))
                T = pd.DataFrame(dict(z=zc, q=q, min_group_z=dz.min(axis=1), n_groups_tested=dz.notna().sum(axis=1),
                                      pos_in_all_tested_groups=(dz.gt(0) | dz.isna()).all(axis=1) & dz.notna().any(axis=1),
                                      pos_in_all_groups=(G.notna() & G.gt(0)).all(axis=1),
                                      n_sections=Wz.loc[keep].notna().sum(axis=1), sections_pos=(Wz.loc[keep] > 0).sum(axis=1),
                                      z_lkept=zl, z_rkept=zr, q_partner_joint=qj), index=keep)
                t2 = T.sort_values('z', ascending=False); t2['note'] = 'nominal, uncalibrated (exploratory)'
    D = pd.DataFrame(disc); save(D, 'discoveries.csv', index=False)
    print(D.pivot(index='input', columns='min_sections', values='disc').to_string())
    print('partner-swap joint:'); print(D.pivot(index='input', columns='min_sections', values='disc_partner_joint').to_string())
    if t2 is not None:
        save(t2, 'table2.csv'); print(t2.head(12).round(4).to_string())
    # (4) neighbourhood exchange
    W = PR[PR.z == 'z'].pivot(index='pair', columns='input', values='rho'); sw = []
    for a, b in (('model_xnbr', 'model'), ('model_xall', 'model'), ('magic_sp', 'magic')):
        if a in W and b in W:
            pr = W[[a, b]].dropna(); x = pr[a] - pr[b]; p2, st = safe_wilcoxon(x, 'two-sided')
            sw.append(dict(variant=a, ref=b, mean_variant=pr[a].mean(), mean_ref=pr[b].mean(), mean_diff=x.mean(),
                           higher=int((x > 0).sum()), n=len(x), p_two_sided=p2, status=st))
    S = pd.DataFrame(sw); S['note'] = 'uncorrected, exploratory'; save(S, 'swap.csv', index=False); print(S.round(4).to_string(index=False))


RUN = os.environ.get('IFACE_V2_RUN', 'run1')
if __name__ == '__main__':
    for n in (sys.argv[1:] or ('dlpfc', 'abca1', 'her2')):
        run(n)
