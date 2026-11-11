"""Check that stccc_audit reproduces the stored manuscript values on DLPFC sections 151673/151674 for the normalised
and smoothed inputs (with and without depth residualisation), including the interface scan (revised scan graph and
nulls: experiments/iface_v2.py, run2): every section-level z-score and the LR-specific serial agreement under each null.
Run from the repository root:
    python -m stccc_audit.tests.test_reproduce"""
import os, sys
import numpy as np, pandas as pd, scanpy as sc
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..')
from stccc_audit import Section, run
DATA = os.path.join(os.environ.get('STCCC_DATA', os.path.join(HERE, '..', '..', 'data')), 'dlpfc')
RES = os.path.join(ROOT, 'results')
BOUNDS = [('Layer1', 'Layer2'), ('Layer2', 'Layer3'), ('Layer3', 'Layer4'), ('Layer4', 'Layer5'), ('Layer5', 'Layer6'), ('Layer6', 'WM')]
S = [151673, 151674]
secs = []
for s in S:
    a = sc.read_h5ad(f'{DATA}/sample_{s}_with_graph.h5ad')
    lab = np.load(f'{DATA}/sample_{s}_labels.npy', allow_pickle=True)
    # obsm['spatial'] of the processed DLPFC sections holds (array_row, array_col)
    secs.append(Section(counts=a.X, xy=a.obsm['spatial'], labels=lab, genes=list(a.var_names), name=str(s),
                        scan_graph='visium_array', array_rc=a.obsm['spatial']))
from stccc_audit import audit_section, audit_serial, Report
A = [audit_section(sec, ['norm', 'smooth'], residualise='both', boundaries=BOUNDS, verbose=False) for sec in secs]
rep = Report(pd.concat([a.metrics() for a in A]), audit_serial(A[0], A[1]))
rep_iface = {(k, inp): A[k].results[inp]['iface'] for k in range(2) for inp in ('norm', 'smooth')}
ref = pd.read_csv(f'{RES}/reliability/per_section.csv'); adj = pd.read_csv(f'{RES}/reliability/adjacent.csv')
V2 = f'{RES}/interface_v2/run2'; ps = pd.read_csv(f'{RES}/interface_v2/run2_summary_20261212-141129/pairs.csv')
name = {'norm': 'norm_r', 'norm_nr': 'norm', 'smooth': 'smooth_r', 'smooth_nr': 'smooth'}
rows = []
for inp, m in name.items():
    for s in S:
        got = rep.per_section[(rep.per_section.section == str(s))].loc[inp]
        exp = ref[(ref['sample'] == s) & (ref.method == m)].iloc[0]
        for k in ('depth_spot', 'splithalf', 'down25', 'unit_splithalf'):
            rows.append(dict(input=inp, section=s, metric=k, audit=got[k], stored=exp[k]))
    e = adj[(adj.pair == '151673-151674') & (adj.method == m)]
    g = rep.per_pair[rep.per_pair.input == inp].iloc[0]
    rows.append(dict(input=inp, section='pair', metric='serial', audit=g.serial, stored=e.adjacent.iloc[0] if len(e) else np.nan))
    if inp in ('norm', 'smooth'):
        v2 = {'norm': 'norm', 'smooth': 'smooth_r'}[inp]
        e = ps[(ps.pair == '151673-151674') & (ps.input == v2)]
        for m, z in (('lrspec_both', 'z'), ('lrspec_pair', 'z_pair'), ('lrspec_pmin', 'z_pmin')):
            rows.append(dict(input=inp, section='pair', metric=m, audit=g[m], stored=e[e.z == z].rho.iloc[0]))
        for k, s in enumerate(S):                     # every section-level z of the scan
            st = pd.read_csv(f'{V2}/real_sample_{s}.csv'); st = st[st.input == v2]
            got = rep_iface[(k, inp)].rename(columns={'z_both': 'z'})
            M = st.merge(got, on=['boundary', 'ligand', 'receptor'], suffixes=('_s', '_a'), validate='one_to_one')
            assert len(M) == len(st) == len(got), (s, inp, len(M), len(st), len(got))
            for z in ('stat', 'z', 'z_lkept', 'z_rkept', 'z_pair', 'z_pmin'):
                a_, b_ = M[f'{z}_a'].values, M[f'{z}_s'].values
                assert (np.isnan(a_) == np.isnan(b_)).all(), (s, inp, z, 'testability differs')
                rows.append(dict(input=inp, section=s, metric=f'scan_{z}', audit=np.nan, stored=np.nan,
                                 diff_override=float(np.nanmax(np.abs(a_ - b_)))))
T = pd.DataFrame(rows); T['diff'] = (T.audit - T.stored).abs()
if 'diff_override' in T:
    T['diff'] = T['diff_override'].fillna(T['diff']); T = T.drop(columns='diff_override')
assert T['diff'].notna().all(), 'a comparison produced no value'
print(T.round(4).assign(diff=T['diff'].map('{:.1e}'.format)).to_string()); print('max |diff|:', T['diff'].max())
# norm reproduces to ~1e-14; the stored smoothed input of the manuscript scan is float32, hence ~3e-7 for smooth
assert T['diff'].max() < 1e-6, 'audit does not reproduce stored values'
print('OK')
