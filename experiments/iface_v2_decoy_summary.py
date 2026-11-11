"""Descriptive decoy check for interface scan v2 (Supplementary Note 13). The reporting rule for (a)-(c) was fixed before
any decoy result existed. No calibration or error-rate claim is made.

Per dataset and decoy input (model, norm, smooth_r, magic, scvi), from RESULTS/interface_v2/<run>/{real,decoy}_sample_*.csv:
  (a) section-level z of decoys and of real LR pairs: n, mean, SD, fraction z > 1.645 and z > 2.326
  (b) decoys put through exactly the pipeline of the real pairs (iface_v2_summary.py): section z combined by Stouffer
      within groups then across groups, one-sided normal p, BH within the family of hypotheses (pair @ boundary) tested
      in >= 1, 4, 8 sections; nominal discoveries (q < 0.05) and their fraction
  (c) the same for the real LR pairs (both-genes-replaced z), from the same files
Decoys and real pairs are BH-corrected in separate families (each as its own scan).
  (d) EXPLORATORY, added after (a)-(c) had been seen (not in the pre-specified reporting rule):
      serial agreement (Spearman of section z between the two sections of each serial pair, over hypotheses tested in
      both, as iface_v2_summary.py does for real pairs) computed for decoys and for real pairs; tests whether the
      paper's 'LR-specific serial agreement' separates LR pairs from random non-LR gene pairs.
Usage: IFACE_V2_RUN=run2 python iface_v2_decoy_summary.py [dlpfc abca1 her2] -> RESULTS/interface_v2/<run>_decoy_summary_<time>/"""
import os, sys, importlib, json, time, warnings
import numpy as np, pandas as pd
from scipy.stats import norm, spearmanr
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from iface_v2_summary import combine, load_run, serial_rho          # same two-level Stouffer and the same validated loader as the real-pair summary
from iface_v2 import DECOY_INPUTS
RUN = os.environ.get('IFACE_V2_RUN', 'run2')


def tails(z):
    z = z.dropna()
    return dict(n=len(z), mean=z.mean(), sd=z.std(), frac_gt_1645=(z > 1.645).mean(), frac_gt_2326=(z > 2.326).mean())


def scan(d, groups):
    """Nominal discoveries of one set of hypotheses (rows: sample, boundary, ligand, receptor, z)."""
    d = d.assign(sec=d['sample'].str.split('_').str[-1].astype(int), hyp=d.ligand + '-' + d.receptor + ' @ ' + d.boundary)
    W = d.pivot_table(index='hyp', columns='sec', values='z'); out = []
    for mn in (1, 4, 8):
        keep = W.index[W.notna().sum(axis=1) >= mn]
        if not len(keep):
            out.append(dict(min_sections=mn, n_hyp=0, disc=0, frac_disc=np.nan, sd_combined_z=np.nan,
                            status='empty family (no hypothesis tested in enough sections)')); continue
        zc, _ = combine(W.loc[keep], groups); q = multipletests(norm.sf(zc), method='fdr_bh')[1]
        out.append(dict(min_sections=mn, n_hyp=len(keep), disc=int((q < 0.05).sum()), frac_disc=float((q < 0.05).mean()),
                        sd_combined_z=float(np.nanstd(zc)), status='ok'))
    return out


def run(name):
    import hashlib, scipy, statsmodels
    datasets, man, real, dec, done = load_run(name, RUN, decoy=True)
    R = datasets.RESULTS
    out = f'{R}/interface_v2/{RUN}_decoy_summary_{time.strftime("%Y%m%d-%H%M%S")}'; os.makedirs(out)   # new directory
    real = real[real.input.isin(DECOY_INPUTS)]
    info = dict(dataset=name, run=RUN, sections=list(man), sections_with_boundaries=done,
                script_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
                summary_module_sha256=hashlib.sha256(open(os.path.join(HERE, 'iface_v2_summary.py'), 'rb').read()).hexdigest(),
                scan_sha256=next(iter(man.values()))['sha256'], GROUP={str(k): v for k, v in datasets.GROUP.items()}, decoy=next(iter(man.values()))['decoy']['decoy_list_sha256'],
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, statsmodels=statsmodels.__version__)
    with open(f'{out}/info.json', 'x') as fh:
        json.dump(info, fh, indent=1)
    if not done:                                       # valid state: no section has an eligible boundary
        with open(f'{out}/discoveries.csv', 'x') as fh:
            pd.DataFrame([dict(dataset=name, input=i, kind=k, min_sections=mn, n_hyp=0, disc=0, status='no_eligible_boundary')
                          for i in DECOY_INPUTS for k in ('real', 'decoy') for mn in (1, 4, 8)]).to_csv(fh, index=False)
        with open(f'{out}/section_z.csv', 'x') as fh:
            pd.DataFrame([dict(dataset=name, input=i, kind=k, n=0, status='no_eligible_boundary')
                          for i in DECOY_INPUTS for k in ('real', 'decoy')]).to_csv(fh, index=False)
        with open(f'{out}/serial_agreement_EXPLORATORY.csv', 'x') as fh:
            pd.DataFrame([dict(dataset=name, input=i, kind=k, pair=f'{a}-{b}', n_hyp=0, rho=np.nan, status='no_eligible_boundary')
                          for i in DECOY_INPUTS for k in ('real', 'decoy') for a, b in datasets.ADJ]).to_csv(fh, index=False)
        print(name, 'no section with an eligible boundary'); return
    assert not np.isinf(real.z).any() and not np.isinf(dec.z).any()
    rows_t, rows_d = [], []
    for inp in DECOY_INPUTS:
        for kind, d in (('real', real[real.input == inp]), ('decoy', dec[dec.input == inp])):
            rows_t.append(dict(dataset=name, input=inp, kind=kind, **tails(d.z)))
            rows_d += [dict(dataset=name, input=inp, kind=kind, **r) for r in scan(d, datasets.GROUP)]
    rows_a = []                                         # (d) exploratory serial agreement
    for inp in DECOY_INPUTS:
        for kind, d in (('real', real[real.input == inp]), ('decoy', dec[dec.input == inp])):
            d = d.assign(sec=d['sample'].str.split('_').str[-1].astype(int), hyp=d.ligand + '-' + d.receptor + ' @ ' + d.boundary)
            W = d.pivot_table(index='hyp', columns='sec', values='z')
            for a, b in datasets.ADJ:
                rho, n, st = serial_rho(W, a, b)
                rows_a.append(dict(dataset=name, input=inp, kind=kind, pair=f'{a}-{b}', group=datasets.GROUP[a], n_hyp=n, rho=rho, status=st))
    A = pd.DataFrame(rows_a)
    T, D = pd.DataFrame(rows_t), pd.DataFrame(rows_d)
    with open(f'{out}/serial_agreement_EXPLORATORY.csv', 'x') as fh:
        A.assign(note='exploratory; added after the pre-specified outputs were seen').to_csv(fh, index=False)
    for df, fn in ((T, 'section_z.csv'), (D, 'discoveries.csv')):
        df['note'] = 'descriptive; nominal normal-tail p; no calibration claim'
        with open(f'{out}/{fn}', 'x') as fh:
            df.to_csv(fh, index=False)
    print(f'== {name} ({len(done)}/{len(man)} sections with boundaries); decoy list sha {next(iter(man.values()))["decoy"]["decoy_list_sha256"][:12]}')
    print(T.round(4).to_string(index=False))
    print(D.pivot_table(index=['input', 'kind'], columns='min_sections', values=['n_hyp', 'disc', 'frac_disc']).round(4).to_string())
    print('(d) EXPLORATORY mean serial agreement, real vs decoy:')
    print(A.pivot_table(index='input', columns='kind', values='rho', aggfunc='mean').round(3).to_string())
    print('->', out)


if __name__ == '__main__':
    for n in (sys.argv[1:] or ('dlpfc', 'abca1', 'her2')):
        run(n)
