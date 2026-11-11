"""Where do the real LR hypotheses fall in the decoy distribution?  (EXPLORATORY, added after the run2 decoy results were
seen; Supplementary Note 13.)  Reads existing run2 files only; no new scan.

Per dataset, decoy input (iface_v2.DECOY_INPUTS) and family (hypotheses whose both-genes z is tested in >= 1, 4, 8 sections),
section z combined by the same two-level Stouffer as the paper (iface_v2_summary.combine), separately for real LR
hypotheses and for decoy hypotheses:
  decoy_dist.csv  combined-z distribution of the decoy hypotheses: n, mean, SD, 95th / 99th percentile, max
  rank.csv        every real hypothesis: combined z and its empirical position among the decoys of the same family and input,
                  emp = (1 + #decoys with combined z >= z) / (1 + #decoys); also the number of decoys at or above it.
These are descriptive positions in one fixed decoy sample (seed 1), not calibrated p-values; the real and decoy families
differ in composition (decoys are not matched pair-by-pair to the LR pairs).  Nothing here changes the paper's test.
Usage: python iface_v2_decoy_rank.py [dlpfc abca1 her2] -> RESULTS/interface_v2/run2_decoyrank_<time>/"""
import os, sys, json, time, hashlib, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from iface_v2_summary import load_run, combine
from iface_v2 import DECOY_INPUTS
NOTE = 'exploratory, descriptive; empirical position in one fixed decoy sample, not a calibrated p-value; added after run2 was seen'


def fam(d, mn, groups):
    d = d.assign(sec=d['sample'].str.split('_').str[-1].astype(int), hyp=d.ligand + '-' + d.receptor + ' @ ' + d.boundary)
    W = d.pivot_table(index='hyp', columns='sec', values='z'); keep = W.index[W.notna().sum(axis=1) >= mn]
    return combine(W.loc[keep], groups)[0].dropna() if len(keep) else pd.Series(dtype=float)


def run(name):
    datasets, man, real, dec, done = load_run(name, 'run2', decoy=True)
    R = datasets.RESULTS
    out = f'{R}/interface_v2/run2_decoyrank_{time.strftime("%Y%m%d-%H%M%S")}'; os.makedirs(out)
    dist, rank = [], []
    for inp in DECOY_INPUTS:
        for mn in (1, 4, 8):
            zr, zd = fam(real[real.input == inp], mn, datasets.GROUP), fam(dec[dec.input == inp], mn, datasets.GROUP)
            dz = np.sort(zd.values)
            dist.append(dict(dataset=name, input=inp, min_sections=mn, n_decoy=len(dz), n_real=len(zr),
                             mean=dz.mean() if len(dz) else np.nan, sd=dz.std(ddof=1) if len(dz) > 1 else np.nan,
                             q95=np.quantile(dz, .95) if len(dz) else np.nan, q99=np.quantile(dz, .99) if len(dz) else np.nan,
                             max=dz.max() if len(dz) else np.nan))
            for h, z in zr.sort_values(ascending=False).items():
                ge = int(len(dz) - np.searchsorted(dz, z, side='left'))          # decoys with combined z >= z
                rank.append(dict(dataset=name, input=inp, min_sections=mn, hyp=h, z=z, decoys_ge=ge, n_decoy=len(dz),
                                 emp=(1 + ge) / (1 + len(dz)) if len(dz) else np.nan))
    D, K = pd.DataFrame(dist), pd.DataFrame(rank, columns=['dataset', 'input', 'min_sections', 'hyp', 'z', 'decoys_ge', 'n_decoy', 'emp'])
    for df, fn in ((D, 'decoy_dist.csv'), (K, 'rank.csv')):
        with open(f'{out}/{fn}', 'x') as fh:
            df.assign(note=NOTE).to_csv(fh, index=False)
    with open(f'{out}/info.json', 'x') as fh:
        json.dump(dict(dataset=name, run='run2', sections=list(man), sections_with_boundaries=done,
                       script_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
                       decoy_list_sha256=next(iter(man.values()))['decoy']['decoy_list_sha256'], note=NOTE), fh, indent=1)
    print(f'== {name}'); print(D[D.min_sections == 8].round(3).to_string(index=False))
    print(K[(K.min_sections == 8) & K.input.isin(['model', 'magic'])].groupby('input').head(6).round(4).to_string(index=False))
    print('->', out)


if __name__ == '__main__':
    for n in (sys.argv[1:] or ('dlpfc', 'abca1', 'her2')):
        run(n)
