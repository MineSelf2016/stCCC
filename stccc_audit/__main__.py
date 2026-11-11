"""Command line: python -m stccc_audit --h5ad s1.h5ad s2.h5ad --label-key layer --inputs norm smooth magic \
                    --serial 0,1 --out report.csv"""
import argparse
from pathlib import Path
import anndata as ad
from . import Section, run


def main():
    ap = argparse.ArgumentParser(description='Reliability audit of spatial LR communication inputs')
    ap.add_argument('--h5ad', nargs='+', required=True, help='one AnnData per section (integer counts in X or --layer)')
    ap.add_argument('--label-key', required=True, help='obs column with regions or layers')
    ap.add_argument('--spatial-key', default='spatial'); ap.add_argument('--layer', default=None)
    ap.add_argument('--inputs', nargs='+', default=['norm', 'smooth'])
    ap.add_argument('--serial', nargs='*', default=[], help='adjacent sections as i,j (0-based, order of --h5ad)')
    ap.add_argument('--scan-k', type=int, default=6, help='neighbours of the k-NN interface-scan graph (8 for a square ST array)')
    ap.add_argument('--scan-graph', default='knn', choices=['knn', 'visium_array', 'hex'],
                    help="interface-scan graph: symmetrised k-NN, Visium first ring from array indices, or first ring from spot centres")
    ap.add_argument('--array-keys', nargs=2, default=None, metavar=('ROW', 'COL'),
                    help="obs columns with Visium array_row and array_col (for --scan-graph visium_array)")
    ap.add_argument('--seed', type=int, default=0, help='seed of count splitting, downsampling and null draws')
    ap.add_argument('--fit-seed', type=int, default=0, help='seed passed to built-in inputs that are fitted (magic, scvi, stccc)')
    ap.add_argument('--no-interface', action='store_true')
    ap.add_argument('--out', default=None, help='report prefix: writes <out>.csv, <out>_sections.csv, <out>_pairs.csv')
    ap.add_argument('--force', action='store_true', help='overwrite existing report files')
    a = ap.parse_args()
    outs = None
    if a.out:                                                       # three distinct paths, checked before any work
        base = Path(a.out); base = base.with_suffix('') if base.suffix.lower() == '.csv' else base
        outs = [base.with_name(base.name + s + '.csv') for s in ('', '_sections', '_pairs')]
        exist = [str(p) for p in outs if p.exists()]
        if exist and not a.force:
            ap.error(f'report files exist (use --force to overwrite): {exist}')
    secs = [Section.from_anndata(ad.read_h5ad(f), a.label_key, a.spatial_key, a.layer, name=f.rsplit('/', 1)[-1].rsplit('.', 1)[0],
                                 scan_k=a.scan_k, scan_graph=a.scan_graph, array_keys=a.array_keys) for f in a.h5ad]
    rep = run(secs, a.inputs, serial=[tuple(int(x) for x in p.split(',')) for p in a.serial], interface=not a.no_interface,
              seed=a.seed, fit_seed=a.fit_seed)
    S = rep.summary(); print(S.to_string())
    try:
        print(rep.recommend()[1])
    except Exception as e:                                          # the report is still written
        print('no recommendation:', e)
    if outs:
        mode = 'w' if a.force else 'x'
        for D, p in zip((S, rep.per_section, rep.per_pair), outs):    # every file is written, also when empty, so that
            with open(p, mode) as fh:                                  # --force never leaves an earlier run's pairs behind
                D.to_csv(fh)


if __name__ == '__main__':
    main()
