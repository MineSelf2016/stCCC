"""Small synthetic checks of the audit's input validation, scan graphs and nulls (no data needed, seconds):
    python -m stccc_audit.tests.test_units"""
import numpy as np
from stccc_audit.core import Section, scan_graph, _z


def raises(f, *a, **k):
    try:
        f(*a, **k)
    except ValueError:
        return True
    return False


# Visium lattice: rows 0-9, cols 0-19 with row + col even; interior spots have six first-ring neighbours
rc = np.array([(r, c) for r in range(10) for c in range(20) if (r + c) % 2 == 0], float)
ei, ej = scan_graph(rc, 'visium_array')
deg = np.bincount(np.r_[ei, ej], minlength=len(rc))
inner = (rc[:, 0] > 0) & (rc[:, 0] < 9) & (rc[:, 1] > 1) & (rc[:, 1] < 18)
assert (deg[inner] == 6).all() and deg.max() == 6 and (ei < ej).all() and len(set(zip(ei, ej))) == len(ei)
assert (np.abs(rc[ei, 0] - rc[ej, 0]) <= 1).all()
# the same lattice as spot centres (x = col, y = row * sqrt 3, arbitrary scale) gives the same graph with 'hex'
xy = np.c_[rc[:, 1], rc[:, 0] * np.sqrt(3)] * 37.5
assert set(zip(*scan_graph(xy, 'hex'))) == set(zip(ei, ej))
# no axis is guessed. The index lattice is symmetric under swapping row and col, so a swapped order cannot be detected
# from the indices of a small crop: it builds a different graph, which is why the order (array_row, array_col) is a
# documented requirement and array_keys names the columns explicitly
assert set(zip(*scan_graph(rc[:, ::-1], 'visium_array'))) != set(zip(ei, ej))
assert raises(scan_graph, np.c_[rc[:, 0] + 80, rc[:, 1]], 'visium_array')        # row index beyond the Visium range
assert raises(scan_graph, np.r_[rc, rc[:1]], 'visium_array')                      # duplicate spot
assert raises(scan_graph, rc + 0.5, 'visium_array')                               # not integer indices
# symmetrised k-NN: undirected, each edge once, every unit has at least k neighbours
rng = np.random.default_rng(0); P = rng.uniform(size=(300, 2))
a, b = scan_graph(P, 'knn', 6); d = np.bincount(np.r_[a, b], minlength=300)
assert (a < b).all() and len(set(zip(a, b))) == len(a) and d.min() >= 6
# raw counts are required; shapes must agree
C = rng.poisson(2, size=(len(rc), 5)); lab = np.array(['A'] * len(rc), object); g = list('abcde')
Section(counts=C, xy=rc, labels=lab, genes=g)
assert raises(Section, counts=np.log1p(C) + 0.3, xy=rc, labels=lab, genes=g)
assert raises(Section, counts=-C, xy=rc, labels=lab, genes=g)
assert raises(Section, counts=C, xy=rc[:-1], labels=lab, genes=g)
# z: zero-variance null -> NaN, otherwise (obs - mean) / sd
z = _z(np.array([[1.0, 2.0]]), np.array([[[1.0, 1.0, 1.0], [0.0, 1.0, 2.0]]]))
assert np.isnan(z[0, 0]) and np.isclose(z[0, 1], (2 - 1) / np.std([0, 1, 2]))
# scoring graph: a duplicate coordinate never replaces the unit itself; k distinct neighbours, no self-loops
from stccc_audit.core import knn
Q = np.r_[P, P[:5]]                                                                # five duplicated positions
idx, _ = knn(Q, 4)
assert idx.shape == (len(Q), 4) and not (idx == np.arange(len(Q))[:, None]).any()
assert all(len(set(r)) == 4 for r in idx)
# recommend(): depth screen on unrounded mean |rho| (no cancelling of +0.9 / -0.9, 0.1004 > 0.1); NaN metrics handled
import pandas as pd
from stccc_audit.audit import Report
ps = pd.DataFrame(dict(section=['s1', 's2'] * 3, depth_spot=[0.9, -0.9, 0.1004, 0.1004, 0.02, 0.03],
                       unit_splithalf=[0.9, 0.9, 0.95, 0.95, 0.5, 0.6]), index=['a', 'a', 'b', 'b', 'c', 'c'])
assert Report(ps, pd.DataFrame()).recommend()[0] == 'c'
ps.loc['c', 'unit_splithalf'] = np.nan
assert Report(ps, pd.DataFrame()).recommend()[0] is None
print('OK')
