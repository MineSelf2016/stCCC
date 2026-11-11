"""Provenance of the manuscript's interface scan v2 (run2) for the released scripts.

Every run2 manifest records the sha256 of iface_v2.py and datasets.py, and the summary scripts refuse results written
by other versions. The released copies differ from the copies that produced the manuscript's run2 only in comments and
in how the DLPFC data folder is located (an absolute path, here STCCC_DATA); the computations are identical. The pairs
below let the released copies accept the manuscript's run2 outputs (figshare source data) and nothing else."""
MANUSCRIPT = {'datasets_py': '6d3ca29f4e2d0e465ce4899553577e13e45446d345590deaca7aab095144bcc3',
              'script': '25aac099eae4bc9866406184ce35ba62c1e0eff7b711430e5592e811edc41f6e'}
RELEASE = {'datasets_py': '09e9ad8bb4f7114bf961a191aabc5a09b71d6ceab521737494566844370f2bdb',
           'script': '6304473925d542a8a0f58ef21c0c329fdff303488490072a1bd9714c03f63168'}


def same_code(kind, recorded, current):
    """True if a manifest's recorded hash (kind: 'datasets_py' or 'script' = iface_v2.py) matches the current file."""
    return recorded == current or (recorded == MANUSCRIPT[kind] and current == RELEASE[kind])
