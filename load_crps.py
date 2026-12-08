"""
Loader for the Project 2 datasets.

    from load_crps import load_train, load_test_challenges, load_crpsets
    C, r = load_train("data/xor_k4_train.npz")      # C: (N, 64) uint8 0/1, r: (N,) uint8 0/1
    Ct = load_test_challenges("data/xor_k4_test_challenges.npz")
    C0, r0 = load_crpsets("data/CRPSets.csv")         # the original 12000 x 65 set

Prediction files you submit for the hidden test sets must be plain text with
one 0/1 value per line, in the same order as the test challenges, named for
example  pred_xor_k4.txt . Use save_predictions() below.
"""
import numpy as np


def _unpack(P, n):
    return np.unpackbits(P, axis=1)[:, :n]


def load_train(path):
    d = np.load(path)
    return _unpack(d["challenges_packed"], int(d["n"])), d["responses"].astype(np.uint8)


def load_test_challenges(path):
    d = np.load(path)
    return _unpack(d["challenges_packed"], int(d["n"]))


def load_repeated(path):
    """Repeated-measurement set: challenges, number of 1s, number of measurements."""
    d = np.load(path)
    return _unpack(d["challenges_packed"], int(d["n"])), d["ones"], int(d["repeats"])


def load_crpsets(path="data/CRPSets.csv"):
    X = np.loadtxt(path, delimiter=",", dtype=np.uint8)
    return X[:, :64], X[:, 64]


def save_predictions(pred, path):
    np.savetxt(path, np.asarray(pred).astype(np.uint8), fmt="%d")


if __name__ == "__main__":
    import glob
    for f in sorted(glob.glob("data/*_train.npz")):
        C, r = load_train(f)
        print(f"{f}: {C.shape[0]} CRPs, {C.shape[1]} stages, fraction of 1s = {r.mean():.3f}")
    C0, r0 = load_crpsets()
    print(f"data/CRPSets.csv: {C0.shape[0]} CRPs, fraction of 1s = {r0.mean():.3f}")
