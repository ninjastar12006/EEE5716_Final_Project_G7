"""
Author: Kyle Jeter
Description: Attacks the repeated-measurement 4-XOR PUF (xor_k4_repeated: 100k
challenges, each measured 15 times; a different PUF than xor_k4_train). Compares
an attacker who sees one measurement per challenge with one who uses the majority
vote of all 15, both with the Part B attack from part_b.py, and scores both
against majority labels. Then trains a final model on majority labels and writes
predictions/pred_xor_k4_repeated.txt.
"""
import argparse
import csv
import glob
import os
import time

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from load_crps import load_repeated, load_test_challenges, save_predictions
from puf_sim import phi
import part_b

K = 4
DATA = "data/xor_k4_repeated.npz"
TEST = "data/xor_k4_repeated_test_challenges.npz"
N_VAL = 10_000
N_HOLDOUT = 10_000
TARGET_ACC = 0.90
MODES = ["single", "majority"]
GRID = [5_000, 10_000, 15_000, 20_000, 30_000, 50_000, 80_000]
GRID_QUICK = [10_000, 30_000]
SEEDS = [0, 1, 2, 3, 4]
SEEDS_QUICK = [0]
FINAL_RESTARTS = 5
LABEL_SEED = 12345   # fixes which single measurement the "single" attacker saw


def make_labels(ones, reps, mode):
    """Majority vote of the 15 measurements, or one randomly drawn measurement."""
    if mode == "majority":
        return (2 * ones > reps).astype(np.uint8)          # reps is odd: no ties
    rng = np.random.default_rng(LABEL_SEED)
    return (rng.random(len(ones)) < ones / reps).astype(np.uint8)


def load_data():
    """Parity features, both label sets, and which challenges never flip."""
    C, ones, reps = load_repeated(DATA)
    ones = ones.astype(np.int64)
    X = torch.from_numpy(phi(C))
    labels = {m: torch.from_numpy(make_labels(ones, reps, m)) for m in MODES}
    n_pool = len(ones) - N_VAL - N_HOLDOUT
    stable = (ones == 0) | (ones == reps)
    info = dict(n_challenges=len(ones), reps=reps, n_pool=n_pool,
                frac_unstable=float(1 - stable.mean()),
                frac_ones_majority=float(labels["majority"].float().mean()))
    return X, labels, torch.from_numpy(stable), n_pool, info


def run(quick):
    """Learning curves for both label types, plus CRPs needed for 90% accuracy."""
    X, labels, stable, n_pool, info = load_data()
    print("Data:", info, flush=True)
    v0, h0 = n_pool, n_pool + N_VAL
    Xv, Xh = X[v0:h0], X[h0:]
    yh = labels["majority"][h0:]                      # always score vs. majority
    st_h = stable[h0:]

    rows = []
    for mode in MODES:
        y = labels[mode]
        for N in (GRID_QUICK if quick else GRID):
            N = min(N, n_pool)
            for seed in (SEEDS_QUICK if quick else SEEDS):
                W, val_acc, epochs, secs = part_b.train_xor_lr(
                    X[:N], y[:N], Xv, y[v0:h0], K, seed)
                pred = part_b.predict(W, Xh)
                acc = (pred == yh).float().mean().item()
                acc_st = (pred[st_h] == yh[st_h]).float().mean().item()
                rows.append(dict(labels=mode, N=N, seed=seed, val_acc=val_acc,
                                 holdout_acc=acc, holdout_acc_stable_only=acc_st,
                                 epochs=epochs, train_s=secs))
                print(f"{mode:>8} N={N:>6} seed={seed} holdout={acc:.4f} "
                      f"(stable-only {acc_st:.4f}) epochs={epochs:>3} {secs:5.1f}s",
                      flush=True)

    # CRPs for 90%: smallest N whose median holdout accuracy over seeds is >= 90%.
    summary = []
    for mode in MODES:
        sub = [r for r in rows if r["labels"] == mode]
        Ns = sorted({r["N"] for r in sub})
        hit = next((N for N in Ns
                    if np.median([r["holdout_acc"] for r in sub if r["N"] == N]) >= TARGET_ACC),
                   None)
        top = [r for r in sub if r["N"] == Ns[-1]]
        at = [r for r in sub if r["N"] == hit] if hit else []
        summary.append(dict(
            labels=mode, N_90=hit,
            success_rate=np.mean([r["holdout_acc"] >= TARGET_ACC for r in at]) if at else 0.0,
            mean_time_s_at_N90=np.mean([r["train_s"] for r in at]) if at else None,
            N_max=Ns[-1],
            mean_acc_at_N_max=np.mean([r["holdout_acc"] for r in top]),
            mean_acc_stable_only_at_N_max=np.mean([r["holdout_acc_stable_only"] for r in top])))
    return X, labels, n_pool, rows, summary


def final_model(X, labels, n_pool):
    """Train on all majority labels with restarts and predict the test challenges."""
    y = labels["majority"]
    v0, h0 = n_pool, n_pool + N_VAL
    best, t0 = None, time.perf_counter()
    for restart in range(FINAL_RESTARTS):
        W, val_acc, epochs, secs = part_b.train_xor_lr(
            X[:n_pool], y[:n_pool], X[v0:h0], y[v0:h0], K, 1000 + restart)
        print(f"[final] restart={restart} val={val_acc:.4f} ({secs:.1f}s)", flush=True)
        if best is None or val_acc > best[1]:
            best = (W, val_acc)
    total = time.perf_counter() - t0
    W, val_acc = best
    hold_acc = part_b.accuracy(W, X[h0:], y[h0:])

    test_path = TEST if os.path.exists(TEST) else None
    if test_path is None:
        cands = sorted(glob.glob("data/*repeated*test*.npz"))
        test_path = cands[0] if cands else None
    out = dict(N_train=n_pool, val_acc=val_acc, holdout_acc=hold_acc,
               total_train_s=total, test_file=test_path, test_frac_ones=None)
    np.save("results/weights_xor_k4_repeated.npy", W.numpy())
    if test_path is None:
        print("[final] WARNING: no test-challenge file for xor_k4_repeated found in data/; "
              "no prediction file written.")
    else:
        pred = part_b.predict(W, torch.from_numpy(phi(load_test_challenges(test_path)))).numpy()
        save_predictions(pred, "predictions/pred_xor_k4_repeated.txt")
        out["test_frac_ones"] = float(pred.mean())
        print(f"[final] holdout={hold_acc:.4f} -> predictions/pred_xor_k4_repeated.txt "
              f"({len(pred)} lines)")
    return out


def write_csv(rows, path):
    """Write a list of dicts to a CSV file."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot(rows):
    # Runs either converge or stay at ~50%, so mean +- std would be misleading:
    # plot the fraction of seeds that reach 90% and the accuracy of those runs.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 3))
    names = {"single": "1 measurement / CRP", "majority": "majority of 15"}
    for i, mode in enumerate(MODES):
        Ns = sorted({r["N"] for r in rows if r["labels"] == mode})
        acc = [[r["holdout_acc"] for r in rows if r["labels"] == mode and r["N"] == N]
               for N in Ns]
        ok = [np.mean([a >= TARGET_ACC for a in A]) for A in acc]
        a1.plot(Ns, ok, "o-", color=f"C{i}", label=names[mode])
        pts = [(N, 100 * np.mean([a for a in A if a >= TARGET_ACC]))
               for N, A in zip(Ns, acc) if any(a >= TARGET_ACC for a in A)]
        a2.plot(*zip(*pts), "o-", color=f"C{i}", label=names[mode])
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_xlabel("Training CRPs (challenges)")
        ax.grid(True, which="both", alpha=0.25)
    a1.set_ylabel("Fraction of seeds $\\geq$ 90%")
    a1.set_ylim(-0.05, 1.05)
    a1.legend(fontsize=8)
    a2.set_ylabel("Holdout acc. of converged runs [%]")
    a2.set_title("scored on majority labels", fontsize=9)
    fig.tight_layout()
    fig.savefig("images/PartB_Repeated.png", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    for d in ("results", "images", "predictions"):
        os.makedirs(d, exist_ok=True)
    X, labels, n_pool, rows, summary = run(args.quick)
    write_csv(rows, "results/part_b_repeated_curve.csv")
    write_csv(summary, "results/part_b_repeated_summary.csv")
    plot(rows)
    for s in summary:
        print(s)
    final = final_model(X, labels, n_pool)
    write_csv([final], "results/part_b_repeated_final.csv")
    print(final)


if __name__ == "__main__":
    main()