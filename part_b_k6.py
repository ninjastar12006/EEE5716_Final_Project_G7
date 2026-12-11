"""
Author: Kyle Jeter
Description: Runs the Part B attack (part_b.py) on the 6-XOR arbiter PUF. Trains
a final model on the full 1.98M-CRP pool with random restarts, writes
predictions/pred_xor_k6.txt, and optionally (--curve) measures a small learning
curve at 200k, 500k and 1M training CRPs.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

from load_crps import load_test_challenges, save_predictions
from puf_sim import phi
import part_b

K = 6
FINAL_RESTARTS = 5
CURVE_N = [200_000, 500_000, 1_000_000]
CURVE_SEEDS = [0, 1, 2]


def write_csv(rows, path):
    """Write a list of dicts to a CSV file."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", action="store_true")
    ap.add_argument("--restarts", type=int, default=FINAL_RESTARTS)
    ap.add_argument("--curve-only", action="store_true")
    args = ap.parse_args()
    for d in ("results", "predictions"):
        os.makedirs(d, exist_ok=True)

    Xp, yp, Xv, yv, Xh, yh = part_b.load_split(K)
    print(f"k={K}: pool={len(yp)} val={len(yv)} holdout={len(yh)}", flush=True)

    if args.curve_only:
        args.curve = True

    # Final model: train on the whole pool with several random restarts and keep
    # the restart with the best validation accuracy (some runs stay at ~50%).
    best, runs, t0 = None, [], time.perf_counter()
    for restart in range(0 if args.curve_only else args.restarts):
        W, val_acc, epochs, secs = part_b.train_xor_lr(Xp, yp, Xv, yv, K, 1000 + restart)
        hold = part_b.accuracy(W, Xh, yh)
        runs.append(dict(restart=restart, val_acc=val_acc, holdout_acc=hold,
                         epochs=epochs, train_s=secs))
        print(f"[final] k=6 restart={restart} val={val_acc:.4f} holdout={hold:.4f} "
              f"epochs={epochs} ({secs:.1f}s)", flush=True)
        if best is None or val_acc > best[1]:
            best = (W, val_acc, hold)
    total = time.perf_counter() - t0
    if not args.curve_only:
        W, val_acc, hold = best
        write_csv(runs, "results/part_b_k6_restarts.csv")
        np.save("results/weights_xor_k6.npy", W.numpy())
        pred = part_b.predict(W, torch.from_numpy(phi(
            load_test_challenges("data/xor_k6_test_challenges.npz")))).numpy()
        save_predictions(pred, "predictions/pred_xor_k6.txt")
        final = dict(k=K, N_train=len(yp), val_acc=val_acc, holdout_acc=hold,
                     restarts=args.restarts,
                     restarts_ok=sum(r["holdout_acc"] >= 0.9 for r in runs),
                     total_train_s=total, test_frac_ones=float(pred.mean()))
        write_csv([final], "results/part_b_k6_final.csv")
        print("[final]", final, flush=True)

    # Learning curve: holdout accuracy for a few training-set sizes and seeds.
    if args.curve:
        rows = []
        for N in CURVE_N:
            N = min(N, len(yp))
            for seed in CURVE_SEEDS:
                W, va, ep, s = part_b.train_xor_lr(Xp[:N], yp[:N], Xv, yv, K, seed)
                h = part_b.accuracy(W, Xh, yh)
                rows.append(dict(k=K, N=N, seed=seed, val_acc=va, holdout_acc=h,
                                 epochs=ep, train_s=s))
                print(f"k=6 N={N:>7} seed={seed} holdout={h:.4f} epochs={ep} {s:.1f}s",
                      flush=True)
        write_csv(rows, "results/part_b_k6_curve.csv")


if __name__ == "__main__":
    main()