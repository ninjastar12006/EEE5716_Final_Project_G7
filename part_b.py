"""
Part B: Machine learning modeling attack on k-XOR arbiter PUFs (k = 2..5).

Attack model
------------
Logistic regression with a product-of-tanh output (Ruehrmair et al. 2010,
Wisiol et al. 2022). Each of the k arbiter chains is modeled by its own
linear delay model on the parity features phi(c) (65 = 64 stages + bias):

    delta_j(c) = w_j . phi(c)                      j = 1..k
    z(c)       = prod_j tanh(delta_j(c))           in (-1, 1)
    P(r = 1)   = (1 - z) / 2                       (r = 1 <=> XORed delta < 0)

The weights W (k x 65) are trained with Adam on the binary cross-entropy of
the noisy training responses. At prediction time the hard decision is
    r_hat = 1  if  prod_j sign(delta_j) < 0  else 0.

Data splits (per k)
-------------------
The last 20,000 CRPs of every training file are never used for training:
    * "val"     (first 10,000 of them): early stopping and restart selection
    * "holdout" (last 10,000):          the accuracy we report
Training subsets of size N are taken from the beginning of the file.

Outputs
-------
    results/part_b_curve.csv     accuracy vs. N for every k and seed
    results/part_b_summary.csv   CRPs needed for 90% and timing per k
    results/part_b_final.csv     final models used for the test predictions
    images/PartB_*.png           learning curves and scaling plots
    predictions/pred_xor_k<k>.txt  hidden-test predictions (one 0/1 per line)

Run:  py part_b.py            (full run, ~20-30 min on a 16-thread laptop CPU)
      py part_b.py --quick    (smaller grid, for a smoke test)
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")  # write figures to files, no window needed
import matplotlib.pyplot as plt

from load_crps import load_train, load_test_challenges, save_predictions
from puf_sim import phi

# ---------------------------------------------------------------------------
# Settings (all reported in the paper)
# ---------------------------------------------------------------------------
KS = [2, 3, 4, 5]
N_VAL = 10_000          # early-stopping / model-selection split
N_HOLDOUT = 10_000      # reporting split
TARGET_ACC = 0.90       # accuracy threshold asked for in the assignment
SEEDS = [0, 1, 2, 3, 4]  # one independent training run per seed

# Training-set sizes tried for each k (bounded by the file size minus 20k).
N_GRID = {
    2: [500, 1_000, 2_000, 3_000, 5_000, 10_000, 20_000, 50_000, 80_000],
    3: [2_000, 5_000, 10_000, 20_000, 30_000, 50_000, 100_000, 180_000],
    4: [5_000, 10_000, 15_000, 20_000, 30_000, 50_000, 100_000, 480_000],
    5: [30_000, 50_000, 75_000, 100_000, 150_000, 200_000, 300_000, 980_000],
}
N_GRID_QUICK = {
    2: [1_000, 5_000, 20_000],
    3: [5_000, 20_000, 50_000],
    4: [20_000, 100_000],
    5: [100_000, 300_000],
}

# Optimizer hyper-parameters (chosen on simulated PUFs and the val split).
LR = 0.02               # Adam learning rate
MAX_EPOCHS = 500
PATIENCE = 60           # epochs without val improvement before stopping (XOR LR has long plateaus)
INIT_SD = 0.1           # std of the random initial weights
FINAL_RESTARTS = 5      # restarts for the final (submission) models

torch.set_num_threads(os.cpu_count() or 1)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def predict(W, X):
    """Hard 0/1 prediction of a k-XOR model with weights W (k x 65)."""
    with torch.no_grad():
        s = torch.prod(torch.sign(X @ W.T), dim=1)
    return (s < 0).to(torch.uint8)


def accuracy(W, X, y):
    return (predict(W, X) == y).float().mean().item()


def train_xor_lr(X, y, Xv, yv, k, seed):
    """
    Train one product-of-tanh LR model.

    X, y   : training features (N x 65, float32) and 0/1 labels (uint8)
    Xv, yv : validation split used for early stopping
    Returns (best weights, best val accuracy, epochs run, wall-clock seconds).
    """
    gen = torch.Generator().manual_seed(seed)
    W = torch.nn.Parameter(torch.randn(k, X.shape[1], generator=gen) * INIT_SD)
    opt = torch.optim.Adam([W], lr=LR)
    yf = y.float()
    N = X.shape[0]
    # Mini-batch size: ~16 steps per epoch, between 256 and 16384 CRPs.
    bs = int(np.clip(N // 16, 256, 16_384))

    best_acc, best_W, stall = -1.0, W.detach().clone(), 0
    t0 = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        perm = torch.randperm(N, generator=gen)
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            z = torch.prod(torch.tanh(X[idx] @ W.T), dim=1)
            p1 = ((1.0 - z) / 2.0).clamp(1e-6, 1 - 1e-6)
            loss = torch.nn.functional.binary_cross_entropy(p1, yf[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = accuracy(W.detach(), Xv, yv)
        if acc > best_acc + 1e-4:
            best_acc, best_W, stall = acc, W.detach().clone(), 0
        else:
            stall += 1
            if stall >= PATIENCE:
                break
    return best_W, best_acc, epoch, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_split(k):
    """Parity features and labels split into train pool / val / holdout."""
    C, r = load_train(f"data/xor_k{k}_train.npz")
    X = torch.from_numpy(phi(C))
    y = torch.from_numpy(r)
    n_pool = len(r) - N_VAL - N_HOLDOUT
    return (X[:n_pool], y[:n_pool],
            X[n_pool:n_pool + N_VAL], y[n_pool:n_pool + N_VAL],
            X[n_pool + N_VAL:], y[n_pool + N_VAL:])


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def learning_curves(grid):
    """Accuracy vs. training-set size for every k and seed."""
    rows = []
    for k in KS:
        Xp, yp, Xv, yv, Xh, yh = load_split(k)
        for N in grid[k]:
            N = min(N, len(yp))
            for seed in SEEDS:
                W, val_acc, epochs, secs = train_xor_lr(Xp[:N], yp[:N], Xv, yv, k, seed)
                hold_acc = accuracy(W, Xh, yh)
                rows.append(dict(k=k, N=N, seed=seed, val_acc=val_acc,
                                 holdout_acc=hold_acc, epochs=epochs, train_s=secs))
                print(f"k={k} N={N:>7} seed={seed} holdout={hold_acc:.4f} "
                      f"epochs={epochs:>3} time={secs:6.1f}s", flush=True)
    return rows


def summarize(rows):
    """
    CRPs needed for 90%: the smallest N in the grid whose MEDIAN holdout accuracy
    over the seeds is >= 90% (the median ignores a single failed run), plus the
    fraction of seeds that succeeded and the mean training time at that N.
    """
    summary = []
    for k in KS:
        sub = [r for r in rows if r["k"] == k]
        Ns = sorted({r["N"] for r in sub})
        hit = None
        for N in Ns:
            accs = [r["holdout_acc"] for r in sub if r["N"] == N]
            if np.median(accs) >= TARGET_ACC:
                hit = N
                break
        if hit is None:
            summary.append(dict(k=k, N_90=None, success_rate=0.0,
                                mean_time_s=None, mean_acc=None))
            continue
        at = [r for r in sub if r["N"] == hit]
        summary.append(dict(
            k=k, N_90=hit,
            success_rate=np.mean([r["holdout_acc"] >= TARGET_ACC for r in at]),
            mean_time_s=np.mean([r["train_s"] for r in at]),
            mean_acc=np.mean([r["holdout_acc"] for r in at]),
        ))
    return summary


def final_models():
    """
    Best model per k: train on the whole training pool with FINAL_RESTARTS
    random restarts, keep the restart with the best val accuracy, report it
    on the holdout split, and predict the hidden test challenges.
    """
    os.makedirs("predictions", exist_ok=True)
    out = []
    for k in KS:
        Xp, yp, Xv, yv, Xh, yh = load_split(k)
        best = None
        t0 = time.perf_counter()
        for restart in range(FINAL_RESTARTS):
            W, val_acc, epochs, secs = train_xor_lr(Xp, yp, Xv, yv, k, 1000 + restart)
            print(f"[final] k={k} restart={restart} val={val_acc:.4f} ({secs:.1f}s)", flush=True)
            if best is None or val_acc > best[1]:
                best = (W, val_acc)
        total = time.perf_counter() - t0
        W, val_acc = best
        hold_acc = accuracy(W, Xh, yh)

        Ct = load_test_challenges(f"data/xor_k{k}_test_challenges.npz")
        pred = predict(W, torch.from_numpy(phi(Ct))).numpy()
        save_predictions(pred, f"predictions/pred_xor_k{k}.txt")
        np.save(f"results/weights_xor_k{k}.npy", W.numpy())
        out.append(dict(k=k, N_train=len(yp), val_acc=val_acc, holdout_acc=hold_acc,
                        total_train_s=total, test_frac_ones=float(pred.mean())))
        print(f"[final] k={k} holdout={hold_acc:.4f} -> predictions/pred_xor_k{k}.txt")
    return out


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot(rows, summary):
    # 1) learning curves: holdout accuracy vs N, mean +- std over seeds
    fig, ax = plt.subplots(figsize=(6, 4))
    for k in KS:
        Ns = sorted({r["N"] for r in rows if r["k"] == k})
        acc = np.array([[r["holdout_acc"] for r in rows if r["k"] == k and r["N"] == N]
                        for N in Ns])
        ax.errorbar(Ns, acc.mean(1), yerr=acc.std(1), marker="o", capsize=3,
                    label=f"k = {k}")
    ax.axhline(TARGET_ACC, color="gray", ls=":", label="90% target")
    ax.set_xscale("log")
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("Training CRPs")
    ax.set_ylabel("Holdout accuracy (noisy labels)")
    ax.set_title("k-XOR arbiter PUF: LR (product of tanh)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig("images/PartB_LearningCurves.png", dpi=200)

    # 2) CRPs needed and training time against k
    ok = [s for s in summary if s["N_90"] is not None]
    ks = [s["k"] for s in ok]
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.semilogy(ks, [s["N_90"] for s in ok], "o-", color="C0", label="CRPs for 90%")
    ax1.set_xlabel("k (number of XORed chains)")
    ax1.set_ylabel("Training CRPs for 90% accuracy", color="C0")
    ax1.set_xticks(KS)
    ax2 = ax1.twinx()
    ax2.semilogy(ks, [s["mean_time_s"] for s in ok], "s--", color="C3",
                 label="Training time")
    ax2.set_ylabel("Mean training time at that N [s]", color="C3")
    ax1.set_title("Attack cost vs. number of XORed chains")
    ax1.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig("images/PartB_Scaling.png", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small grid smoke test")
    ap.add_argument("--skip-curves", action="store_true",
                    help="only train the final models and write predictions")
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    os.makedirs("images", exist_ok=True)

    if not args.skip_curves:
        rows = learning_curves(N_GRID_QUICK if args.quick else N_GRID)
        summary = summarize(rows)
        write_csv(rows, "results/part_b_curve.csv")
        write_csv(summary, "results/part_b_summary.csv")
        plot(rows, summary)
        for s in summary:
            print(s)

    final = final_models()
    write_csv(final, "results/part_b_final.csv")
    for f in final:
        print(f)


if __name__ == "__main__":
    main()
