"""
Part B item 4: effect of measurement noise on the reachable accuracy.

Question: which accuracy can a PERFECT model (one that knows the exact delay
weights) reach when it is scored against a single noisy measurement?

A perfect model outputs the stable (noise-free) response r*. A single
measurement r disagrees with r* with probability e = P(r != r*), so the best
possible accuracy on noisy labels is 1 - e. For a k-XOR PUF where each chain
flips independently with probability p (for a given challenge class), the XOR
flips when an odd number of chains flip:
        e_k = (1 - (1 - 2p)^k) / 2
so the ceiling drops as k grows even when every chain is equally noisy.

Three estimates:
  1. Repeated measurements (data/xor_k4_repeated.npz, 15 measurements per
     challenge): ceiling = mean over challenges of max(m, 15 - m) / 15.
     This file is used for noise statistics only, never for training.
  2. Simulation with puf_sim.XorArbiterPUF: ceiling vs. noisiness and k, and
     the noisiness value that reproduces the accuracy plateaus we observe on
     the provided data (results/part_b_final.csv).
  3. Train-on-noisy / score-on-stable experiment on a simulated 4-XOR PUF
     with matched noise: the model is more accurate against the stable
     responses (what the TAs score) than against noisy labels.

Outputs: results/part_b_noise.csv, results/part_b_noise_sim.csv,
         images/PartB_Noise.png
Run:     py part_b_noise.py      (run part_b.py first for the plateau values)
"""
import csv
import os

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from load_crps import load_repeated
from puf_sim import XorArbiterPUF, random_challenges, phi
import part_b

KS = [2, 3, 4, 5]
NOISINESS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1]
N_SIM = 200_000          # challenges per simulated ceiling estimate
SIM_SEEDS = [11, 12, 13]  # independent simulated PUF instances


def ceiling_from_repeats():
    """Best single-measurement accuracy of the majority-vote response."""
    C, ones, reps = load_repeated("data/xor_k4_repeated.npz")
    ones = ones.astype(int)
    agree = np.maximum(ones, reps - ones) / reps
    unstable = np.mean((ones > 0) & (ones < reps))
    return dict(source="xor_k4_repeated", reps=reps,
                ceiling=float(agree.mean()),
                frac_unstable_challenges=float(unstable))


def ceiling_sim(k, noisiness, seed):
    """P(single noisy measurement == stable response) for a simulated k-XOR PUF."""
    puf = XorArbiterPUF(n=64, k=k, seed=seed, noisiness=noisiness)
    C = random_challenges(N_SIM, 64, seed=seed + 1)
    return float(np.mean(puf.eval(C, noisy=True) == puf.eval(C, noisy=False)))


def train_noisy_score_stable(k=4, noisiness=0.03, N=200_000, seed=21):
    """Train our attack on noisy CRPs, score it on noisy vs. stable labels."""
    puf = XorArbiterPUF(n=64, k=k, seed=seed, noisiness=noisiness)
    C = random_challenges(N + 20_000, 64, seed=seed + 1)
    r_noisy = puf.eval(C, noisy=True)
    r_stable = puf.eval(C, noisy=False)
    X = torch.from_numpy(phi(C))
    yn, ys = torch.from_numpy(r_noisy), torch.from_numpy(r_stable)
    W, _, _, _ = part_b.train_xor_lr(X[:N], yn[:N], X[N:N + 10_000], yn[N:N + 10_000], k, 0)
    Xh = X[N + 10_000:]
    return dict(k=k, noisiness=noisiness, N=N,
                acc_vs_noisy=part_b.accuracy(W, Xh, yn[N + 10_000:]),
                acc_vs_stable=part_b.accuracy(W, Xh, ys[N + 10_000:]),
                ceiling_noisy=float((yn[N + 10_000:] == ys[N + 10_000:]).float().mean()))


def main():
    os.makedirs("results", exist_ok=True)

    # 1) repeated measurements
    rep = ceiling_from_repeats()
    print("Repeated-measurement ceiling:", rep)

    # 2) simulated ceilings
    sim_rows = []
    for k in KS:
        for nz in NOISINESS:
            vals = [ceiling_sim(k, nz, s) for s in SIM_SEEDS]
            sim_rows.append(dict(k=k, noisiness=nz, ceiling_mean=np.mean(vals),
                                 ceiling_std=np.std(vals)))
            print(f"sim k={k} noisiness={nz:.3f} ceiling={np.mean(vals):.4f}")
    with open("results/part_b_noise_sim.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sim_rows[0].keys()))
        w.writeheader()
        w.writerows(sim_rows)

    # observed plateaus from the final models (if part_b.py was run)
    observed = {}
    if os.path.exists("results/part_b_final.csv"):
        with open("results/part_b_final.csv") as f:
            for r in csv.DictReader(f):
                observed[int(r["k"])] = float(r["holdout_acc"])

    # 3) train on noisy, score on stable
    demo = train_noisy_score_stable()
    print("Noisy-vs-stable demo:", demo)

    rows = [dict(item="repeated_k4_ceiling", value=rep["ceiling"]),
            dict(item="repeated_k4_frac_unstable", value=rep["frac_unstable_challenges"])]
    rows += [dict(item=f"observed_holdout_k{k}", value=v) for k, v in observed.items()]
    rows += [dict(item=f"demo_{key}", value=val) for key, val in demo.items()]
    with open("results/part_b_noise.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "value"])
        w.writeheader()
        w.writerows(rows)

    # plot: simulated ceiling vs noisiness per k, with the observed plateaus
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, k in enumerate(KS):
        sub = [r for r in sim_rows if r["k"] == k]
        ax.plot([r["noisiness"] for r in sub], [r["ceiling_mean"] for r in sub],
                "o-", color=f"C{i}", label=f"simulated ceiling, k={k}")
        if k in observed:
            ax.axhline(observed[k], color=f"C{i}", ls=":", lw=1)
    ax.axhline(rep["ceiling"], color="black", ls="--", lw=1,
               label="k=4 repeated-measurement ceiling")
    ax.set_xlabel("puf_sim noisiness (noise sd / sd of delay)")
    ax.set_ylabel("Perfect-model accuracy (1 noisy meas.)")
    ax.set_title("Noise ceiling (dotted: our observed holdout accuracy)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("images/PartB_Noise.png", dpi=200)


if __name__ == "__main__":
    main()
