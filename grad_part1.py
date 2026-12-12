import argparse

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.kernel_approximation import RBFSampler
from sklearn.metrics import accuracy_score
from load_crps import load_crpsets, load_train, load_test_challenges, save_predictions
from part_b import accuracy as xor_accuracy, train_xor_lr
from puf_sim import phi

import os
import time
from pathlib import Path
import matplotlib

matplotlib.use("Agg")  # write figures to files, no window needed
import matplotlib.pyplot as plt

# Training-set sizes tried for each k (bounded by the file size minus 100k).
N_GRID = {
    4: [5_000, 10_000, 15_000, 20_000, 30_000, 50_000, 100_000, 400_000],
    5: [30_000, 50_000, 75_000, 100_000, 150_000, 200_000, 300_000, 900_000],
}
N_GRID_QUICK = {
    4: [20_000, 100_000],
    5: [100_000, 300_000],
}
LR_RESTARTS = 5
torch.set_num_threads(os.cpu_count() or 1)

# ---------------------------------------------------------------------------
# Attack Model Comparison
# ---------------------------------------------------------------------------
def attack_models(k, sample_counts, C, r, seed=37):
    """Evaluate XOR attack models, selecting product-of-tanh restarts by validation accuracy."""

    X_train, X_test, y_train, y_test = split_data(C, r, sample_counts, seed)

    lr_accuracies = []
    print("Product-of-tanh LR Model Performance:")
    X_test_t = torch.as_tensor(X_test, dtype=torch.float32)
    y_test_t = torch.as_tensor(y_test, dtype=torch.uint8)
    for sample_count in sample_counts:
        X_subset = X_train[:sample_count]
        y_subset = y_train[:sample_count]
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_subset,
            y_subset,
            test_size=0.1,
            random_state=seed,
            stratify=y_subset,
        )
        X_fit_t = torch.as_tensor(X_fit, dtype=torch.float32)
        y_fit_t = torch.as_tensor(y_fit, dtype=torch.uint8)
        X_val_t = torch.as_tensor(X_val, dtype=torch.float32)
        y_val_t = torch.as_tensor(y_val, dtype=torch.uint8)
        restart_results = []
        for restart in range(LR_RESTARTS):
            """
            print(
                f"Training {sample_count} CRPs: restart "
                f"{restart + 1}/{LR_RESTARTS}",
                flush=True,
            )
            """
            W, val_accuracy, epochs, runtime = train_xor_lr(
                X_fit_t,
                y_fit_t,
                X_val_t,
                y_val_t,
                k,
                seed + restart,
            )
            holdout_accuracy = xor_accuracy(W, X_test_t, y_test_t)
            restart_results.append(
                (val_accuracy, W, epochs, runtime, holdout_accuracy)
            )

        best_result = max(restart_results, key=lambda result: result[0])
        holdout_accuracies = [result[4] for result in restart_results]
        mean_holdout = float(np.mean(holdout_accuracies))
        std_holdout = float(np.std(holdout_accuracies, ddof=1))
        total_runtime = sum(result[3] for result in restart_results)
        lr_accuracies.append(best_result[4])
        print(
            f"{sample_count} CRPs: best val={best_result[0]:.3f}, \n"
            f"selected holdout={best_result[4]:.3f}; \n"
            f"holdout across {LR_RESTARTS} restarts="
            f"{mean_holdout:.3f} +/- {std_holdout:.3f}; \n"
            f"selected run={best_result[2]} epochs; \n"
            f"total train time={total_runtime:.2f} seconds\n"
        )
    print()

    sgd_accuracies = []
    sgd_runtimes = []
    rbf_pipeline = make_pipeline(
        RBFSampler(gamma=1.0, n_components=1000, random_state=42),
        SGDClassifier(max_iter=1000, tol=1e-3, random_state=42)
    )
    print("SGD + RBF Approx. Model Performance:")
    for sample_count in sample_counts:
        start_time = time.time()
        rbf_pipeline.fit(X_train[:sample_count], y_train[:sample_count])
        sgd_runtimes.append(time.time() - start_time)
        predictions = rbf_pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        sgd_accuracies.append(accuracy)
        print(f"""{sample_count} CRPs Accuracy: {accuracy:.3f}
              Runtime: {sgd_runtimes[-1]:.2f} seconds\n""")
    print()

    mlp_accuracies = []
    mlp_runtimes = []
    print("PyTorch MLP Model Performance:")
    for sample_count in sample_counts:
        X_mlp = torch.as_tensor(
            X_train[:sample_count], dtype=torch.float32
        )
        y_mlp = torch.as_tensor(
            y_train[:sample_count], dtype=torch.float32
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = torch.nn.Sequential(
                torch.nn.Linear(X_mlp.shape[1], 100),
                torch.nn.ReLU(),
                torch.nn.Linear(100, 1),
            )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=0.001, weight_decay=1e-4
        )
        loss_fn = torch.nn.BCEWithLogitsLoss()
        generator = torch.Generator().manual_seed(seed)
        batch_size = int(np.clip(len(X_mlp) // 16, 256, 16_384))
        best_loss = float("inf")
        epochs_without_improvement = 0
        start_time = time.time()
        for epoch in range(1000):
            model.train()
            permutation = torch.randperm(len(X_mlp), generator=generator)
            epoch_loss = 0.0
            for start in range(0, len(X_mlp), batch_size):
                indices = permutation[start:start + batch_size]
                logits = model(X_mlp[indices]).squeeze(1)
                loss = loss_fn(logits, y_mlp[indices])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(indices)

            epoch_loss /= len(X_mlp)
            if best_loss - epoch_loss > 1e-4:
                best_loss = epoch_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= 10:
                    break

        mlp_runtimes.append(time.time() - start_time)
        model.eval()
        with torch.no_grad():
            predictions = (model(X_test_t).squeeze(1) >= 0).to(torch.uint8).numpy()
        accuracy = accuracy_score(y_test, predictions)
        mlp_accuracies.append(accuracy)
        print(f"""{sample_count} CRPs Accuracy: {accuracy:.3f} ({epoch + 1} epochs)
              Runtime: {mlp_runtimes[-1]:.2f} seconds\n""")
    print()

    # Plot Graphs of Accuracy vs. # Training CRPs for all three models
    """
    plot(
        sample_counts,
        [("XOR LR", lr_accuracies), ("SGD + RBF", sgd_accuracies), ("MLP", mlp_accuracies)],
        f"Grad_Accuracy_XOR{k}.png",
    )
    """

    return (lr_accuracies, sgd_accuracies, mlp_accuracies)

# ---------------------------------------------------------------------------
# Data Processing Helper Functions
# ---------------------------------------------------------------------------
def split_data(C0, r0, sample_counts, random_seed):
    """Split the data into training and test sets based on the sample counts."""
    C0 = phi(C0)  # Apply Parity Transformation to Challenges to make the response a linear problem
    X_train, X_test, y_train, y_test = train_test_split(
        C0,
        r0,
        train_size=int(sample_counts[-1]),
        random_state=random_seed,
        stratify=r0,
    )
    return (X_train, X_test, y_train, y_test)

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def plot(sample_counts, model_list, filename):
    fig, ax = plt.subplots()
    for threshold in (0.80, 0.95):
        ax.axhline(threshold, color="gray", linestyle=":", label=f"{threshold:.2f} accuracy")

    # Calculate estimated # CRPs to reach 80% and 95% accuracy for all models in model_list
    intersections = {}
    for model_name, accuracies in model_list:
        curve_model = PchipInterpolator(sample_counts, accuracies)
        curve_x = np.unique(
            np.concatenate(
                (np.linspace(sample_counts[0], sample_counts[-1], 500), sample_counts)
            )
        )
        line, = ax.plot(
            curve_x,
            curve_model(curve_x),
            label=f"{model_name} learning curve",
        )
        ax.scatter(
            sample_counts,
            accuracies,
            color=line.get_color(),
            zorder=3,
            label=f"{model_name} measured accuracy",
        )
        intersections[model_name] = {}

        for threshold in (0.80, 0.95):
            x_intersections = sorted(
                float(root)
                for root in curve_model.solve(threshold, extrapolate=False)
                if np.isfinite(root) and sample_counts[0] <= root <= sample_counts[-1]
            )
            intersections[model_name][threshold] = x_intersections

            for x_value in x_intersections:
                ax.scatter(x_value, threshold, color="black", marker="x", zorder=4)
                print(
                    f"{model_name} {threshold:.2f} accuracy intersection: "
                    f"approximately {x_value:.0f} CRPs"
                )

            if not x_intersections:
                print(
                    f"No {threshold:.2f} accuracy intersection for {model_name} within "
                    f"the measured {sample_counts[0]:.0f}-{sample_counts[-1]:.0f} CRP range."
                )

    table_rows = []
    for threshold in (0.80, 0.95):
        for model_name, _ in model_list:
            model_values = ", ".join(
                f"{value:,.0f}" for value in intersections[model_name][threshold]
            ) or "Not reached"
            table_rows.append([f"{threshold:.0%}", model_name, model_values])

    intersection_table = ax.table(
        cellText=table_rows,
        colLabels=["Target", "Model", "# CRPs"],
        loc="right",
        bbox=[1.05, 0.02, 0.39, 0.19],
    )
    intersection_table.auto_set_font_size(False)
    intersection_table.set_fontsize(8)

    ax.set_xscale("linear")
    ax.set_xlim(0, sample_counts[-1] + 100_000)
    ax.set_ylim(0.5, 1.0)
    ax.set_xticks(np.arange(0, sample_counts[-1] + 100_000 + 1, 2000))
    ax.set_xlabel("Training CRPs")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs. # Training CRPs")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()

    # Save the figure to a file
    save_unique_fig(fig, Path("images") / filename, dpi=200)

def save_unique_fig(fig, filepath, **kwargs):
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.suffix:
        raise ValueError("Figure output path must include an image extension.")

    counter = 0
    while True:
        new_path = (
            path
            if counter == 0
            else path.with_name(f"{path.stem}_{counter}{path.suffix}")
        )
        try:
            output = new_path.open("xb")
        except FileExistsError:
            counter += 1
            continue

        with output:
            fig.savefig(output, format=new_path.suffix.lstrip(".").lower(), **kwargs)
        break

    print(f"Saved figure to: {new_path}")
    plt.close(fig)

def main():
    # Attack k = 4 XOR arbiter PUF
    C0, r0 = load_train("data/xor_k4_train.npz")
    attack_models(4, N_GRID[4], C0, r0)

    # Attack k = 5 XOR arbiter PUF
    C1, r1 = load_train("data/xor_k5_train.npz")
    attack_models(5, N_GRID[5], C1, r1)


if __name__ == "__main__":
    main()