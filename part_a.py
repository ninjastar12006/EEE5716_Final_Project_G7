import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from load_crps import load_crpsets
from puf_sim import phi


def run_models(C0, r0, random_seed=42):
    """Evaluate SVM and LR across training sizes and plot their test accuracies."""
    x_min, x_max = 0, 12000
    sample_counts = np.array([100, 500, 1000, 2000, 6000, 10000, 11000])
    X_train, X_test, y_train, y_test = train_test_split(
        C0,
        r0,
        train_size=int(sample_counts[-1]),
        random_state=random_seed,
        stratify=r0,
    )

    # Apply Parity Transformation to Challenges to 
    # make the response a linear problem
    X_train = phi(X_train)
    X_test = phi(X_test)

    # Test what happens if stage order is misassumed
    #X_train = phi(np.flip(X_train, axis=1))
    #X_test = phi(np.flip(X_test, axis=1))

    # Test both SVM and LR models with different training sizes
    svm_accuracies = []
    print("SVC Model Performance:")
    for sample_count in sample_counts:
        model = SVC(kernel="rbf", C=1, gamma="scale")
        model.fit(X_train[:sample_count], y_train[:sample_count])
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        svm_accuracies.append(accuracy)
        print(f"{sample_count // 1000}K CRPs Accuracy: {accuracy:.3f}")
    print()

    lr_accuracies = []
    print("LR Model Performance:")
    for sample_count in sample_counts:
        model = LogisticRegression(C=1)
        model.fit(X_train[:sample_count], y_train[:sample_count])
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        lr_accuracies.append(accuracy)
        print(f"{sample_count // 1000}K CRPs Accuracy: {accuracy:.3f}")
    print()

    fig, ax = plt.subplots()
    for threshold in (0.80, 0.95):
        ax.axhline(threshold, color="gray", linestyle=":", label=f"{threshold:.2f} accuracy")

    # Calculate estimated # CRPs to reach 80% and 95% accuracy for both SVM and LR
    intersections = {}
    for model_name, accuracies in (
        ("SVM", svm_accuracies),
        ("LR", lr_accuracies),
    ):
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
        svm_values = ", ".join(
            f"{value:,.0f}" for value in intersections["SVM"][threshold]
        ) or "Not reached"
        lr_values = ", ".join(
            f"{value:,.0f}" for value in intersections["LR"][threshold]
        ) or "Not reached"
        table_rows.append([f"{threshold:.0%}", svm_values, lr_values])

    intersection_table = ax.table(
        cellText=table_rows,
        colLabels=["Target", "SVM CRPs", "LR CRPs"],
        loc="lower right",
        bbox=[0.60, 0.02, 0.39, 0.19],
    )
    intersection_table.auto_set_font_size(False)
    intersection_table.set_fontsize(8)

    ax.set_xscale("linear")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0.5, 1.0)
    ax.set_xticks(np.arange(x_min, x_max + 1, 2000))
    ax.set_xlabel("Training CRPs")
    ax.set_ylabel("Accuracy")
    ax.set_title("SVM and LR Accuracy vs. Training CRPs")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plt.show()
    return intersections

def main():
    C0, r0 = load_crpsets("data/CRPSets.csv")
    print("Running models with random seed 42...")
    run_models(C0, r0, random_seed=42)

    print("Running models with random seed 378...")
    run_models(C0, r0, random_seed=378)

    print("Running models with random seed 242...")
    run_models(C0, r0, random_seed=242)

    print("Running models with random seed 9029...")
    run_models(C0, r0, random_seed=9029)

    print("Running models with random seed 5...")  
    run_models(C0, r0, random_seed=5)

if __name__ == "__main__":
    main()