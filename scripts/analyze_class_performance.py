
from pathlib import Path
import csv
import itertools
import json
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "official_test"
    / "aggregated"
)

METRICS_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "official_test"
    / "class_analysis"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "official_test"
    / "class_analysis"
)

METHODS = ["Scratch", "ImageNet", "SimCLR"]

FRACTIONS = [10, 25, 50, 100]

SEEDS = [42, 123, 3407]

CLASS_NAMES = [
    "airplane",
    "bird",
    "car",
    "cat",
    "deer",
    "dog",
    "horse",
    "monkey",
    "ship",
    "truck",
]

COLORS = {
    "Scratch": "#64748B",
    "ImageNet": "#2563EB",
    "SimCLR": "#0D9488",
}

GENERATED_FILES = []


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_csv(path):
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def save_json(data, path):
    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(path)


def save_csv(rows, path):
    require(
        len(rows) > 0,
        f"Empty output table: {path}",
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary_path.replace(path)


def configure_style():

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_figure(fig, filename):

    fig.tight_layout()

    for extension in ["png", "pdf"]:

        path = (
            FIGURES_DIR
            / f"{filename}.{extension}"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15,
        )

        require(
            path.exists()
            and path.stat().st_size > 0,
            f"Figure export failed: {path}",
        )

        GENERATED_FILES.append(
            str(path.relative_to(PROJECT_ROOT))
        )

        print(f"[SAVED] {path.name}")

    plt.close(fig)


def verify_inputs(
    report,
    class_rows,
    matrix_rows,
    aggregate_rows,
):

    require(
        report["status"] == "completed"
        and report["validated_test_runs"] == 36
        and report["prediction_metric_checks"] == 180
        and report["confusion_matrix_checks"] == 36
        and report["per_class_metric_checks"] == 1440
        and report["test_evaluated"] is True,
        "Official test aggregation is incomplete.",
    )

    require(
        sorted(report["seeds"]) == sorted(SEEDS),
        "Unexpected downstream seeds.",
    )

    require(
        len(class_rows) == 120,
        "Expected 120 per-class records.",
    )

    require(
        len(matrix_rows) == 12,
        "Expected 12 confusion matrices.",
    )

    require(
        len(aggregate_rows) == 12,
        "Expected 12 aggregate configurations.",
    )

    expected_classes = set(
        itertools.product(
            METHODS,
            FRACTIONS,
            CLASS_NAMES,
        )
    )

    expected_configurations = set(
        itertools.product(
            METHODS,
            FRACTIONS,
        )
    )

    class_index = {}

    for row in class_rows:

        row["label_fraction"] = int(
            row["label_fraction"]
        )

        row["n_seeds"] = int(row["n_seeds"])

        row["support_per_seed"] = int(
            row["support_per_seed"]
        )

        require(
            row["n_seeds"] == 3
            and row["support_per_seed"] == 800,
            "Unexpected class support or seed count.",
        )

        for metric in [
            "precision",
            "recall",
            "f1_score",
        ]:

            for statistic in ["mean", "std"]:

                key = f"{metric}_{statistic}"

                row[key] = float(row[key])

                require(
                    math.isfinite(row[key])
                    and row[key] >= 0,
                    f"Invalid class metric: {key}",
                )

            require(
                row[f"{metric}_mean"] <= 1,
                f"Invalid class mean: {metric}",
            )

        key = (
            row["method"],
            row["label_fraction"],
            row["class_name"],
        )

        require(
            key not in class_index,
            f"Duplicate class record: {key}",
        )

        class_index[key] = row

    require(
        set(class_index) == expected_classes,
        "Per-class experiment matrix mismatch.",
    )

    aggregate_index = {
        (
            row["method"],
            row["label_fraction"],
        ): row
        for row in aggregate_rows
    }

    require(
        set(aggregate_index)
        == expected_configurations,
        "Aggregate experiment matrix mismatch.",
    )

    matrix_index = {}

    for row in matrix_rows:

        key = (
            row["method"],
            row["label_fraction"],
        )

        require(
            key not in matrix_index,
            f"Duplicate matrix: {key}",
        )

        require(
            row["class_names"] == CLASS_NAMES,
            f"Unexpected class order: {key}",
        )

        require(
            row["n_seeds"] == 3
            and row["unique_test_images"] == 8000
            and row["total_predictions"] == 24000,
            f"Unexpected matrix metadata: {key}",
        )

        matrix = np.asarray(
            row["summed_confusion_matrix"],
            dtype=float,
        )

        normalized = np.asarray(
            row["row_normalized_confusion_matrix"],
            dtype=float,
        )

        mean_matrix = np.asarray(
            row["mean_confusion_matrix"],
            dtype=float,
        )

        require(
            matrix.shape == (10, 10)
            and normalized.shape == (10, 10)
            and mean_matrix.shape == (10, 10),
            f"Invalid matrix dimensions: {key}",
        )

        require(
            np.isfinite(matrix).all()
            and np.isfinite(normalized).all()
            and np.isfinite(mean_matrix).all(),
            f"Non-finite matrix values: {key}",
        )

        require(
            np.all(matrix >= 0)
            and np.all(matrix == np.floor(matrix))
            and np.all(matrix.sum(axis=1) == 2400)
            and matrix.sum() == 24000,
            f"Invalid matrix counts: {key}",
        )

        require(
            np.allclose(
                mean_matrix,
                matrix / 3,
                rtol=0,
                atol=1e-8,
            ),
            f"Mean matrix mismatch: {key}",
        )

        expected_normalized = (
            matrix / matrix.sum(
                axis=1,
                keepdims=True,
            )
        )

        require(
            np.allclose(
                normalized,
                expected_normalized,
                rtol=0,
                atol=1e-8,
            ),
            f"Matrix normalization mismatch: {key}",
        )

        require(
            np.allclose(
                normalized.sum(axis=1),
                1.0,
                rtol=0,
                atol=1e-8,
            ),
            f"Invalid normalized rows: {key}",
        )

        pooled_accuracy = (
            np.trace(matrix) / matrix.sum()
        )

        require(
            math.isclose(
                pooled_accuracy,
                aggregate_index[key]["accuracy_mean"],
                rel_tol=0,
                abs_tol=1e-8,
            ),
            f"Matrix accuracy mismatch: {key}",
        )

        for class_id, class_name in enumerate(
            CLASS_NAMES
        ):

            class_row = class_index[
                (
                    row["method"],
                    row["label_fraction"],
                    class_name,
                )
            ]

            require(
                math.isclose(
                    normalized[class_id, class_id],
                    class_row["recall_mean"],
                    rel_tol=0,
                    abs_tol=1e-8,
                ),
                f"Class recall mismatch: "
                f"{key}/{class_name}",
            )

        for class_metric, aggregate_metric in [
            ("precision", "macro_precision"),
            ("recall", "macro_recall"),
            ("f1_score", "macro_f1"),
        ]:

            class_mean = np.mean([
                class_index[
                    (
                        row["method"],
                        row["label_fraction"],
                        class_name,
                    )
                ][f"{class_metric}_mean"]
                for class_name in CLASS_NAMES
            ])

            require(
                math.isclose(
                    float(class_mean),
                    aggregate_index[key][
                        f"{aggregate_metric}_mean"
                    ],
                    rel_tol=0,
                    abs_tol=1e-8,
                ),
                f"Macro metric mismatch: "
                f"{key}/{aggregate_metric}",
            )

        matrix_index[key] = normalized

    require(
        set(matrix_index)
        == expected_configurations,
        "Confusion matrix configuration mismatch.",
    )

    return class_index, matrix_index


def analyze_class_gains(class_index):

    rows = []

    for method, fraction, class_name in (
        itertools.product(
            ["ImageNet", "SimCLR"],
            FRACTIONS,
            CLASS_NAMES,
        )
    ):

        baseline = class_index[
            ("Scratch", fraction, class_name)
        ]

        candidate = class_index[
            (method, fraction, class_name)
        ]

        row = {
            "method": method,
            "reference": "Scratch",
            "label_fraction": fraction,
            "class_name": class_name,
            "n_seeds": 3,
        }

        for metric in [
            "precision",
            "recall",
            "f1_score",
        ]:

            baseline_mean = baseline[
                f"{metric}_mean"
            ]

            candidate_mean = candidate[
                f"{metric}_mean"
            ]

            row[f"scratch_{metric}_mean"] = (
                baseline_mean
            )

            row[f"candidate_{metric}_mean"] = (
                candidate_mean
            )

            row[f"{metric}_gain_pp"] = (
                candidate_mean - baseline_mean
            ) * 100

        rows.append(row)

    return rows


def analyze_class_rankings(class_index):

    rows = []

    for method, fraction in itertools.product(
        METHODS,
        FRACTIONS,
    ):

        selected = [
            class_index[
                (method, fraction, class_name)
            ]
            for class_name in CLASS_NAMES
        ]

        selected.sort(
            key=lambda row: (
                -row["f1_score_mean"],
                row["class_name"],
            )
        )

        for rank, row in enumerate(
            selected,
            start=1,
        ):

            rows.append({
                "method": method,
                "label_fraction": fraction,
                "rank": rank,
                "class_name": row["class_name"],
                "precision_mean":
                    row["precision_mean"],
                "recall_mean":
                    row["recall_mean"],
                "f1_mean":
                    row["f1_score_mean"],
                "f1_std":
                    row["f1_score_std"],
            })

    return rows


def analyze_top_errors(
    matrix_rows,
    matrix_index,
    top_k=5,
):

    rows = []

    raw_index = {
        (
            row["method"],
            row["label_fraction"],
        ): np.asarray(
            row["summed_confusion_matrix"]
        )
        for row in matrix_rows
    }

    for method, fraction in itertools.product(
        METHODS,
        FRACTIONS,
    ):

        matrix = matrix_index[
            (method, fraction)
        ]

        raw_matrix = raw_index[
            (method, fraction)
        ]

        errors = []

        for true_id, predicted_id in (
            itertools.product(
                range(10),
                range(10),
            )
        ):

            if true_id == predicted_id:
                continue

            errors.append({
                "method": method,
                "label_fraction": fraction,
                "true_class": CLASS_NAMES[true_id],
                "predicted_class":
                    CLASS_NAMES[predicted_id],
                "misclassification_count":
                    int(
                        raw_matrix[
                            true_id,
                            predicted_id,
                        ]
                    ),
                "misclassification_rate":
                    float(
                        matrix[
                            true_id,
                            predicted_id,
                        ]
                    ),
                "true_class_support": 2400,
                "n_seeds": 3,
            })

        errors.sort(
            key=lambda row: (
                -row["misclassification_count"],
                row["true_class"],
                row["predicted_class"],
            )
        )

        for rank, row in enumerate(
            errors[:top_k],
            start=1,
        ):

            rows.append({
                "rank": rank,
                **row,
            })

    return rows


def analyze_class_retention(class_index):

    rows = []

    for method, class_name in itertools.product(
        METHODS,
        CLASS_NAMES,
    ):

        full = class_index[
            (method, 100, class_name)
        ]["f1_score_mean"]

        for fraction in [10, 25, 50]:

            reduced = class_index[
                (method, fraction, class_name)
            ]["f1_score_mean"]

            rows.append({
                "method": method,
                "class_name": class_name,
                "label_fraction": fraction,
                "full_data_f1": full,
                "reduced_data_f1": reduced,
                "f1_loss_pp":
                    (full - reduced) * 100,
                "f1_retention_percent":
                    reduced / full * 100
                    if full > 0
                    else None,
            })

    return rows


def plot_confusion_matrices(
    matrix_index,
    fraction,
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17, 5.5),
        constrained_layout=True,
    )

    for ax, method in zip(axes, METHODS):

        matrix = matrix_index[
            (method, fraction)
        ] * 100

        image = ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=100,
            aspect="equal",
        )

        ax.set_title(method)

        ax.set_xticks(
            range(10),
            CLASS_NAMES,
            rotation=45,
            ha="right",
        )

        ax.set_yticks(
            range(10),
            CLASS_NAMES,
        )

        ax.set_xlabel("Predicted class")
        ax.grid(False)

        for spine in ax.spines.values():
            spine.set_visible(False)

        for i, j in itertools.product(
            range(10),
            range(10),
        ):

            value = matrix[i, j]

            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color=(
                    "white"
                    if value >= 60
                    else "#172554"
                ),
            )

    axes[0].set_ylabel("True class")

    colorbar = fig.colorbar(
        image,
        ax=axes,
        shrink=0.80,
        pad=0.02,
    )

    colorbar.set_label(
        "Percentage of true class (%)"
    )

    fig.suptitle(
        f"Official Test Confusion Matrices "
        f"({fraction}% Labels)"
    )

    filename = (
        f"0{FRACTIONS.index(fraction) + 1}"
        f"_confusion_matrices_f{fraction}"
    )

    # constrained_layout is used for the shared
    # colorbar, so tight_layout is not required.

    for extension in ["png", "pdf"]:

        path = (
            FIGURES_DIR
            / f"{filename}.{extension}"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15,
        )

        require(
            path.exists()
            and path.stat().st_size > 0,
            f"Figure export failed: {path}",
        )

        GENERATED_FILES.append(
            str(path.relative_to(PROJECT_ROOT))
        )

        print(f"[SAVED] {path.name}")

    plt.close(fig)


def plot_per_class_metric(
    class_index,
    metric,
    fraction,
    filename,
):

    fig, ax = plt.subplots(
        figsize=(12, 5.5)
    )

    x = np.arange(len(CLASS_NAMES))

    width = 0.25

    for index, method in enumerate(METHODS):

        means = [
            class_index[
                (
                    method,
                    fraction,
                    class_name,
                )
            ][f"{metric}_mean"] * 100
            for class_name in CLASS_NAMES
        ]

        stds = [
            class_index[
                (
                    method,
                    fraction,
                    class_name,
                )
            ][f"{metric}_std"] * 100
            for class_name in CLASS_NAMES
        ]

        ax.bar(
            x + (index - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=2,
            label=method,
            color=COLORS[method],
        )

    ax.set_xticks(
        x,
        CLASS_NAMES,
        rotation=30,
        ha="right",
    )

    metric_label = {
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-score",
    }[metric]

    ax.set_ylabel(
        f"Per-class {metric_label} (%)"
    )

    ax.set_title(
        f"{metric_label} by Class "
        f"({fraction}% Labels)"
    )

    ax.set_ylim(0, 110)

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    ax.legend(
        loc="upper center",
        ncol=3,
    )

    save_figure(fig, filename)


def plot_class_f1_gain(gain_rows):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5.4),
        sharey=True,
    )

    index = {
        (
            row["method"],
            row["label_fraction"],
            row["class_name"],
        ): row
        for row in gain_rows
    }

    matrices = {}

    for method in ["ImageNet", "SimCLR"]:

        matrices[method] = np.asarray([
            [
                index[
                    (
                        method,
                        fraction,
                        class_name,
                    )
                ]["f1_score_gain_pp"]
                for fraction in FRACTIONS
            ]
            for class_name in CLASS_NAMES
        ])

    limit = max(
        float(np.abs(matrix).max())
        for matrix in matrices.values()
    )

    limit = max(limit, 1.0)

    for ax, method in zip(
        axes,
        ["ImageNet", "SimCLR"],
    ):

        matrix = matrices[method]

        image = ax.imshow(
            matrix,
            cmap="RdBu",
            vmin=-limit,
            vmax=limit,
            aspect="auto",
        )

        ax.set_title(
            f"{method} vs. Scratch"
        )

        ax.set_xticks(
            range(4),
            [f"{f}%" for f in FRACTIONS],
        )

        ax.set_yticks(
            range(10),
            CLASS_NAMES,
        )

        ax.set_xlabel("Labeled data budget")

        ax.grid(False)

        for i, j in itertools.product(
            range(10),
            range(4),
        ):

            value = matrix[i, j]

            ax.text(
                j,
                i,
                f"{value:+.1f}",
                ha="center",
                va="center",
                fontsize=9,
                color=(
                    "white"
                    if abs(value) > 0.65 * limit
                    else "#172554"
                ),
            )

    axes[0].set_ylabel("Class")

    fig.subplots_adjust(
        right=0.88,
        wspace=0.15,
    )

    colorbar_axis = fig.add_axes(
        [0.91, 0.15, 0.018, 0.70]
    )

    colorbar = fig.colorbar(
        image,
        cax=colorbar_axis,
    )

    colorbar.set_label(
        "Mean F1-score gain (pp)"
    )

    filename = "09_class_f1_gain_heatmap"

    for extension in ["png", "pdf"]:

        path = (
            FIGURES_DIR
            / f"{filename}.{extension}"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15,
        )

        require(
            path.exists()
            and path.stat().st_size > 0,
            f"Figure export failed: {path}",
        )

        GENERATED_FILES.append(
            str(path.relative_to(PROJECT_ROOT))
        )

        print(f"[SAVED] {path.name}")

    plt.close(fig)


def plot_class_label_efficiency(class_index):

    fig, axes = plt.subplots(
        2,
        5,
        figsize=(16, 7),
        sharex=True,
        sharey=True,
    )

    for ax, class_name in zip(
        axes.flat,
        CLASS_NAMES,
    ):

        for method in METHODS:

            means = [
                class_index[
                    (
                        method,
                        fraction,
                        class_name,
                    )
                ]["f1_score_mean"] * 100
                for fraction in FRACTIONS
            ]

            stds = [
                class_index[
                    (
                        method,
                        fraction,
                        class_name,
                    )
                ]["f1_score_std"] * 100
                for fraction in FRACTIONS
            ]

            ax.errorbar(
                FRACTIONS,
                means,
                yerr=stds,
                color=COLORS[method],
                label=method,
                marker={
                    "Scratch": "o",
                    "ImageNet": "s",
                    "SimCLR": "^",
                }[method],
                linestyle=(
                    "--"
                    if method == "Scratch"
                    else "-"
                ),
                linewidth=1.7,
                markersize=4,
                capsize=2,
            )

        ax.set_title(class_name.capitalize())

        ax.set_xticks(FRACTIONS)
        ax.set_xlim(5, 105)
        ax.set_ylim(0, 105)

        ax.grid(
            alpha=0.25,
        )

    axes[0, 0].set_ylabel("F1-score (%)")
    axes[1, 0].set_ylabel("F1-score (%)")

    for ax in axes[1]:
        ax.set_xlabel("Labeled data (%)")

    handles, labels = (
        axes[0, 0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.01),
    )

    save_figure(
        fig,
        "10_class_level_label_efficiency",
    )


def print_findings(
    rankings,
    gains,
    errors,
):

    print("\n" + "=" * 95)
    print("CLASS-LEVEL PERFORMANCE SUMMARY")
    print("=" * 95)

    for fraction in [10, 100]:

        print(f"\nLabel budget: {fraction}%")

        for method in METHODS:

            selected = [
                row for row in rankings
                if row["method"] == method
                and row["label_fraction"]
                == fraction
            ]

            best = selected[0]
            worst = selected[-1]

            print(
                f"{method:<10} | "
                f"Highest F1: "
                f"{best['class_name']:<9} "
                f"{best['f1_mean']:.4f} | "
                f"Lowest F1: "
                f"{worst['class_name']:<9} "
                f"{worst['f1_mean']:.4f}"
            )

    print("\n" + "=" * 95)
    print("CLASS-LEVEL F1 GAINS OVER SCRATCH")
    print("=" * 95)

    for method, fraction in itertools.product(
        ["ImageNet", "SimCLR"],
        FRACTIONS,
    ):

        selected = [
            row for row in gains
            if row["method"] == method
            and row["label_fraction"] == fraction
        ]

        selected.sort(
            key=lambda row:
                row["f1_score_gain_pp"],
            reverse=True,
        )

        positive = sum(
            row["f1_score_gain_pp"] > 0
            for row in selected
        )

        best = selected[0]
        worst = selected[-1]

        print(
            f"{method:<10} | "
            f"Labels: {fraction:>3}% | "
            f"Improved classes: {positive}/10 | "
            f"Highest gain: "
            f"{best['class_name']} "
            f"{best['f1_score_gain_pp']:+.2f} pp | "
            f"Lowest gain: "
            f"{worst['class_name']} "
            f"{worst['f1_score_gain_pp']:+.2f} pp"
        )

    print("\n" + "=" * 95)
    print("MOST FREQUENT CLASSIFICATION ERRORS")
    print("=" * 95)

    for fraction in [10, 100]:

        print(f"\nLabel budget: {fraction}%")

        for method in METHODS:

            selected = [
                row for row in errors
                if row["method"] == method
                and row["label_fraction"]
                == fraction
            ][:3]

            print(f"\n{method}")

            for row in selected:

                print(
                    f"  {row['true_class']:<9}"
                    f" -> "
                    f"{row['predicted_class']:<9}"
                    f" | "
                    f"{100 * row['misclassification_rate']:.2f}%"
                    f" | "
                    f"Count: "
                    f"{row['misclassification_count']}"
                )


def main():

    print("=" * 75)
    print("CMP722 - Class-Level Performance Analysis")
    print("=" * 75)

    report = load_json(
        INPUT_DIR
        / "test_aggregation_report.json"
    )

    class_rows = load_csv(
        INPUT_DIR
        / "per_class_results.csv"
    )

    matrix_rows = load_json(
        INPUT_DIR
        / "aggregated_confusion_matrices.json"
    )

    aggregate_rows = load_json(
        INPUT_DIR
        / "aggregated_test_results.json"
    )

    class_index, matrix_index = verify_inputs(
        report,
        class_rows,
        matrix_rows,
        aggregate_rows,
    )

    print("[PASS] Test aggregation verification")
    print("[PASS] Per-class configuration matrix")
    print("[PASS] Confusion matrix configuration")
    print("[PASS] Class support and normalization")
    print("[PASS] Confusion matrix accuracy")
    print("[PASS] Class recall consistency")
    print("[PASS] Macro metric consistency")

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    gains = analyze_class_gains(
        class_index
    )

    rankings = analyze_class_rankings(
        class_index
    )

    errors = analyze_top_errors(
        matrix_rows,
        matrix_index,
    )

    retention = analyze_class_retention(
        class_index
    )

    require(
        len(gains) == 80,
        "Expected 80 class gain records.",
    )

    require(
        len(rankings) == 120,
        "Expected 120 class ranking records.",
    )

    require(
        len(errors) == 60,
        "Expected 60 error records.",
    )

    require(
        len(retention) == 90,
        "Expected 90 retention records.",
    )

    save_csv(
        gains,
        METRICS_DIR / "class_metric_gains.csv",
    )

    save_csv(
        rankings,
        METRICS_DIR / "class_rankings.csv",
    )

    save_csv(
        errors,
        METRICS_DIR / "top_misclassifications.csv",
    )

    save_csv(
        retention,
        METRICS_DIR / "class_f1_retention.csv",
    )

    GENERATED_FILES.clear()

    configure_style()

    print("-" * 75)

    for fraction in FRACTIONS:

        plot_confusion_matrices(
            matrix_index,
            fraction,
        )

    plot_per_class_metric(
        class_index,
        metric="f1_score",
        fraction=10,
        filename="05_per_class_f1_f10",
    )

    plot_per_class_metric(
        class_index,
        metric="f1_score",
        fraction=100,
        filename="06_per_class_f1_f100",
    )

    plot_per_class_metric(
        class_index,
        metric="precision",
        fraction=100,
        filename="07_per_class_precision_f100",
    )

    plot_per_class_metric(
        class_index,
        metric="recall",
        fraction=100,
        filename="08_per_class_recall_f100",
    )

    plot_class_f1_gain(gains)

    plot_class_label_efficiency(
        class_index
    )

    require(
        len(GENERATED_FILES) == 20,
        "Expected 20 figure files.",
    )

    analysis_report = {
        "evaluation_split": "official_test",
        "source_experiments": 36,
        "configurations": 12,
        "seeds": SEEDS,
        "label_fractions": FRACTIONS,
        "classes": CLASS_NAMES,
        "unique_test_images": 8000,
        "predictions_per_configuration": 24000,
        "class_support_per_seed": 800,
        "class_support_across_seeds": 2400,
        "verified_per_class_records": 120,
        "verified_confusion_matrices": 12,
        "matrix_accuracy_checks": 12,
        "class_recall_consistency_checks": 120,
        "macro_metric_consistency_checks": 36,
        "class_gain_records": len(gains),
        "class_ranking_records": len(rankings),
        "misclassification_records": len(errors),
        "class_retention_records": len(retention),
        "top_errors_per_configuration": 5,
        "figures_generated": 10,
        "files_generated": len(GENERATED_FILES),
        "formats": ["png", "pdf"],
        "png_dpi": 300,
        "confusion_matrix_normalization": "row",
        "class_gain_definition":
            "difference_between_seed_mean_metrics",
        "standard_deviation": "sample",
        "ddof": 1,
        "error_bar_definition":
            "mean_plus_minus_one_sd",
        "analysis_type": "descriptive",
        "statistical_significance_claimed": False,
        "model_retraining": False,
        "model_reevaluation": False,
        "manual_visual_inspection": "pending",
        "generated_files": GENERATED_FILES,
        "status": "completed",
    }

    save_json(
        analysis_report,
        METRICS_DIR / "class_analysis_report.json",
    )

    print_findings(
        rankings,
        gains,
        errors,
    )

    print("\n" + "=" * 75)
    print("Class-level performance analysis completed.")
    print("Verified per-class records: 120/120")
    print("Verified confusion matrices: 12/12")
    print("Matrix accuracy checks: 12/12")
    print("Class recall checks: 120/120")
    print("Macro metric checks: 36/36")
    print("Class gain records: 80")
    print("Class ranking records: 120")
    print("Misclassification records: 60")
    print("Class retention records: 90")
    print("Figures generated: 10")
    print("PNG files: 10")
    print("PDF files: 10")
    print("Model retraining: No")
    print("Model reevaluation: No")
    print(f"Metrics directory: {METRICS_DIR}")
    print(f"Figures directory: {FIGURES_DIR}")
    print("=" * 75)


if __name__ == "__main__":
    main()
