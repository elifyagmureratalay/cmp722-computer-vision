
from pathlib import Path
import csv
import json
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_ROOT = PROJECT_ROOT / "results" / "metrics"

TEST_DIR = METRICS_ROOT / "official_test" / "aggregated"

VALIDATION_DIR = METRICS_ROOT / "label_efficiency"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "official_test"
)

METHODS = ["Scratch", "ImageNet", "SimCLR"]

FRACTIONS = [10, 25, 50, 100]

SEEDS = [42, 123, 3407]

STYLES = {
    "Scratch": {
        "color": "#64748B",
        "marker": "o",
        "linestyle": "--",
    },
    "ImageNet": {
        "color": "#2563EB",
        "marker": "s",
        "linestyle": "-",
    },
    "SimCLR": {
        "color": "#0D9488",
        "marker": "^",
        "linestyle": "-",
    },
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


def configure_style():

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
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

        path = OUTPUT_DIR / f"{filename}.{extension}"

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


def get_method_rows(rows, method):

    selected = sorted(
        [
            row for row in rows
            if row["method"] == method
        ],
        key=lambda row: row["label_fraction"],
    )

    require(
        [
            row["label_fraction"]
            for row in selected
        ] == FRACTIONS,
        f"Incomplete label budgets: {method}",
    )

    return selected


def verify_configuration_matrix(rows, source):

    require(
        len(rows) == 12,
        f"Expected 12 configurations: {source}",
    )

    expected = {
        (method, fraction)
        for method in METHODS
        for fraction in FRACTIONS
    }

    actual = {
        (row["method"], row["label_fraction"])
        for row in rows
    }

    require(
        actual == expected,
        f"Configuration matrix mismatch: {source}",
    )

    for row in rows:

        require(
            row["n_seeds"] == 3,
            f"Unexpected seed count: {source}",
        )

        require(
            row["training_samples"]
            == 4000 * row["label_fraction"] // 100,
            f"Unexpected training budget: {source}",
        )

        for key, value in row.items():

            if isinstance(value, float):

                require(
                    math.isfinite(value),
                    f"Non-finite value: {source}/{key}",
                )

        for metric in ["accuracy", "macro_f1"]:

            require(
                0 <= row[f"{metric}_mean"] <= 1,
                f"Invalid metric mean: {source}/{metric}",
            )

            require(
                row[f"{metric}_std"] >= 0,
                f"Invalid metric SD: {source}/{metric}",
            )


def plot_label_efficiency(
    rows,
    metric,
    ylabel,
    filename,
    scale=1,
    ylim=None,
):

    fig, ax = plt.subplots(figsize=(8, 5.2))

    for method in METHODS:

        selected = get_method_rows(rows, method)

        means = [
            row[f"{metric}_mean"] * scale
            for row in selected
        ]

        stds = [
            row[f"{metric}_std"] * scale
            for row in selected
        ]

        ax.errorbar(
            FRACTIONS,
            means,
            yerr=stds,
            label=method,
            linewidth=2,
            markersize=7,
            capsize=4,
            elinewidth=1.3,
            **STYLES[method],
        )

    ax.set_xlabel("Labeled training data (%)")
    ax.set_ylabel(ylabel)

    ax.set_xticks(FRACTIONS)
    ax.set_xlim(5, 105)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.legend(loc="lower right")

    save_figure(fig, filename)


def plot_accuracy_gain(comparisons):

    fig, ax = plt.subplots(figsize=(8, 5.2))

    x = np.arange(len(FRACTIONS))
    width = 0.34

    for index, method in enumerate(
        ["ImageNet", "SimCLR"]
    ):

        selected = get_method_rows(
            comparisons,
            method,
        )

        means = [
            row["accuracy_gain_pp_mean"]
            for row in selected
        ]

        stds = [
            row["accuracy_gain_pp_std"]
            for row in selected
        ]

        bars = ax.bar(
            x + (index - 0.5) * width,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=method,
            color=STYLES[method]["color"],
        )

        for bar, mean, std in zip(
            bars, means, stds
        ):

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                mean + std + 0.6,
                f"{mean:.2f}",
                ha="center",
                fontsize=9,
            )

    ax.axhline(
        0,
        color="#555555",
        linewidth=0.8,
    )

    ax.set_xticks(
        x,
        [f"{fraction}%" for fraction in FRACTIONS],
    )

    ax.set_xlabel("Labeled training data")
    ax.set_ylabel("Test accuracy gain over Scratch (pp)")

    ax.margins(y=0.18)
    ax.legend()

    save_figure(
        fig,
        "03_test_accuracy_gain_over_scratch",
    )


def plot_accuracy_retention(rows):

    fig, ax = plt.subplots(figsize=(8, 5.2))

    for method in METHODS:

        selected = get_method_rows(rows, method)

        full_accuracy = selected[-1]["accuracy_mean"]

        require(
            full_accuracy > 0,
            f"Invalid full-data accuracy: {method}",
        )

        retention = [
            row["accuracy_mean"] / full_accuracy * 100
            for row in selected
        ]

        ax.plot(
            FRACTIONS,
            retention,
            label=method,
            linewidth=2,
            markersize=7,
            **STYLES[method],
        )

    ax.axhline(
        100,
        color="#999999",
        linestyle=":",
        linewidth=1,
    )

    ax.set_xlabel("Labeled training data (%)")

    ax.set_ylabel(
        "Retained full-data test accuracy (%)"
    )

    ax.set_xticks(FRACTIONS)
    ax.set_xlim(5, 105)
    ax.set_ylim(50, 105)

    ax.legend(loc="lower right")

    save_figure(
        fig,
        "04_test_accuracy_retention",
    )


def plot_seed_variability(rows):

    fig, ax = plt.subplots(figsize=(8, 5.2))

    x = np.arange(len(FRACTIONS))
    width = 0.25

    for index, method in enumerate(METHODS):

        selected = get_method_rows(rows, method)

        stds = [
            row["accuracy_std"] * 100
            for row in selected
        ]

        bars = ax.bar(
            x + (index - 1) * width,
            stds,
            width,
            label=method,
            color=STYLES[method]["color"],
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            fontsize=9,
            padding=3,
        )

    ax.set_xticks(
        x,
        [f"{fraction}%" for fraction in FRACTIONS],
    )

    ax.set_xlabel("Labeled training data")
    ax.set_ylabel("Test accuracy sample SD (pp)")

    ax.margins(y=0.18)
    ax.legend()

    save_figure(
        fig,
        "05_test_seed_variability",
    )


def plot_validation_vs_test(
    test_rows,
    validation_rows,
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4.5),
        sharey=True,
    )

    for ax, method in zip(axes, METHODS):

        test_selected = get_method_rows(
            test_rows,
            method,
        )

        val_selected = get_method_rows(
            validation_rows,
            method,
        )

        test_means = [
            row["accuracy_mean"] * 100
            for row in test_selected
        ]

        test_stds = [
            row["accuracy_std"] * 100
            for row in test_selected
        ]

        val_means = [
            row["accuracy_mean"] * 100
            for row in val_selected
        ]

        val_stds = [
            row["accuracy_std"] * 100
            for row in val_selected
        ]

        color = STYLES[method]["color"]

        ax.errorbar(
            FRACTIONS,
            val_means,
            yerr=val_stds,
            label="Validation",
            color=color,
            linestyle="--",
            marker="o",
            markerfacecolor="white",
            linewidth=1.7,
            capsize=3,
        )

        ax.errorbar(
            FRACTIONS,
            test_means,
            yerr=test_stds,
            label="Official test",
            color=color,
            linestyle="-",
            marker="s",
            linewidth=2,
            capsize=3,
        )

        ax.set_title(method)
        ax.set_xlabel("Labeled data (%)")
        ax.set_xticks(FRACTIONS)
        ax.set_xlim(5, 105)
        ax.set_ylim(35, 100)

    axes[0].set_ylabel("Accuracy (%)")
    axes[-1].legend(loc="lower right")

    save_figure(
        fig,
        "06_validation_vs_test_accuracy",
    )


def plot_generalization_gap(rows):

    fig, ax = plt.subplots(figsize=(8.5, 5.4))

    x = np.arange(len(FRACTIONS))
    width = 0.25

    for index, method in enumerate(METHODS):

        selected = get_method_rows(rows, method)

        means = [
            row["test_minus_validation_accuracy_pp_mean"]
            for row in selected
        ]

        stds = [
            row["test_minus_validation_accuracy_pp_std"]
            for row in selected
        ]

        ax.bar(
            x + (index - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=method,
            color=STYLES[method]["color"],
        )

    ax.axhline(
        0,
        color="#555555",
        linewidth=1,
    )

    ax.set_xticks(
        x,
        [f"{fraction}%" for fraction in FRACTIONS],
    )

    ax.set_xlabel("Labeled training data")

    ax.set_ylabel(
        "Test minus validation accuracy (pp)"
    )

    ax.margins(y=0.15)
    ax.legend(loc="lower right")

    save_figure(
        fig,
        "07_validation_test_gap",
    )


def plot_accuracy_heatmap(rows):

    fig, ax = plt.subplots(figsize=(8, 3.8))

    matrix = np.array([
        [
            row["accuracy_mean"] * 100
            for row in get_method_rows(rows, method)
        ]
        for method in METHODS
    ])

    image = ax.imshow(
        matrix,
        cmap="Blues",
        vmin=40,
        vmax=100,
        aspect="auto",
    )

    ax.set_xticks(
        np.arange(len(FRACTIONS)),
        [f"{fraction}%" for fraction in FRACTIONS],
    )

    ax.set_yticks(
        np.arange(len(METHODS)),
        METHODS,
    )

    ax.set_xlabel("Labeled training data")
    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(len(METHODS)):

        for j in range(len(FRACTIONS)):

            value = matrix[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}%",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=(
                    "white"
                    if value > 73
                    else "#172554"
                ),
            )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.045,
        pad=0.04,
    )

    colorbar.set_label("Test accuracy (%)")

    save_figure(
        fig,
        "08_test_accuracy_heatmap",
    )


def plot_reduced_label_comparison(rows):

    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    baseline = get_method_rows(
        rows,
        "Scratch",
    )[-1]

    selected = get_method_rows(
        rows,
        "SimCLR",
    )

    values = [
        row["accuracy_mean"] * 100
        for row in selected
    ]

    stds = [
        row["accuracy_std"] * 100
        for row in selected
    ]

    baseline_mean = baseline["accuracy_mean"] * 100

    baseline_std = baseline["accuracy_std"] * 100

    bars = ax.bar(
        np.arange(len(FRACTIONS)),
        values,
        yerr=stds,
        capsize=4,
        width=0.55,
        color=STYLES["SimCLR"]["color"],
        label="SimCLR",
    )

    ax.axhline(
        baseline_mean,
        color=STYLES["Scratch"]["color"],
        linestyle="--",
        linewidth=2,
        label="Scratch (100% labels)",
    )

    ax.axhspan(
        baseline_mean - baseline_std,
        baseline_mean + baseline_std,
        color=STYLES["Scratch"]["color"],
        alpha=0.15,
        label="Scratch ±1 SD",
    )

    for bar, value, std in zip(
        bars, values, stds
    ):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + std + 0.7,
            f"{value:.2f}%",
            ha="center",
            fontsize=10,
        )

    ax.set_xticks(
        np.arange(len(FRACTIONS)),
        [
            "400\n(10%)",
            "1,000\n(25%)",
            "2,000\n(50%)",
            "4,000\n(100%)",
        ],
    )

    ax.set_xlabel("Number of labeled training images")
    ax.set_ylabel("Official test accuracy (%)")
    ax.set_ylim(0, 95)

    ax.legend(loc="lower right")

    save_figure(
        fig,
        "09_test_reduced_label_vs_full_baseline",
    )


def plot_accuracy_vs_cost(
    test_rows,
    validation_rows,
):

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    for method in METHODS:

        selected = get_method_rows(
            test_rows,
            method,
        )

        training = get_method_rows(
            validation_rows,
            method,
        )

        times = [
            row["training_seconds_mean"]
            for row in training
        ]

        time_stds = [
            row["training_seconds_std"]
            for row in training
        ]

        accuracies = [
            row["accuracy_mean"] * 100
            for row in selected
        ]

        accuracy_stds = [
            row["accuracy_std"] * 100
            for row in selected
        ]

        ax.errorbar(
            times,
            accuracies,
            xerr=time_stds,
            yerr=accuracy_stds,
            fmt=STYLES[method]["marker"],
            color=STYLES[method]["color"],
            markersize=7,
            capsize=3,
            linestyle="none",
            label=method,
        )

        for row, x, y in zip(
            selected, times, accuracies
        ):

            ax.annotate(
                f"{row['label_fraction']}%",
                (x, y),
                xytext=(7, 6),
                textcoords="offset points",
                fontsize=9,
            )

    ax.set_xlabel(
        "Mean downstream training time (s)"
    )

    ax.set_ylabel(
        "Mean official test accuracy (%)"
    )

    ax.set_ylim(35, 98)
    ax.set_xlim(left=0)

    ax.legend(loc="lower right")

    save_figure(
        fig,
        "10_test_accuracy_vs_downstream_cost",
    )


def main():

    print("=" * 75)
    print("CMP722 - Official Test Visualization")
    print("=" * 75)

    report = load_json(
        TEST_DIR / "test_aggregation_report.json"
    )

    require(
        report["status"] == "completed"
        and report["validated_test_runs"] == 36
        and report["aggregated_configurations"] == 12
        and report["prediction_metric_checks"] == 180
        and report["confusion_matrix_checks"] == 36
        and report["per_class_metric_checks"] == 1440
        and report["test_evaluated"] is True,
        "Official test aggregation is incomplete.",
    )

    require(
        sorted(report["seeds"]) == sorted(SEEDS),
        "Unexpected training seeds.",
    )

    validation_report = load_json(
        VALIDATION_DIR / "aggregation_report.json"
    )

    require(
        validation_report["status"] == "completed"
        and validation_report["validated_runs"] == 36,
        "Validation aggregation is incomplete.",
    )

    test_rows = load_json(
        TEST_DIR / "aggregated_test_results.json"
    )

    validation_rows = load_json(
        VALIDATION_DIR / "aggregated_results.json"
    )

    verify_configuration_matrix(
        test_rows,
        "official_test",
    )

    verify_configuration_matrix(
        validation_rows,
        "validation",
    )

    comparisons = load_csv(
        TEST_DIR / "test_method_comparison.csv"
    )

    require(
        len(comparisons) == 8,
        "Expected eight paired comparisons.",
    )

    for row in comparisons:

        row["label_fraction"] = int(
            row["label_fraction"]
        )

        row["accuracy_gain_pp_mean"] = float(
            row["accuracy_gain_pp_mean"]
        )

        row["accuracy_gain_pp_std"] = float(
            row["accuracy_gain_pp_std"]
        )

        require(
            row["reference"] == "Scratch",
            "Unexpected comparison reference.",
        )

        require(
            math.isfinite(row["accuracy_gain_pp_mean"])
            and math.isfinite(row["accuracy_gain_pp_std"])
            and row["accuracy_gain_pp_std"] >= 0,
            "Invalid paired comparison metric.",
        )

    for method in ["ImageNet", "SimCLR"]:
        get_method_rows(comparisons, method)

    # Check consistency between validation and test
    # aggregation records.

    for method in METHODS:

        test_selected = get_method_rows(
            test_rows,
            method,
        )

        val_selected = get_method_rows(
            validation_rows,
            method,
        )

        for test_row, val_row in zip(
            test_selected,
            val_selected,
        ):

            require(
                math.isclose(
                    test_row["validation_accuracy_mean"],
                    val_row["accuracy_mean"],
                    rel_tol=0,
                    abs_tol=1e-8,
                ),
                "Validation accuracy mismatch.",
            )

            expected_gap = (
                test_row["accuracy_mean"]
                - val_row["accuracy_mean"]
            ) * 100

            require(
                math.isclose(
                    expected_gap,
                    test_row[
                        "test_minus_validation_accuracy_pp_mean"
                    ],
                    rel_tol=0,
                    abs_tol=1e-8,
                ),
                "Validation-test gap mismatch.",
            )

            require(
                math.isfinite(
                    val_row["training_seconds_mean"]
                )
                and val_row["training_seconds_mean"] > 0
                and val_row["training_seconds_std"] >= 0,
                "Invalid downstream training cost.",
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    GENERATED_FILES.clear()

    configure_style()

    print("[PASS] Test aggregation verification")
    print("[PASS] Validation aggregation verification")
    print("[PASS] Experimental configuration matrix")
    print("[PASS] Paired comparison records")
    print("[PASS] Validation-test consistency")
    print("-" * 75)

    plot_label_efficiency(
        rows=test_rows,
        metric="accuracy",
        ylabel="Official test accuracy (%)",
        filename="01_test_label_efficiency_accuracy",
        scale=100,
        ylim=(35, 100),
    )

    plot_label_efficiency(
        rows=test_rows,
        metric="macro_f1",
        ylabel="Official test Macro F1",
        filename="02_test_label_efficiency_macro_f1",
        ylim=(0.35, 1.0),
    )

    plot_accuracy_gain(comparisons)

    plot_accuracy_retention(test_rows)

    plot_seed_variability(test_rows)

    plot_validation_vs_test(
        test_rows,
        validation_rows,
    )

    plot_generalization_gap(test_rows)

    plot_accuracy_heatmap(test_rows)

    plot_reduced_label_comparison(test_rows)

    plot_accuracy_vs_cost(
        test_rows,
        validation_rows,
    )

    require(
        len(GENERATED_FILES) == 20,
        "Unexpected number of figure files.",
    )

    visualization_report = {
        "evaluation_split": "official_test",
        "source_experiments": 36,
        "configurations": 12,
        "seeds": SEEDS,
        "label_fractions": FRACTIONS,
        "standard_deviation": "sample",
        "ddof": 1,
        "error_bar_definition": "mean_plus_minus_one_sd",
        "test_prediction_metric_checks": 180,
        "figures_generated": 10,
        "files_generated": len(GENERATED_FILES),
        "formats": ["png", "pdf"],
        "png_dpi": 300,
        "training_cost_definition": "downstream_only",
        "model_retraining": False,
        "model_reevaluation": False,
        "manual_visual_inspection": "pending",
        "test_evaluated": True,
        "generated_files": GENERATED_FILES,
        "status": "completed",
    }

    report_path = (
        OUTPUT_DIR
        / "test_visualization_report.json"
    )

    temporary_path = report_path.with_suffix(
        ".json.tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            visualization_report,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(report_path)

    print("\n" + "=" * 75)
    print("Official test visualization completed.")
    print("Source experiments: 36")
    print("Configurations: 12")
    print("Figures generated: 10")
    print("PNG files: 10")
    print("PDF files: 10")
    print("Model retraining: No")
    print("Model reevaluation: No")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Report: {report_path}")
    print("=" * 75)


if __name__ == "__main__":
    main()
