
from pathlib import Path

import json
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "label_efficiency"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "label_efficiency"
)

FRACTIONS = [10, 25, 50, 100]

METHODS = ["Scratch", "ImageNet", "SimCLR"]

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


def load_json(path):

    with path.open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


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


def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "pdf"]:

        path = (
            FIGURES_DIR
            / f"{name}.{extension}"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.15,
        )

        GENERATED_FILES.append(
            str(path.relative_to(PROJECT_ROOT))
        )

        print(f"[SAVED] {path.name}")

    plt.close(fig)


def get_method_rows(rows, method):

    selected = [
        row for row in rows
        if row["method"] == method
    ]

    selected.sort(
        key=lambda row: row["label_fraction"]
    )

    if [
        row["label_fraction"]
        for row in selected
    ] != FRACTIONS:

        raise ValueError(
            f"Incomplete configuration: {method}"
        )

    return selected


def plot_label_efficiency(
    rows,
    metric,
    ylabel,
    filename,
    scale=1.0,
    ylim=None,
):

    fig, ax = plt.subplots(
        figsize=(8, 5.2)
    )

    for method in METHODS:

        selected = get_method_rows(
            rows, method
        )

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

    ax.set_xlabel(
        "Labeled training data (%)"
    )

    ax.set_ylabel(ylabel)

    ax.set_xticks(FRACTIONS)

    ax.set_xlim(5, 105)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.legend(loc="lower right")

    save_figure(fig, filename)


def plot_accuracy_gain(comparisons):

    fig, ax = plt.subplots(
        figsize=(8, 5.2)
    )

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

        offset = (
            index - 0.5
        ) * width

        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=method,
            color=STYLES[method]["color"],
            alpha=0.9,
        )

        for bar, mean, std in zip(
            bars, means, stds
        ):

            ax.text(
                bar.get_x()
                + bar.get_width() / 2,
                mean + std + 0.6,
                f"{mean:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(
        x,
        [f"{f}%" for f in FRACTIONS],
    )

    ax.set_xlabel("Labeled training data")

    ax.set_ylabel(
        "Accuracy gain over Scratch (pp)"
    )

    ax.set_ylim(0, 42)

    ax.legend()

    save_figure(
        fig,
        "03_accuracy_gain_over_scratch",
    )


def plot_accuracy_retention(rows):

    fig, ax = plt.subplots(
        figsize=(8, 5.2)
    )

    for method in METHODS:

        selected = get_method_rows(
            rows, method
        )

        full_accuracy = next(
            row["accuracy_mean"]
            for row in selected
            if row["label_fraction"] == 100
        )

        retained = [
            row["accuracy_mean"]
            / full_accuracy * 100
            for row in selected
        ]

        ax.plot(
            FRACTIONS,
            retained,
            linewidth=2,
            markersize=7,
            label=method,
            **STYLES[method],
        )

    ax.axhline(
        100,
        color="#999999",
        linestyle=":",
        linewidth=1,
    )

    ax.set_xlabel(
        "Labeled training data (%)"
    )

    ax.set_ylabel(
        "Retained full-data accuracy (%)"
    )

    ax.set_xticks(FRACTIONS)
    ax.set_ylim(50, 105)

    ax.legend(loc="lower right")

    save_figure(
        fig,
        "04_accuracy_retention",
    )


def plot_seed_variability(rows):

    fig, ax = plt.subplots(
        figsize=(8, 5.2)
    )

    x = np.arange(len(FRACTIONS))
    width = 0.25

    for index, method in enumerate(
        METHODS
    ):

        selected = get_method_rows(
            rows, method
        )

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
            fontsize=8,
            padding=3,
        )

    ax.set_xticks(
        x,
        [f"{f}%" for f in FRACTIONS],
    )

    ax.set_xlabel("Labeled training data")

    ax.set_ylabel(
        "Accuracy sample SD (pp)"
    )

    ax.set_ylim(0, 3.1)

    ax.legend()

    save_figure(
        fig,
        "05_seed_variability",
    )


def plot_training_time(rows):

    fig, ax = plt.subplots(
        figsize=(8, 5.2)
    )

    x = np.arange(len(FRACTIONS))
    width = 0.25

    for index, method in enumerate(
        METHODS
    ):

        selected = get_method_rows(
            rows, method
        )

        means = [
            row["training_seconds_mean"]
            for row in selected
        ]

        stds = [
            row["training_seconds_std"]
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

    ax.set_xticks(
        x,
        [f"{f}%" for f in FRACTIONS],
    )

    ax.set_xlabel("Labeled training data")

    ax.set_ylabel(
        "Downstream training time (s)"
    )

    ax.legend()

    save_figure(
        fig,
        "06_downstream_training_time",
    )


def plot_convergence(rows):

    fig, ax = plt.subplots(
        figsize=(8, 5.2)
    )

    for method in METHODS:

        selected = get_method_rows(
            rows, method
        )

        means = [
            row["best_epoch_mean"]
            for row in selected
        ]

        stds = [
            row["best_epoch_std"]
            for row in selected
        ]

        ax.errorbar(
            FRACTIONS,
            means,
            yerr=stds,
            linewidth=2,
            markersize=7,
            capsize=4,
            label=method,
            **STYLES[method],
        )

    ax.set_xlabel(
        "Labeled training data (%)"
    )

    ax.set_ylabel(
        "Selected checkpoint epoch"
    )

    ax.set_xticks(FRACTIONS)

    ax.set_ylim(0, 55)

    ax.legend()

    save_figure(
        fig,
        "07_convergence_analysis",
    )


def plot_accuracy_heatmap(rows):

    fig, ax = plt.subplots(
        figsize=(8, 3.8)
    )

    matrix = np.array([
        [
            row["accuracy_mean"] * 100
            for row in get_method_rows(
                rows, method
            )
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
        [f"{f}%" for f in FRACTIONS],
    )

    ax.set_yticks(
        np.arange(len(METHODS)),
        METHODS,
    )

    ax.set_xlabel(
        "Labeled training data"
    )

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

    colorbar.set_label("Accuracy (%)")

    save_figure(
        fig,
        "08_accuracy_heatmap",
    )


def plot_reduced_label_comparison(rows):

    fig, ax = plt.subplots(
        figsize=(8.5, 5.2)
    )

    baseline = next(
        row for row in rows
        if row["method"] == "Scratch"
        and row["label_fraction"] == 100
    )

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

    baseline_mean = (
        baseline["accuracy_mean"] * 100
    )

    baseline_std = (
        baseline["accuracy_std"] * 100
    )

    bars = ax.bar(
        np.arange(len(FRACTIONS)),
        values,
        yerr=stds,
        capsize=4,
        color=STYLES["SimCLR"]["color"],
        width=0.55,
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
    )

    for bar, value, std in zip(
        bars, values, stds
    ):

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            value + std + 0.6,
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

    ax.set_xlabel(
        "Number of labeled training images"
    )

    ax.set_ylabel(
        "Validation accuracy (%)"
    )

    ax.set_ylim(0, 95)

    ax.legend(loc="lower right")

    save_figure(
        fig,
        "09_reduced_label_vs_full_baseline",
    )


def plot_accuracy_vs_cost(rows):

    fig, ax = plt.subplots(
        figsize=(8.5, 5.5)
    )

    for method in METHODS:

        selected = get_method_rows(
            rows, method
        )

        times = [
            row["training_seconds_mean"]
            for row in selected
        ]

        accuracies = [
            row["accuracy_mean"] * 100
            for row in selected
        ]

        ax.scatter(
            times,
            accuracies,
            label=method,
            color=STYLES[method]["color"],
            marker=STYLES[method]["marker"],
            s=75,
        )

        for row, x, y in zip(
            selected,
            times,
            accuracies,
        ):

            ax.annotate(
                f"{row['label_fraction']}%",
                (x, y),
                xytext=(6, 5),
                textcoords="offset points",
                fontsize=8,
            )

    ax.set_xlabel(
        "Mean downstream training time (s)"
    )

    ax.set_ylabel(
        "Mean validation accuracy (%)"
    )

    ax.set_ylim(40, 98)

    ax.legend(loc="lower right")

    save_figure(
        fig,
        "10_accuracy_vs_downstream_cost",
    )


def main():

    print("=" * 75)
    print("CMP722 - Label Efficiency Visualization")
    print("=" * 75)

    aggregation_report = load_json(
        METRICS_DIR
        / "aggregation_report.json"
    )

    verification_report = load_json(
        METRICS_DIR
        / "checkpoint_verification_report.json"
    )

    if (
        aggregation_report["status"]
        != "completed"
        or aggregation_report["validated_runs"]
        != 36
    ):

        raise ValueError(
            "Incomplete result aggregation."
        )

    if (
        verification_report["status"]
        != "passed"
        or verification_report["passed_checkpoints"]
        != 36
        or verification_report["failed_checkpoints"]
        != 0
    ):

        raise ValueError(
            "Checkpoint verification is incomplete."
        )

    rows = load_json(
        METRICS_DIR
        / "aggregated_results.json"
    )

    all_runs = load_json(
        METRICS_DIR
        / "all_runs.json"
    )

    if len(rows) != 12:
        raise ValueError(
            "Expected 12 configurations."
        )

    if len(all_runs) != 36:
        raise ValueError(
            "Expected 36 runs."
        )

    expected_groups = {
        (method, fraction)
        for method in METHODS
        for fraction in FRACTIONS
    }

    actual_groups = {
        (row["method"], row["label_fraction"])
        for row in rows
    }

    if actual_groups != expected_groups:
        raise ValueError(
            "Configuration matrix mismatch."
        )

    for row in rows:

        if row["n_seeds"] != 3:

            raise ValueError(
                "Expected three seeds."
            )

        for key, value in row.items():

            if isinstance(value, float):

                if not math.isfinite(value):

                    raise ValueError(
                        f"Invalid value: {key}"
                    )

    # Read paired comparisons from the generated CSV.

    import csv

    with (
        METRICS_DIR / "method_comparison.csv"
    ).open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        comparisons = list(
            csv.DictReader(file)
        )

    if len(comparisons) != 8:

        raise ValueError(
            "Expected eight paired comparisons."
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

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    GENERATED_FILES.clear()

    configure_style()

    plot_label_efficiency(
        rows=rows,
        metric="accuracy",
        ylabel="Validation accuracy (%)",
        filename="01_label_efficiency_accuracy",
        scale=100,
        ylim=(40, 100),
    )

    plot_label_efficiency(
        rows=rows,
        metric="macro_f1",
        ylabel="Validation Macro F1",
        filename="02_label_efficiency_macro_f1",
        ylim=(0.4, 1.0),
    )

    plot_accuracy_gain(comparisons)

    plot_accuracy_retention(rows)

    plot_seed_variability(rows)

    plot_training_time(rows)

    plot_convergence(rows)

    plot_accuracy_heatmap(rows)

    plot_reduced_label_comparison(rows)

    plot_accuracy_vs_cost(rows)

    report = {
        "evaluation_split": "validation",
        "source_experiments": 36,
        "configurations": 12,
        "seeds": [42, 123, 3407],
        "standard_deviation": "sample",
        "checkpoint_verification": "36/36 passed",
        "figures_generated": 10,
        "files_generated": len(GENERATED_FILES),
        "formats": ["png", "pdf"],
        "png_dpi": 300,
        "test_evaluated": False,
        "generated_files": GENERATED_FILES,
        "status": "completed",
    }

    if len(GENERATED_FILES) != 20:

        raise RuntimeError(
            "Unexpected figure count."
        )

    report_path = (
        FIGURES_DIR
        / "visualization_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n" + "=" * 75)
    print("Visualization completed successfully.")
    print("Source experiments: 36")
    print("Configurations: 12")
    print("Figures generated: 10")
    print("PNG files: 10")
    print("PDF files: 10")
    print(f"Output directory: {FIGURES_DIR}")
    print(f"Report: {report_path}")
    print("Official test evaluated: No")
    print("=" * 75)


if __name__ == "__main__":
    main()
