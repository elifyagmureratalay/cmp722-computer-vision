
from pathlib import Path

import csv
import itertools
import json
import math
import statistics
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "linear_probe"
    / "aggregated"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "linear_probe"
    / "aggregated"
)

INITIALIZATIONS = [
    "random",
    "imagenet",
    "simclr",
]

DISPLAY_NAMES = {
    "random": "Random",
    "imagenet": "ImageNet",
    "simclr": "SimCLR",
}

LABEL_FRACTIONS = [10, 25, 50, 100]

TRAINING_SAMPLES = {
    10: 400,
    25: 1000,
    50: 2000,
    100: 4000,
}

SEEDS = [42, 123, 3407]

COLORS = {
    "random": "#64748B",
    "imagenet": "#2563EB",
    "simclr": "#0D9488",
}

MARKERS = {
    "random": "o",
    "imagenet": "s",
    "simclr": "^",
}

PROBE_COLOR = "#0D9488"
FULL_COLOR = "#475569"

DPI = 300

EXPECTED_FIGURES = 10

FIGURE_NAMES = [
    "01_linear_probe_accuracy",
    "02_linear_probe_macro_f1",
    "03_accuracy_gain_over_random",
    "04_accuracy_retention",
    "05_seed_variability",
    "06_linear_probe_vs_full_training",
    "07_full_training_performance_gain",
    "08_downstream_training_time",
    "09_accuracy_heatmap",
    "10_accuracy_vs_training_cost",
]


# =========================================================
# Plot configuration
# =========================================================


def configure_plot_style():

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.titleweight": "semibold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.23,
        "grid.linestyle": "--",
        "legend.fontsize": 10,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": DPI,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# =========================================================
# General utilities
# =========================================================


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def load_json(path):

    path = Path(path)

    require(
        path.is_file()
        and path.stat().st_size > 0,
        f"Missing or empty file: {path}",
    )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def load_csv(path):

    path = Path(path)

    require(
        path.is_file()
        and path.stat().st_size > 0,
        f"Missing or empty file: {path}",
    )

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    require(
        len(rows) > 0,
        f"Empty CSV file: {path}",
    )

    return rows


def save_json(data, path):

    path = Path(path)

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


def as_float(value):

    result = float(value)

    require(
        math.isfinite(result),
        f"Non-finite value: {value}",
    )

    return result


def assert_close(
    actual,
    expected,
    context,
    tolerance=1e-8,
):

    require(
        math.isclose(
            as_float(actual),
            as_float(expected),
            rel_tol=0,
            abs_tol=tolerance,
        ),
        f"Value mismatch: {context}. "
        f"Actual={actual}, Expected={expected}",
    )


def configure_label_axis(ax):

    ax.set_xticks(LABEL_FRACTIONS)

    ax.set_xticklabels([
        "10%\n(400)",
        "25%\n(1,000)",
        "50%\n(2,000)",
        "100%\n(4,000)",
    ])

    ax.set_xlabel(
        "Labeled training data"
    )

    ax.set_xlim(5, 105)


def add_footer(
    fig,
    text=(
        "STL-10 validation set | "
        "Mean across 3 downstream seeds | "
        "Frozen ResNet-18 encoders"
    ),
):

    fig.text(
        0.5,
        0.015,
        text,
        ha="center",
        va="bottom",
        fontsize=8,
        color="#64748B",
    )


def save_figure(
    fig,
    name,
    registry,
):

    png_path = (
        OUTPUT_DIR / f"{name}.png"
    )

    pdf_path = (
        OUTPUT_DIR / f"{name}.pdf"
    )

    fig.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.18,
    )

    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.18,
    )

    plt.close(fig)

    require(
        png_path.is_file()
        and png_path.stat().st_size > 0,
        f"PNG generation failed: {name}",
    )

    require(
        pdf_path.is_file()
        and pdf_path.stat().st_size > 0,
        f"PDF generation failed: {name}",
    )

    registry.append({
        "figure": name,
        "png": str(
            png_path.relative_to(
                PROJECT_ROOT
            )
        ),
        "pdf": str(
            pdf_path.relative_to(
                PROJECT_ROOT
            )
        ),
        "png_bytes":
            png_path.stat().st_size,
        "pdf_bytes":
            pdf_path.stat().st_size,
        "png_dpi": DPI,
        "status": "completed",
    })

    print(f"[PASS] {name}")


# =========================================================
# Load source data
# =========================================================


def load_source_data():

    data = {
        "report": load_json(
            METRICS_DIR
            / "aggregation_report.json"
        ),

        "all_runs": load_json(
            METRICS_DIR
            / "all_linear_probe_runs.json"
        ),

        "aggregated": load_json(
            METRICS_DIR
            / "aggregated_linear_probe_results.json"
        ),

        "encoder_comparison": load_csv(
            METRICS_DIR
            / "encoder_comparison.csv"
        ),

        "full_training_comparison": load_csv(
            METRICS_DIR
            / "linear_probe_vs_finetuning.csv"
        ),

        "label_efficiency": load_csv(
            METRICS_DIR
            / "label_efficiency_comparison.csv"
        ),
    }

    return data


# =========================================================
# Source data validation
# =========================================================


def validate_source_data(data):

    report = data["report"]

    require(
        report["status"] == "completed"
        and report["evaluation_split"]
        == "validation"
        and report["test_evaluated"] is False
        and report["model_retraining"] is False
        and report["model_reevaluation"] is False,
        "Invalid aggregation report.",
    )

    require(
        report["validated_linear_probe_runs"]
        == 36
        and report["validated_full_training_runs"]
        == 36
        and report["aggregated_configurations"]
        == 12
        and report["recorded_checkpoint_metric_checks"]
        == 216
        and report["standard_deviation"]
        == "sample_ddof_1"
        and sorted(report["seeds"])
        == sorted(SEEDS),
        "Unexpected aggregation metadata.",
    )

    require(
        len(data["all_runs"]) == 36
        and len(data["aggregated"]) == 12
        and len(data["encoder_comparison"]) == 12
        and len(data["full_training_comparison"]) == 12
        and len(data["label_efficiency"]) == 9,
        "Unexpected input row counts.",
    )

    print(
        "[PASS] Aggregation metadata "
        "and input row counts"
    )

    run_index = {}

    for row in data["all_runs"]:

        key = (
            row["initialization"],
            int(row["label_fraction"]),
            int(row["seed"]),
        )

        require(
            key not in run_index,
            f"Duplicate run: {key}",
        )

        require(
            row["evaluation_split"]
            == "validation"
            and row["test_evaluated"] is False
            and row["status"] == "completed"
            and row["supplementary"] is True,
            f"Invalid run metadata: {key}",
        )

        require(
            row["training_samples"]
            == TRAINING_SAMPLES[key[1]]
            and row["validation_samples"] == 1000
            and row["trainable_parameters"] == 5130
            and row["encoder_frozen"] is True,
            f"Invalid run configuration: {key}",
        )

        for metric in [
            "accuracy",
            "macro_f1",
        ]:

            require(
                0 <= as_float(row[metric]) <= 1,
                f"Invalid metric: {key}/{metric}",
            )

        require(
            as_float(row["training_seconds"]) > 0,
            f"Invalid training time: {key}",
        )

        run_index[key] = row

    expected_run_keys = set(
        itertools.product(
            INITIALIZATIONS,
            LABEL_FRACTIONS,
            SEEDS,
        )
    )

    require(
        set(run_index) == expected_run_keys,
        "Incomplete run matrix.",
    )

    print(
        "[PASS] Complete 36-run matrix "
        "and metric ranges"
    )

    aggregate_index = {}

    for row in data["aggregated"]:

        key = (
            row["initialization"],
            int(row["label_fraction"]),
        )

        require(
            key not in aggregate_index,
            f"Duplicate aggregate: {key}",
        )

        require(
            row["n_seeds"] == 3
            and row["evaluation_split"]
            == "validation"
            and row["test_evaluated"] is False,
            f"Invalid aggregate metadata: {key}",
        )

        for metric in [
            "accuracy",
            "macro_f1",
            "training_seconds",
        ]:

            values = [
                as_float(
                    run_index[
                        (key[0], key[1], seed)
                    ][metric]
                )
                for seed in SEEDS
            ]

            assert_close(
                row[f"{metric}_mean"],
                statistics.mean(values),
                f"{key}/{metric}/mean",
            )

            assert_close(
                row[f"{metric}_std"],
                statistics.stdev(values),
                f"{key}/{metric}/std",
            )

        aggregate_index[key] = row

    expected_aggregate_keys = set(
        itertools.product(
            INITIALIZATIONS,
            LABEL_FRACTIONS,
        )
    )

    require(
        set(aggregate_index)
        == expected_aggregate_keys,
        "Incomplete aggregate matrix.",
    )

    print(
        "[PASS] Aggregate means and sample "
        "standard deviations reproduced"
    )

    encoder_index = {}

    for row in data["encoder_comparison"]:

        key = (
            row["initialization"],
            row["reference_initialization"],
            int(row["label_fraction"]),
        )

        require(
            key not in encoder_index,
            f"Duplicate encoder comparison: {key}",
        )

        require(
            int(row["n_seeds"]) == 3,
            f"Invalid seed count: {key}",
        )

        gains = [
            100 * (
                run_index[
                    (key[0], key[2], seed)
                ]["accuracy"]
                - run_index[
                    (key[1], key[2], seed)
                ]["accuracy"]
            )
            for seed in SEEDS
        ]

        assert_close(
            row["accuracy_gain_pp_mean"],
            statistics.mean(gains),
            f"Encoder gain mean: {key}",
        )

        assert_close(
            row["accuracy_gain_pp_std"],
            statistics.stdev(gains),
            f"Encoder gain SD: {key}",
        )

        encoder_index[key] = row

    expected_encoder_keys = {
        (method, reference, fraction)
        for method, reference in [
            ("imagenet", "random"),
            ("simclr", "random"),
            ("imagenet", "simclr"),
        ]
        for fraction in LABEL_FRACTIONS
    }

    require(
        set(encoder_index)
        == expected_encoder_keys,
        "Incomplete encoder comparisons.",
    )

    print(
        "[PASS] Paired encoder accuracy "
        "differences reproduced"
    )

    full_index = {}

    for row in data[
        "full_training_comparison"
    ]:

        key = (
            row["initialization"],
            int(row["label_fraction"]),
        )

        require(
            key not in full_index,
            f"Duplicate full comparison: {key}",
        )

        require(
            row["evaluation_split"]
            == "validation"
            and int(row["n_seeds"]) == 3,
            f"Invalid full comparison: {key}",
        )

        aggregate = aggregate_index[key]

        assert_close(
            row["linear_probe_accuracy_mean"],
            aggregate["accuracy_mean"],
            f"Probe accuracy: {key}",
        )

        assert_close(
            row["linear_probe_accuracy_std"],
            aggregate["accuracy_std"],
            f"Probe accuracy SD: {key}",
        )

        assert_close(
            row["linear_probe_training_seconds_mean"],
            aggregate["training_seconds_mean"],
            f"Probe training time: {key}",
        )

        assert_close(
            row["linear_probe_training_seconds_std"],
            aggregate["training_seconds_std"],
            f"Probe training time SD: {key}",
        )

        gap = 100 * (
            as_float(
                row["full_training_accuracy_mean"]
            )
            - as_float(
                row["linear_probe_accuracy_mean"]
            )
        )

        assert_close(
            row["full_minus_probe_accuracy_pp_mean"],
            gap,
            f"Full-minus-probe accuracy: {key}",
        )

        require(
            0 <= as_float(
                row["full_training_accuracy_mean"]
            ) <= 1
            and as_float(
                row["full_training_accuracy_std"]
            ) >= 0
            and as_float(
                row["full_training_training_seconds_mean"]
            ) > 0
            and as_float(
                row["full_training_seconds_std"]
            ) >= 0
            if "full_training_training_seconds_mean"
            in row
            else (
                0 <= as_float(
                    row["full_training_accuracy_mean"]
                ) <= 1
                and as_float(
                    row["full_training_accuracy_std"]
                ) >= 0
                and as_float(
                    row["full_training_seconds_mean"]
                ) > 0
                and as_float(
                    row["full_training_seconds_std"]
                ) >= 0
            ),
            f"Invalid full training metrics: {key}",
        )

        require(
            as_float(
                row[
                    "full_minus_probe_accuracy_pp_std"
                ]
            ) >= 0,
            f"Invalid paired gap SD: {key}",
        )

        full_index[key] = row

    require(
        set(full_index)
        == expected_aggregate_keys,
        "Incomplete full training comparisons.",
    )

    print(
        "[PASS] Linear probing versus full "
        "training consistency"
    )

    retention_index = {}

    for row in data["label_efficiency"]:

        key = (
            row["initialization"],
            int(row["label_fraction"]),
        )

        require(
            key not in retention_index,
            f"Duplicate retention record: {key}",
        )

        require(
            int(row["reference_label_fraction"])
            == 100
            and int(row["n_seeds"]) == 3,
            f"Invalid retention metadata: {key}",
        )

        retentions = [
            100
            * run_index[
                (key[0], key[1], seed)
            ]["accuracy"]
            / run_index[
                (key[0], 100, seed)
            ]["accuracy"]
            for seed in SEEDS
        ]

        assert_close(
            row["accuracy_retention_percent_mean"],
            statistics.mean(retentions),
            f"Retention mean: {key}",
        )

        assert_close(
            row["accuracy_retention_percent_std"],
            statistics.stdev(retentions),
            f"Retention SD: {key}",
        )

        retention_index[key] = row

    expected_retention_keys = set(
        itertools.product(
            INITIALIZATIONS,
            [10, 25, 50],
        )
    )

    require(
        set(retention_index)
        == expected_retention_keys,
        "Incomplete retention comparisons.",
    )

    print(
        "[PASS] Paired accuracy retention "
        "statistics reproduced"
    )

    return {
        "runs": run_index,
        "aggregated": aggregate_index,
        "encoders": encoder_index,
        "full_training": full_index,
        "retention": retention_index,
    }


# =========================================================
# Figure 01 and 02:
# Linear probing accuracy and Macro F1
# =========================================================


def plot_metric_curve(
    index,
    metric,
    ylabel,
    title,
    name,
    registry,
):

    fig, ax = plt.subplots(
        figsize=(8.6, 5.8)
    )

    for initialization in INITIALIZATIONS:

        means = [
            100 * as_float(
                index["aggregated"][
                    (initialization, fraction)
                ][f"{metric}_mean"]
            )
            for fraction in LABEL_FRACTIONS
        ]

        deviations = [
            100 * as_float(
                index["aggregated"][
                    (initialization, fraction)
                ][f"{metric}_std"]
            )
            for fraction in LABEL_FRACTIONS
        ]

        ax.errorbar(
            LABEL_FRACTIONS,
            means,
            yerr=deviations,
            label=DISPLAY_NAMES[initialization],
            color=COLORS[initialization],
            marker=MARKERS[initialization],
            capsize=4,
            elinewidth=1.4,
        )

    configure_label_axis(ax)

    ax.set_ylim(0, 100)

    ax.set_ylabel(ylabel)

    ax.set_title(
        title,
        pad=14,
    )

    ax.legend(
        loc="lower right"
    )

    add_footer(
        fig,
        (
            "STL-10 validation set | "
            "Error bars: sample SD (n=3) | "
            "Frozen encoders"
        ),
    )

    fig.tight_layout(
        rect=(0, 0.06, 1, 1)
    )

    save_figure(
        fig,
        name,
        registry,
    )


# =========================================================
# Figure 03:
# Accuracy gain over random
# =========================================================


def plot_accuracy_gain(
    index,
    registry,
):

    fig, ax = plt.subplots(
        figsize=(8.6, 5.8)
    )

    x = np.arange(
        len(LABEL_FRACTIONS)
    )

    width = 0.34

    for offset, initialization in [
        (-width / 2, "imagenet"),
        (width / 2, "simclr"),
    ]:

        means = [
            as_float(
                index["encoders"][
                    (
                        initialization,
                        "random",
                        fraction,
                    )
                ]["accuracy_gain_pp_mean"]
            )
            for fraction in LABEL_FRACTIONS
        ]

        deviations = [
            as_float(
                index["encoders"][
                    (
                        initialization,
                        "random",
                        fraction,
                    )
                ]["accuracy_gain_pp_std"]
            )
            for fraction in LABEL_FRACTIONS
        ]

        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=deviations,
            capsize=4,
            color=COLORS[initialization],
            label=DISPLAY_NAMES[initialization],
        )

        ax.bar_label(
            bars,
            fmt="+%.1f",
            padding=9,
            fontsize=9,
        )

    ax.axhline(
        0,
        color="#334155",
        linewidth=1,
    )

    ax.set_xticks(x)

    ax.set_xticklabels([
        f"{fraction}%"
        for fraction in LABEL_FRACTIONS
    ])

    ax.set_xlabel(
        "Labeled training data"
    )

    ax.set_ylabel(
        "Accuracy gain (percentage points)"
    )

    ax.set_title(
        "Pretrained Encoder Gains over Random",
        pad=14,
    )

    ax.set_ylim(
        0,
        80,
    )

    ax.legend(
        loc="upper right"
    )

    add_footer(
        fig,
        (
            "Paired differences by seed and label budget | "
            "Error bars: sample SD (n=3)"
        ),
    )

    fig.tight_layout(
        rect=(0, 0.06, 1, 1)
    )

    save_figure(
        fig,
        FIGURE_NAMES[2],
        registry,
    )


# =========================================================
# Figure 04:
# Accuracy retention
# =========================================================


def plot_accuracy_retention(
    index,
    registry,
):

    fig, ax = plt.subplots(
        figsize=(8.6, 5.8)
    )

    fractions = [10, 25, 50, 100]

    for initialization in INITIALIZATIONS:

        means = [
            as_float(
                index["retention"][
                    (initialization, fraction)
                ][
                    "accuracy_retention_percent_mean"
                ]
            )
            for fraction in fractions[:-1]
        ]

        deviations = [
            as_float(
                index["retention"][
                    (initialization, fraction)
                ][
                    "accuracy_retention_percent_std"
                ]
            )
            for fraction in fractions[:-1]
        ]

        means.append(100.0)
        deviations.append(0.0)

        ax.errorbar(
            fractions,
            means,
            yerr=deviations,
            marker=MARKERS[initialization],
            color=COLORS[initialization],
            label=DISPLAY_NAMES[initialization],
            capsize=4,
        )

    ax.axhline(
        100,
        color="#94A3B8",
        linestyle=":",
        linewidth=1.5,
    )

    configure_label_axis(ax)

    ax.set_ylabel(
        "Accuracy retained relative to 100% labels (%)"
    )

    ax.set_title(
        "Linear Probing Performance Retention",
        pad=14,
    )

    ax.set_ylim(
        bottom=0
    )

    ax.legend(
        loc="lower right"
    )

    add_footer(
        fig,
        (
            "Mean of paired reduced-label / full-label ratios | "
            "Error bars: sample SD (n=3)"
        ),
    )

    fig.tight_layout(
        rect=(0, 0.06, 1, 1)
    )

    save_figure(
        fig,
        FIGURE_NAMES[3],
        registry,
    )


# =========================================================
# Figure 05:
# Seed variability
# =========================================================


def plot_seed_variability(
    index,
    registry,
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13.8, 5.0),
        sharey=True,
    )

    seed_markers = {
        42: "o",
        123: "s",
        3407: "^",
    }

    for ax, initialization in zip(
        axes,
        INITIALIZATIONS,
    ):

        for seed in SEEDS:

            values = [
                100 * index["runs"][
                    (
                        initialization,
                        fraction,
                        seed,
                    )
                ]["accuracy"]
                for fraction in LABEL_FRACTIONS
            ]

            ax.plot(
                LABEL_FRACTIONS,
                values,
                marker=seed_markers[seed],
                linestyle="--",
                linewidth=1.2,
                alpha=0.55,
                label=f"Seed {seed}",
            )

        means = [
            100 * index["aggregated"][
                (initialization, fraction)
            ]["accuracy_mean"]
            for fraction in LABEL_FRACTIONS
        ]

        ax.plot(
            LABEL_FRACTIONS,
            means,
            color=COLORS[initialization],
            marker="D",
            linewidth=2.7,
            label="Mean",
        )

        ax.set_title(
            DISPLAY_NAMES[initialization]
        )

        configure_label_axis(ax)

        ax.set_ylim(0, 100)

    axes[0].set_ylabel(
        "Validation accuracy (%)"
    )

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=4,
    )

    fig.suptitle(
        "Seed-Level Performance Variability",
        fontsize=15,
        fontweight="semibold",
    )

    add_footer(
        fig,
        (
            "Three downstream seeds | "
            "Fixed dataset partitions | "
            "One fixed SimCLR pretrained encoder"
        ),
    )

    fig.tight_layout(
        rect=(0, 0.06, 1, 0.84)
    )

    save_figure(
        fig,
        FIGURE_NAMES[4],
        registry,
    )


# =========================================================
# Figure 06:
# Linear probing versus full training
# =========================================================


def plot_probe_vs_full(
    index,
    registry,
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.0, 5.3),
        sharey=True,
    )

    for ax, initialization in zip(
        axes,
        INITIALIZATIONS,
    ):

        rows = [
            index["full_training"][
                (initialization, fraction)
            ]
            for fraction in LABEL_FRACTIONS
        ]

        probe = [
            100 * as_float(
                row["linear_probe_accuracy_mean"]
            )
            for row in rows
        ]

        probe_sd = [
            100 * as_float(
                row["linear_probe_accuracy_std"]
            )
            for row in rows
        ]

        full = [
            100 * as_float(
                row["full_training_accuracy_mean"]
            )
            for row in rows
        ]

        full_sd = [
            100 * as_float(
                row["full_training_accuracy_std"]
            )
            for row in rows
        ]

        full_label = (
            "Training from Scratch"
            if initialization == "random"
            else "Full Fine-Tuning"
        )

        ax.errorbar(
            LABEL_FRACTIONS,
            probe,
            yerr=probe_sd,
            label="Linear Probing",
            color=PROBE_COLOR,
            marker="o",
            capsize=3,
        )

        ax.errorbar(
            LABEL_FRACTIONS,
            full,
            yerr=full_sd,
            label=full_label,
            color=FULL_COLOR,
            marker="s",
            linestyle="--",
            capsize=3,
        )

        ax.set_title(
            DISPLAY_NAMES[initialization]
        )

        configure_label_axis(ax)

        ax.set_ylim(0, 100)

        ax.legend(
            loc="lower right",
            fontsize=9,
        )

    axes[0].set_ylabel(
        "Validation accuracy (%)"
    )

    fig.suptitle(
        "Linear Probing versus Full Model Training",
        fontsize=15,
        fontweight="semibold",
    )

    add_footer(
        fig,
        (
            "Error bars: sample SD (n=3) | "
            "Same validation partition | "
            "Optimization protocols differ"
        ),
    )

    fig.tight_layout(
        rect=(0, 0.06, 1, 0.92)
    )

    save_figure(
        fig,
        FIGURE_NAMES[5],
        registry,
    )


# =========================================================
# Figure 07:
# Full training performance gain
# =========================================================


def plot_full_training_gain(
    index,
    registry,
):

    fig, ax = plt.subplots(
        figsize=(9.5, 6.0)
    )

    x = np.arange(
        len(LABEL_FRACTIONS)
    )

    width = 0.24

    for position, initialization in enumerate(
        INITIALIZATIONS
    ):

        means = [
            as_float(
                index["full_training"][
                    (initialization, fraction)
                ][
                    "full_minus_probe_accuracy_pp_mean"
                ]
            )
            for fraction in LABEL_FRACTIONS
        ]

        deviations = [
            as_float(
                index["full_training"][
                    (initialization, fraction)
                ][
                    "full_minus_probe_accuracy_pp_std"
                ]
            )
            for fraction in LABEL_FRACTIONS
        ]

        ax.bar(
            x + (position - 1) * width,
            means,
            width,
            yerr=deviations,
            capsize=3,
            color=COLORS[initialization],
            label=DISPLAY_NAMES[initialization],
        )

    ax.axhline(
        0,
        color="#1E293B",
        linewidth=1.1,
    )

    ax.set_xticks(x)

    ax.set_xticklabels([
        f"{fraction}%"
        for fraction in LABEL_FRACTIONS
    ])

    ax.set_xlabel(
        "Labeled training data"
    )

    ax.set_ylabel(
        "Full training - linear probe (pp)"
    )

    ax.set_title(
        "Accuracy Differences between Training Strategies",
        pad=14,
    )

    ax.legend(
        loc="upper left"
    )

    add_footer(
        fig,
        (
            "Positive: full training is better | "
            "Negative: linear probing is better | "
            "Paired sample SD (n=3)"
        ),
    )

    fig.tight_layout(
        rect=(0, 0.06, 1, 1)
    )

    save_figure(
        fig,
        FIGURE_NAMES[6],
        registry,
    )


# =========================================================
# Figure 08:
# Downstream training time
# =========================================================


def plot_training_time(
    index,
    registry,
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.0, 5.4),
        sharey=True,
    )

    x = np.arange(
        len(LABEL_FRACTIONS)
    )

    width = 0.35

    for ax, initialization in zip(
        axes,
        INITIALIZATIONS,
    ):

        rows = [
            index["full_training"][
                (initialization, fraction)
            ]
            for fraction in LABEL_FRACTIONS
        ]

        probe = [
            as_float(
                row[
                    "linear_probe_training_seconds_mean"
                ]
            )
            for row in rows
        ]

        probe_sd = [
            as_float(
                row[
                    "linear_probe_training_seconds_std"
                ]
            )
            for row in rows
        ]

        full = [
            as_float(
                row[
                    "full_training_seconds_mean"
                ]
            )
            for row in rows
        ]

        full_sd = [
            as_float(
                row[
                    "full_training_seconds_std"
                ]
            )
            for row in rows
        ]

        ax.bar(
            x - width / 2,
            probe,
            width,
            yerr=probe_sd,
            capsize=3,
            color=PROBE_COLOR,
            label="Linear Probing",
        )

        ax.bar(
            x + width / 2,
            full,
            width,
            yerr=full_sd,
            capsize=3,
            color=FULL_COLOR,
            label="Full Training",
        )

        ax.set_xticks(x)

        ax.set_xticklabels([
            f"{fraction}%"
            for fraction in LABEL_FRACTIONS
        ])

        ax.set_xlabel(
            "Labeled training data"
        )

        ax.set_title(
            DISPLAY_NAMES[initialization]
        )

        ax.legend(
            loc="upper left",
            fontsize=9,
        )

        ax.set_ylim(
            bottom=0
        )

    axes[0].set_ylabel(
        "Training time (seconds)"
    )

    fig.suptitle(
        "Downstream Training Cost Comparison",
        fontsize=15,
        fontweight="semibold",
    )

    add_footer(
        fig,
        (
            "Error bars: sample SD (n=3) | "
            "Pretraining cost excluded | "
            "Protocol-specific overhead included"
        ),
    )

    fig.tight_layout(
        rect=(0, 0.06, 1, 0.92)
    )

    save_figure(
        fig,
        FIGURE_NAMES[7],
        registry,
    )


# =========================================================
# Figure 09:
# Accuracy heatmap
# =========================================================


def plot_accuracy_heatmap(
    index,
    registry,
):

    fig, ax = plt.subplots(
        figsize=(8.6, 4.9)
    )

    matrix = np.array([
        [
            100 * index["aggregated"][
                (initialization, fraction)
            ]["accuracy_mean"]
            for fraction in LABEL_FRACTIONS
        ]
        for initialization in INITIALIZATIONS
    ])

    deviations = np.array([
        [
            100 * index["aggregated"][
                (initialization, fraction)
            ]["accuracy_std"]
            for fraction in LABEL_FRACTIONS
        ]
        for initialization in INITIALIZATIONS
    ])

    heatmap = ax.imshow(
        matrix,
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        aspect="auto",
    )

    ax.set_xticks(
        np.arange(
            len(LABEL_FRACTIONS)
        )
    )

    ax.set_xticklabels([
        f"{fraction}%"
        for fraction in LABEL_FRACTIONS
    ])

    ax.set_yticks(
        np.arange(
            len(INITIALIZATIONS)
        )
    )

    ax.set_yticklabels([
        DISPLAY_NAMES[initialization]
        for initialization in INITIALIZATIONS
    ])

    for i in range(
        matrix.shape[0]
    ):

        for j in range(
            matrix.shape[1]
        ):

            value = matrix[i, j]

            text_color = (
                "white"
                if value >= 70
                else "#0F172A"
            )

            ax.text(
                j,
                i,
                (
                    f"{value:.2f}\n"
                    f"± {deviations[i, j]:.2f}"
                ),
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="semibold",
            )

    ax.grid(False)

    ax.set_xlabel(
        "Labeled training data"
    )

    ax.set_title(
        "Linear Probing Accuracy Heatmap",
        pad=14,
    )

    colorbar = fig.colorbar(
        heatmap,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    colorbar.set_label(
        "Validation accuracy (%)"
    )

    add_footer(
        fig,
        (
            "Cell values: mean ± sample SD | "
            "Three downstream seeds"
        ),
    )

    fig.tight_layout(
        rect=(0, 0.06, 1, 1)
    )

    save_figure(
        fig,
        FIGURE_NAMES[8],
        registry,
    )


# =========================================================
# Figure 10:
# Accuracy versus downstream training cost
# =========================================================


def plot_accuracy_vs_cost(
    index,
    registry,
):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.0, 5.8),
        sharex=True,
        sharey=True,
    )

    for ax, strategy in zip(
        axes,
        [
            "linear_probe",
            "full_training",
        ],
    ):

        for initialization in INITIALIZATIONS:

            rows = [
                index["full_training"][
                    (initialization, fraction)
                ]
                for fraction in LABEL_FRACTIONS
            ]

            times = [
                as_float(
                    row[
                        f"{strategy}_training_seconds_mean"
                    ]
                )
                if strategy == "linear_probe"
                else as_float(
                    row["full_training_seconds_mean"]
                )
                for row in rows
            ]

            accuracies = [
                100 * as_float(
                    row[
                        f"{strategy}_accuracy_mean"
                    ]
                )
                for row in rows
            ]

            ax.scatter(
                times,
                accuracies,
                s=85,
                color=COLORS[initialization],
                marker=MARKERS[initialization],
                label=DISPLAY_NAMES[initialization],
                edgecolors="white",
                linewidths=0.8,
            )

            for elapsed, accuracy, fraction in zip(
                times,
                accuracies,
                LABEL_FRACTIONS,
            ):

                ax.annotate(
                    f"{fraction}%",
                    (elapsed, accuracy),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=8,
                )

        ax.set_xlabel(
            "Mean downstream training time (s)"
        )

        ax.set_ylim(
            0,
            100,
        )

        ax.set_title(
            "Linear Probing"
            if strategy == "linear_probe"
            else "Full Model Training"
        )

        ax.legend(
            loc="lower right"
        )

    axes[0].set_ylabel(
        "Mean validation accuracy (%)"
    )

    fig.suptitle(
        "Accuracy versus Downstream Training Cost",
        fontsize=15,
        fontweight="semibold",
    )

    add_footer(
        fig,
        (
            "Each point represents 3 downstream seeds | "
            "Labels indicate annotation budgets | "
            "Pretraining cost excluded"
        ),
    )

    fig.tight_layout(
        rect=(0, 0.06, 1, 0.92)
    )

    save_figure(
        fig,
        FIGURE_NAMES[9],
        registry,
    )


# =========================================================
# Output verification
# =========================================================


def verify_generated_figures(registry):

    require(
        len(registry) == EXPECTED_FIGURES,
        "Unexpected figure count.",
    )

    require(
        {
            row["figure"]
            for row in registry
        }
        == set(FIGURE_NAMES),
        "Unexpected figure names.",
    )

    verified_files = 0

    for name in FIGURE_NAMES:

        png_path = (
            OUTPUT_DIR / f"{name}.png"
        )

        pdf_path = (
            OUTPUT_DIR / f"{name}.pdf"
        )

        require(
            png_path.is_file()
            and png_path.stat().st_size > 0,
            f"Missing PNG: {name}",
        )

        require(
            pdf_path.is_file()
            and pdf_path.stat().st_size > 0,
            f"Missing PDF: {name}",
        )

        with png_path.open("rb") as file:

            require(
                file.read(8)
                == b"\x89PNG\r\n\x1a\n",
                f"Invalid PNG signature: {name}",
            )

        with pdf_path.open("rb") as file:

            require(
                file.read(5) == b"%PDF-",
                f"Invalid PDF signature: {name}",
            )

        verified_files += 2

    require(
        verified_files == 20,
        "Unexpected verified file count.",
    )

    return verified_files


# =========================================================
# Main
# =========================================================


def main():

    start_time = time.perf_counter()

    print("=" * 75)
    print("CMP722 - Linear Probing Visualization")
    print("=" * 75)

    print("Evaluation split: Validation")
    print("Expected figures: 10")
    print("Expected image files: 20")
    print("PNG resolution: 300 DPI")
    print("PDF format: Vector")
    print("Error bars: Sample standard deviation")
    print("Downstream seeds: 42, 123, 3407")
    print("Official test evaluation: Disabled")
    print("Model retraining: Disabled")

    print("\nValidating source data...")
    print("-" * 75)

    data = load_source_data()

    index = validate_source_data(data)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    configure_plot_style()

    registry = []

    print("\nGenerating figures...")
    print("-" * 75)

    plot_metric_curve(
        index=index,
        metric="accuracy",
        ylabel="Validation accuracy (%)",
        title="Linear Probing Label Efficiency",
        name=FIGURE_NAMES[0],
        registry=registry,
    )

    plot_metric_curve(
        index=index,
        metric="macro_f1",
        ylabel="Validation Macro F1 (%)",
        title="Linear Probing Macro F1",
        name=FIGURE_NAMES[1],
        registry=registry,
    )

    plot_accuracy_gain(
        index,
        registry,
    )

    plot_accuracy_retention(
        index,
        registry,
    )

    plot_seed_variability(
        index,
        registry,
    )

    plot_probe_vs_full(
        index,
        registry,
    )

    plot_full_training_gain(
        index,
        registry,
    )

    plot_training_time(
        index,
        registry,
    )

    plot_accuracy_heatmap(
        index,
        registry,
    )

    plot_accuracy_vs_cost(
        index,
        registry,
    )

    verified_files = (
        verify_generated_figures(registry)
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    report = {
        "experiment":
            "linear_probe_visualization",
        "evaluation_split": "validation",
        "validated_linear_probe_runs": 36,
        "validated_aggregated_configurations": 12,
        "validated_encoder_comparisons": 12,
        "validated_full_training_comparisons": 12,
        "validated_reduced_label_comparisons": 9,
        "source_consistency_checks": 6,
        "initializations": INITIALIZATIONS,
        "label_fractions": LABEL_FRACTIONS,
        "seeds": SEEDS,
        "standard_deviation":
            "sample_ddof_1",
        "error_bar_definition":
            "sample_standard_deviation",
        "expected_figures": EXPECTED_FIGURES,
        "generated_figures": len(registry),
        "verified_image_files": verified_files,
        "png_files": 10,
        "pdf_files": 10,
        "png_dpi": DPI,
        "pdf_format": "vector",
        "figure_registry": registry,
        "pretraining_cost_included": False,
        "model_retraining": False,
        "model_reevaluation": False,
        "test_evaluated": False,
        "supplementary": True,
        "manual_visual_inspection": "pending",
        "duration_seconds": elapsed,
        "status": "completed",
    }

    save_json(
        report,
        OUTPUT_DIR
        / "linear_probe_visualization_report.json",
    )

    print("\n" + "=" * 75)
    print("LINEAR PROBING VISUALIZATION COMPLETED")
    print("=" * 75)

    print("Source consistency checks: 6/6")
    print("Validated linear probing runs: 36")
    print("Aggregated configurations: 12")
    print("Generated figures: 10/10")
    print("Verified image files: 20/20")
    print("PNG files: 10")
    print("PDF files: 10")
    print("PNG resolution: 300 DPI")
    print("Error bars: Sample SD (ddof=1)")
    print("Evaluation split: Validation")
    print("Model retraining: No")
    print("Model reevaluation: No")
    print("Official test evaluated: No")
    print("Manual visual inspection: Pending")

    print(
        f"Duration: {elapsed:.2f}s"
    )

    print(
        f"Output directory: {OUTPUT_DIR}"
    )

    print("Status: COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
