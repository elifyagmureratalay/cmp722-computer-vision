
from pathlib import Path

import csv
import hashlib
import itertools
import json
import math
import statistics
import time

from experiments.run_linear_probe_matrix import (
    verify_completed_experiment,
    get_run_name,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROBE_ROOT = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "linear_probe"
)

FULL_TRAINING_PATH = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "label_efficiency"
    / "all_runs.json"
)

OUTPUT_DIR = PROBE_ROOT / "aggregated"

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

FULL_TRAINING_METHODS = {
    "random": "baseline",
    "imagenet": "transfer",
    "simclr": "simclr",
}

FULL_TRAINING_NAMES = {
    "random": "Scratch",
    "imagenet": "ImageNet",
    "simclr": "SimCLR",
}

LABEL_FRACTIONS = [10, 25, 50, 100]

SEEDS = [42, 123, 3407]

TRAINING_SAMPLES = {
    10: 400,
    25: 1000,
    50: 2000,
    100: 4000,
}

EXPECTED_TOTAL_PARAMETERS = 11_181_642
EXPECTED_TRAINABLE_PARAMETERS = 5_130
EXPECTED_FROZEN_PARAMETERS = 11_176_512

SIMCLR_ENCODER_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "simclr_b256_e50_seed42"
    / "encoder_final.pt"
)

CLASSIFICATION_METRICS = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "loss",
]

AGGREGATION_METRICS = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "loss",
    "training_seconds",
    "mean_train_epoch_seconds",
    "mean_train_images_per_second",
    "checkpoint_verification_seconds",
    "encoder_integrity_verification_seconds",
    "best_epoch",
    "epochs_completed",
]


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


def save_csv(rows, path):

    require(
        len(rows) > 0,
        f"No rows available for: {path}",
    )

    path = Path(path)

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    fieldnames = list(rows[0].keys())

    for row in rows:

        require(
            set(row.keys()) == set(fieldnames),
            "Inconsistent CSV row structure.",
        )

    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary_path.replace(path)


def calculate_sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def calculate_statistics(values):

    values = [
        float(value)
        for value in values
    ]

    require(
        len(values) == len(SEEDS),
        "Expected exactly three seed values.",
    )

    require(
        all(
            math.isfinite(value)
            for value in values
        ),
        "Non-finite statistical input.",
    )

    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
    }


def add_statistics(
    row,
    prefix,
    values,
):

    result = calculate_statistics(values)

    for key, value in result.items():

        row[f"{prefix}_{key}"] = value


def validate_classification_metrics(
    metrics,
    context,
):

    for metric in CLASSIFICATION_METRICS:

        value = float(metrics[metric])

        require(
            math.isfinite(value),
            f"Non-finite metric: "
            f"{context} / {metric}",
        )

        if metric == "loss":

            require(
                value >= 0,
                f"Invalid loss: {context}",
            )

        else:

            require(
                0 <= value <= 1,
                f"Invalid classification metric: "
                f"{context} / {metric}",
            )


# =========================================================
# Load and validate linear probing experiments
# =========================================================


def collect_linear_probe_runs():

    rows = []

    source_hashes = set()

    expected_encoder_checks = 0
    checkpoint_metric_checks = 0

    print("\nValidating linear probing runs...")
    print("-" * 75)

    for initialization, fraction, seed in (
        itertools.product(
            INITIALIZATIONS,
            LABEL_FRACTIONS,
            SEEDS,
        )
    ):

        summary = verify_completed_experiment(
            initialization,
            fraction,
            seed,
        )

        run_name = get_run_name(
            initialization,
            fraction,
            seed,
        )

        metrics = summary[
            "best_validation_metrics"
        ]

        validate_classification_metrics(
            metrics,
            run_name,
        )

        row = {
            "run_name": run_name,
            "method": DISPLAY_NAMES[
                initialization
            ],
            "initialization": initialization,
            "seed": seed,
            "label_fraction": fraction,
            "training_samples":
                summary["training_samples"],
            "validation_samples":
                summary["validation_samples"],
            "accuracy":
                float(metrics["accuracy"]),
            "macro_precision":
                float(metrics["macro_precision"]),
            "macro_recall":
                float(metrics["macro_recall"]),
            "macro_f1":
                float(metrics["macro_f1"]),
            "weighted_f1":
                float(metrics["weighted_f1"]),
            "loss":
                float(metrics["loss"]),
            "best_epoch":
                summary["best_epoch"],
            "epochs_completed":
                summary["epochs_completed"],
            "epochs_requested":
                summary["epochs_requested"],
            "early_stopping":
                summary["early_stopping"],
            "training_seconds":
                summary["total_training_seconds"],
            "mean_train_epoch_seconds":
                summary["mean_train_epoch_seconds"],
            "mean_train_images_per_second":
                summary["mean_train_images_per_second"],
            "checkpoint_verification_seconds":
                summary[
                    "checkpoint_verification_seconds"
                ],
            "encoder_integrity_verification_seconds":
                summary[
                    "encoder_integrity_verification_seconds"
                ],
            "total_parameters":
                summary["parameters"]["total"],
            "trainable_parameters":
                summary["parameters"]["trainable"],
            "frozen_parameters":
                summary["parameters"]["frozen"],
            "encoder_integrity_checks":
                summary["encoder_integrity_checks"],
            "checkpoint_metric_checks":
                summary["checkpoint_metric_checks"],
            "verified_encoder_state_tensors":
                summary[
                    "verified_encoder_state_tensors"
                ],
            "device":
                summary["device"],
            "encoder_frozen": True,
            "evaluation_split": "validation",
            "test_evaluated": False,
            "supplementary": True,
            "status": "completed",
        }

        require(
            row["device"] == "mps",
            f"Unexpected device: {run_name}",
        )

        require(
            row["training_samples"]
            == TRAINING_SAMPLES[fraction]
            and row["validation_samples"] == 1000,
            f"Dataset size mismatch: {run_name}",
        )

        require(
            row["total_parameters"]
            == EXPECTED_TOTAL_PARAMETERS
            and row["trainable_parameters"]
            == EXPECTED_TRAINABLE_PARAMETERS
            and row["frozen_parameters"]
            == EXPECTED_FROZEN_PARAMETERS,
            f"Parameter count mismatch: {run_name}",
        )

        require(
            row["encoder_integrity_checks"]
            == row["epochs_completed"],
            f"Missing encoder checks: {run_name}",
        )

        require(
            row["checkpoint_metric_checks"] == 6,
            f"Missing checkpoint checks: {run_name}",
        )

        for metric in AGGREGATION_METRICS:

            require(
                math.isfinite(
                    float(row[metric])
                ),
                f"Non-finite aggregate input: "
                f"{run_name} / {metric}",
            )

        if initialization == "simclr":

            source_hashes.add(
                summary[
                    "encoder_checkpoint_sha256"
                ]
            )

        expected_encoder_checks += (
            row["encoder_integrity_checks"]
        )

        checkpoint_metric_checks += (
            row["checkpoint_metric_checks"]
        )

        rows.append(row)

        print(f"[PASS] {run_name}")

    require(
        len(rows) == 36,
        "Expected 36 completed linear probes.",
    )

    require(
        len({
            row["run_name"]
            for row in rows
        }) == 36,
        "Duplicate linear probing runs.",
    )

    require(
        len(source_hashes) == 1,
        "SimCLR experiments used different "
        "source checkpoint hashes.",
    )

    current_source_hash = calculate_sha256(
        SIMCLR_ENCODER_PATH
    )

    require(
        current_source_hash
        == next(iter(source_hashes)),
        "Current SimCLR source checkpoint "
        "does not match the recorded hashes.",
    )

    require(
        checkpoint_metric_checks == 216,
        "Unexpected total checkpoint metric checks.",
    )

    print("-" * 75)
    print("[PASS] Linear probing runs: 36/36")
    print(
        "[PASS] Recorded checkpoint checks: "
        "216/216"
    )
    print(
        "[PASS] Encoder integrity checks: "
        f"{expected_encoder_checks}"
    )
    print(
        "[PASS] Shared SimCLR source "
        "checkpoint SHA-256"
    )

    return (
        rows,
        expected_encoder_checks,
        checkpoint_metric_checks,
        current_source_hash,
    )


# =========================================================
# Aggregate linear probing results
# =========================================================


def aggregate_linear_probe_runs(rows):

    aggregated = []

    for initialization, fraction in (
        itertools.product(
            INITIALIZATIONS,
            LABEL_FRACTIONS,
        )
    ):

        group = [
            row
            for row in rows
            if row["initialization"]
            == initialization
            and row["label_fraction"]
            == fraction
        ]

        require(
            len(group) == 3
            and sorted(
                row["seed"]
                for row in group
            ) == sorted(SEEDS),
            "Incomplete seed group.",
        )

        result = {
            "method":
                DISPLAY_NAMES[initialization],
            "initialization": initialization,
            "label_fraction": fraction,
            "training_samples":
                TRAINING_SAMPLES[fraction],
            "validation_samples": 1000,
            "n_seeds": len(group),
            "total_parameters":
                EXPECTED_TOTAL_PARAMETERS,
            "trainable_parameters":
                EXPECTED_TRAINABLE_PARAMETERS,
            "frozen_parameters":
                EXPECTED_FROZEN_PARAMETERS,
        }

        for metric in AGGREGATION_METRICS:

            add_statistics(
                result,
                metric,
                [
                    row[metric]
                    for row in group
                ],
            )

        result["early_stopping_count"] = sum(
            row["early_stopping"]
            for row in group
        )

        result["encoder_integrity_checks"] = sum(
            row["encoder_integrity_checks"]
            for row in group
        )

        result["checkpoint_metric_checks"] = sum(
            row["checkpoint_metric_checks"]
            for row in group
        )

        result["evaluation_split"] = (
            "validation"
        )

        result["test_evaluated"] = False

        aggregated.append(result)

    require(
        len(aggregated) == 12,
        "Expected 12 aggregated configurations.",
    )

    return aggregated


# =========================================================
# Encoder representation comparisons
# =========================================================


def compare_encoders(rows):

    index = {
        (
            row["initialization"],
            row["label_fraction"],
            row["seed"],
        ): row
        for row in rows
    }

    comparison_pairs = [
        ("imagenet", "random"),
        ("simclr", "random"),
        ("imagenet", "simclr"),
    ]

    comparisons = []

    for (method, reference), fraction in (
        itertools.product(
            comparison_pairs,
            LABEL_FRACTIONS,
        )
    ):

        accuracy_gains = []
        f1_gains = []

        for seed in SEEDS:

            current = index[
                (method, fraction, seed)
            ]

            baseline = index[
                (reference, fraction, seed)
            ]

            accuracy_gains.append(
                100 * (
                    current["accuracy"]
                    - baseline["accuracy"]
                )
            )

            f1_gains.append(
                current["macro_f1"]
                - baseline["macro_f1"]
            )

        result = {
            "method":
                DISPLAY_NAMES[method],
            "reference":
                DISPLAY_NAMES[reference],
            "initialization": method,
            "reference_initialization":
                reference,
            "label_fraction": fraction,
            "training_samples":
                TRAINING_SAMPLES[fraction],
            "n_seeds": 3,
        }

        add_statistics(
            result,
            "accuracy_gain_pp",
            accuracy_gains,
        )

        add_statistics(
            result,
            "macro_f1_gain",
            f1_gains,
        )

        result[
            "positive_accuracy_gain_count"
        ] = sum(
            gain > 0
            for gain in accuracy_gains
        )

        result[
            "positive_macro_f1_gain_count"
        ] = sum(
            gain > 0
            for gain in f1_gains
        )

        comparisons.append(result)

    require(
        len(comparisons) == 12,
        "Expected 12 encoder comparisons.",
    )

    return comparisons


# =========================================================
# Load previously completed full training results
# =========================================================


def load_full_training_runs():

    rows = load_json(
        FULL_TRAINING_PATH
    )

    require(
        isinstance(rows, list)
        and len(rows) == 36,
        "Expected 36 full training runs.",
    )

    expected_keys = {
        (
            method,
            fraction,
            seed,
        )
        for method, fraction, seed in (
            itertools.product(
                FULL_TRAINING_METHODS.values(),
                LABEL_FRACTIONS,
                SEEDS,
            )
        )
    }

    index = {}

    for row in rows:

        key = (
            row["method_id"],
            row["label_fraction"],
            row["seed"],
        )

        require(
            key in expected_keys,
            f"Unexpected full training run: {key}",
        )

        require(
            key not in index,
            f"Duplicate full training run: {key}",
        )

        require(
            row["status"] == "completed",
            f"Incomplete full training run: {key}",
        )

        require(
            row["test_evaluated"] is False,
            f"Expected validation-only "
            f"training summary: {key}",
        )

        require(
            row["training_samples"]
            == TRAINING_SAMPLES[
                row["label_fraction"]
            ]
            and row["validation_samples"] == 1000,
            f"Dataset size mismatch: {key}",
        )

        require(
            row["parameters"]
            == EXPECTED_TOTAL_PARAMETERS
            and row["trainable_parameters"]
            == EXPECTED_TOTAL_PARAMETERS,
            f"Parameter count mismatch: {key}",
        )

        require(
            row["device"] == "mps"
            and row["batch_size"] == 64,
            f"Training protocol mismatch: {key}",
        )

        expected_learning_rate = (
            0.001
            if row["method_id"] == "baseline"
            else 0.0001
        )

        require(
            row["learning_rate"]
            == expected_learning_rate,
            f"Learning rate mismatch: {key}",
        )

        validate_classification_metrics(
            row,
            str(key),
        )

        require(
            math.isfinite(
                float(row["training_seconds"])
            )
            and row["training_seconds"] > 0,
            f"Invalid training time: {key}",
        )

        index[key] = row

    require(
        set(index.keys()) == expected_keys,
        "Incomplete full training matrix.",
    )

    print(
        "\n[PASS] Full training validation "
        "results: 36/36"
    )

    return index


# =========================================================
# Linear probing versus full training
# =========================================================


def compare_full_training(
    probe_rows,
    full_training_index,
):

    probe_index = {
        (
            row["initialization"],
            row["label_fraction"],
            row["seed"],
        ): row
        for row in probe_rows
    }

    comparisons = []

    for initialization, fraction in (
        itertools.product(
            INITIALIZATIONS,
            LABEL_FRACTIONS,
        )
    ):

        full_method = (
            FULL_TRAINING_METHODS[
                initialization
            ]
        )

        probe_accuracy = []
        full_accuracy = []

        probe_f1 = []
        full_f1 = []

        accuracy_gaps = []
        f1_gaps = []

        probe_times = []
        full_times = []

        time_savings = []
        speedup_ratios = []

        for seed in SEEDS:

            probe = probe_index[
                (
                    initialization,
                    fraction,
                    seed,
                )
            ]

            full = full_training_index[
                (
                    full_method,
                    fraction,
                    seed,
                )
            ]

            require(
                probe["training_samples"]
                == full["training_samples"]
                and probe["validation_samples"]
                == full["validation_samples"],
                "Comparison dataset size mismatch.",
            )

            probe_accuracy.append(
                probe["accuracy"]
            )

            full_accuracy.append(
                full["accuracy"]
            )

            probe_f1.append(
                probe["macro_f1"]
            )

            full_f1.append(
                full["macro_f1"]
            )

            accuracy_gaps.append(
                100 * (
                    full["accuracy"]
                    - probe["accuracy"]
                )
            )

            f1_gaps.append(
                full["macro_f1"]
                - probe["macro_f1"]
            )

            probe_time = (
                probe["training_seconds"]
            )

            full_time = (
                full["training_seconds"]
            )

            require(
                probe_time > 0
                and full_time > 0,
                "Invalid training time.",
            )

            probe_times.append(probe_time)
            full_times.append(full_time)

            time_savings.append(
                100 * (
                    1 - probe_time / full_time
                )
            )

            speedup_ratios.append(
                full_time / probe_time
            )

        result = {
            "initialization": initialization,
            "linear_probe_method":
                DISPLAY_NAMES[initialization],
            "full_training_method":
                FULL_TRAINING_NAMES[
                    initialization
                ],
            "label_fraction": fraction,
            "training_samples":
                TRAINING_SAMPLES[fraction],
            "n_seeds": 3,
            "linear_probe_trainable_parameters":
                EXPECTED_TRAINABLE_PARAMETERS,
            "full_training_trainable_parameters":
                EXPECTED_TOTAL_PARAMETERS,
            "trainable_parameter_reduction_percent":
                100 * (
                    1
                    - EXPECTED_TRAINABLE_PARAMETERS
                    / EXPECTED_TOTAL_PARAMETERS
                ),
        }

        add_statistics(
            result,
            "linear_probe_accuracy",
            probe_accuracy,
        )

        add_statistics(
            result,
            "full_training_accuracy",
            full_accuracy,
        )

        add_statistics(
            result,
            "linear_probe_macro_f1",
            probe_f1,
        )

        add_statistics(
            result,
            "full_training_macro_f1",
            full_f1,
        )

        add_statistics(
            result,
            "full_minus_probe_accuracy_pp",
            accuracy_gaps,
        )

        add_statistics(
            result,
            "full_minus_probe_macro_f1",
            f1_gaps,
        )

        add_statistics(
            result,
            "linear_probe_training_seconds",
            probe_times,
        )

        add_statistics(
            result,
            "full_training_seconds",
            full_times,
        )

        add_statistics(
            result,
            "linear_probe_time_saving_percent",
            time_savings,
        )

        add_statistics(
            result,
            "full_to_probe_time_ratio",
            speedup_ratios,
        )

        result[
            "full_training_accuracy_wins"
        ] = sum(
            gap > 0
            for gap in accuracy_gaps
        )

        result["evaluation_split"] = (
            "validation"
        )

        comparisons.append(result)

    require(
        len(comparisons) == 12,
        "Expected 12 full training comparisons.",
    )

    return comparisons


# =========================================================
# Label efficiency and performance retention
# =========================================================


def compare_label_efficiency(rows):

    index = {
        (
            row["initialization"],
            row["label_fraction"],
            row["seed"],
        ): row
        for row in rows
    }

    comparisons = []

    for initialization, fraction in (
        itertools.product(
            INITIALIZATIONS,
            [10, 25, 50],
        )
    ):

        accuracy_values = []
        f1_values = []

        accuracy_drops = []
        f1_drops = []

        accuracy_retention = []
        f1_retention = []

        for seed in SEEDS:

            reduced = index[
                (
                    initialization,
                    fraction,
                    seed,
                )
            ]

            reference = index[
                (
                    initialization,
                    100,
                    seed,
                )
            ]

            require(
                reference["accuracy"] > 0
                and reference["macro_f1"] > 0,
                "Invalid retention reference.",
            )

            accuracy_values.append(
                reduced["accuracy"]
            )

            f1_values.append(
                reduced["macro_f1"]
            )

            accuracy_drops.append(
                100 * (
                    reference["accuracy"]
                    - reduced["accuracy"]
                )
            )

            f1_drops.append(
                reference["macro_f1"]
                - reduced["macro_f1"]
            )

            accuracy_retention.append(
                100
                * reduced["accuracy"]
                / reference["accuracy"]
            )

            f1_retention.append(
                100
                * reduced["macro_f1"]
                / reference["macro_f1"]
            )

        result = {
            "method":
                DISPLAY_NAMES[initialization],
            "initialization":
                initialization,
            "label_fraction": fraction,
            "reference_label_fraction": 100,
            "training_samples":
                TRAINING_SAMPLES[fraction],
            "reference_training_samples": 4000,
            "labels_saved":
                4000 - TRAINING_SAMPLES[fraction],
            "label_reduction_percent":
                100 - fraction,
            "n_seeds": 3,
        }

        add_statistics(
            result,
            "accuracy",
            accuracy_values,
        )

        add_statistics(
            result,
            "macro_f1",
            f1_values,
        )

        add_statistics(
            result,
            "accuracy_drop_pp",
            accuracy_drops,
        )

        add_statistics(
            result,
            "macro_f1_drop",
            f1_drops,
        )

        add_statistics(
            result,
            "accuracy_retention_percent",
            accuracy_retention,
        )

        add_statistics(
            result,
            "macro_f1_retention_percent",
            f1_retention,
        )

        comparisons.append(result)

    require(
        len(comparisons) == 9,
        "Expected nine reduced-label comparisons.",
    )

    return comparisons


# =========================================================
# Terminal reporting
# =========================================================


def print_aggregated_results(rows):

    print("\n" + "=" * 105)
    print("LINEAR PROBING - VALIDATION RESULTS")
    print("=" * 105)

    print(
        f"{'Encoder':<12}"
        f"{'Labels':>8}"
        f"{'Accuracy (%)':>23}"
        f"{'Macro F1':>23}"
        f"{'Training time (s)':>26}"
    )

    print("-" * 105)

    for row in rows:

        accuracy = (
            f"{100 * row['accuracy_mean']:.2f}"
            f" +/- "
            f"{100 * row['accuracy_std']:.2f}"
        )

        macro_f1 = (
            f"{row['macro_f1_mean']:.4f}"
            f" +/- "
            f"{row['macro_f1_std']:.4f}"
        )

        training_time = (
            f"{row['training_seconds_mean']:.2f}"
            f" +/- "
            f"{row['training_seconds_std']:.2f}"
        )

        print(
            f"{row['method']:<12}"
            f"{row['label_fraction']:>7}%"
            f"{accuracy:>23}"
            f"{macro_f1:>23}"
            f"{training_time:>26}"
        )

    print("=" * 105)
    print("Mean +/- sample standard deviation")
    print("Three downstream seeds per configuration")


def print_encoder_comparisons(rows):

    print("\n" + "=" * 95)
    print("PAIRED ENCODER COMPARISONS")
    print("=" * 95)

    print(
        f"{'Method':<12}"
        f"{'Reference':<12}"
        f"{'Labels':>8}"
        f"{'Accuracy gain (pp)':>23}"
        f"{'Macro F1 gain':>20}"
        f"{'Wins':>10}"
    )

    print("-" * 95)

    for row in rows:

        gain = (
            f"{row['accuracy_gain_pp_mean']:+.2f}"
            f" +/- "
            f"{row['accuracy_gain_pp_std']:.2f}"
        )

        wins = (
            f"{row['positive_accuracy_gain_count']}"
            f"/3"
        )

        print(
            f"{row['method']:<12}"
            f"{row['reference']:<12}"
            f"{row['label_fraction']:>7}%"
            f"{gain:>23}"
            f"{row['macro_f1_gain_mean']:>+20.6f}"
            f"{wins:>10}"
        )

    print("=" * 95)


def print_full_training_comparisons(rows):

    print("\n" + "=" * 100)
    print("LINEAR PROBING VS FULL TRAINING")
    print("=" * 100)

    print(
        f"{'Encoder':<12}"
        f"{'Labels':>8}"
        f"{'Probe Acc (%)':>17}"
        f"{'Full Acc (%)':>17}"
        f"{'Full-Probe (pp)':>19}"
        f"{'Time ratio':>16}"
    )

    print("-" * 100)

    for row in rows:

        print(
            f"{row['linear_probe_method']:<12}"
            f"{row['label_fraction']:>7}%"
            f"{100 * row['linear_probe_accuracy_mean']:>17.2f}"
            f"{100 * row['full_training_accuracy_mean']:>17.2f}"
            f"{row['full_minus_probe_accuracy_pp_mean']:>+19.2f}"
            f"{row['full_to_probe_time_ratio_mean']:>15.2f}x"
        )

    print("=" * 100)
    print(
        "Time ratio = mean of paired "
        "full-training / probe-training ratios."
    )


def print_label_efficiency(rows):

    print("\n" + "=" * 85)
    print("LINEAR PROBING LABEL EFFICIENCY")
    print("=" * 85)

    print(
        f"{'Encoder':<12}"
        f"{'Labels':>8}"
        f"{'Saved labels':>15}"
        f"{'Accuracy drop (pp)':>22}"
        f"{'Retention (%)':>20}"
    )

    print("-" * 85)

    for row in rows:

        print(
            f"{row['method']:<12}"
            f"{row['label_fraction']:>7}%"
            f"{row['labels_saved']:>15}"
            f"{row['accuracy_drop_pp_mean']:>22.2f}"
            f"{row['accuracy_retention_percent_mean']:>20.2f}"
        )

    print("=" * 85)


# =========================================================
# Main
# =========================================================


def main():

    start_time = time.perf_counter()

    print("=" * 75)
    print("CMP722 - Linear Probing Result Aggregation")
    print("=" * 75)

    print("Evaluation split: Validation")
    print("Initializations: Random, ImageNet, SimCLR")
    print("Label fractions: 10, 25, 50, 100")
    print("Seeds: 42, 123, 3407")
    print("Official test evaluation: Disabled")
    print("Model retraining: Disabled")

    (
        all_runs,
        encoder_integrity_checks,
        checkpoint_metric_checks,
        simclr_source_hash,
    ) = collect_linear_probe_runs()

    aggregated = aggregate_linear_probe_runs(
        all_runs
    )

    print(
        "[PASS] Aggregated linear probing "
        "configurations: 12/12"
    )

    encoder_comparisons = compare_encoders(
        all_runs
    )

    print(
        "[PASS] Paired encoder comparisons: "
        "12/12"
    )

    full_training_index = (
        load_full_training_runs()
    )

    full_training_comparisons = (
        compare_full_training(
            all_runs,
            full_training_index,
        )
    )

    print(
        "[PASS] Linear probing versus full "
        "training comparisons: 12/12"
    )

    label_efficiency = (
        compare_label_efficiency(
            all_runs
        )
    )

    print(
        "[PASS] Reduced-label comparisons: 9/9"
    )

    total_training_seconds = sum(
        row["training_seconds"]
        for row in all_runs
    )

    total_checkpoint_verification_seconds = sum(
        row["checkpoint_verification_seconds"]
        for row in all_runs
    )

    total_integrity_verification_seconds = sum(
        row[
            "encoder_integrity_verification_seconds"
        ]
        for row in all_runs
    )

    total_completed_epochs = sum(
        row["epochs_completed"]
        for row in all_runs
    )

    require(
        total_completed_epochs
        == encoder_integrity_checks,
        "Total encoder integrity check mismatch.",
    )

    parameter_reduction = 100 * (
        1
        - EXPECTED_TRAINABLE_PARAMETERS
        / EXPECTED_TOTAL_PARAMETERS
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_csv(
        all_runs,
        OUTPUT_DIR
        / "all_linear_probe_runs.csv",
    )

    save_json(
        all_runs,
        OUTPUT_DIR
        / "all_linear_probe_runs.json",
    )

    save_csv(
        aggregated,
        OUTPUT_DIR
        / "aggregated_linear_probe_results.csv",
    )

    save_json(
        aggregated,
        OUTPUT_DIR
        / "aggregated_linear_probe_results.json",
    )

    save_csv(
        encoder_comparisons,
        OUTPUT_DIR
        / "encoder_comparison.csv",
    )

    save_csv(
        full_training_comparisons,
        OUTPUT_DIR
        / "linear_probe_vs_finetuning.csv",
    )

    save_csv(
        label_efficiency,
        OUTPUT_DIR
        / "label_efficiency_comparison.csv",
    )

    report = {
        "experiment":
            "linear_probe_result_aggregation",
        "validated_linear_probe_runs": 36,
        "validated_full_training_runs": 36,
        "aggregated_configurations": 12,
        "paired_encoder_comparisons": 12,
        "full_training_comparisons": 12,
        "reduced_label_comparisons": 9,
        "recorded_checkpoint_metric_checks":
            checkpoint_metric_checks,
        "recorded_encoder_integrity_checks":
            encoder_integrity_checks,
        "total_completed_epochs":
            total_completed_epochs,
        "initializations":
            INITIALIZATIONS,
        "label_fractions":
            LABEL_FRACTIONS,
        "seeds": SEEDS,
        "standard_deviation":
            "sample_ddof_1",
        "pairing":
            "matching_seed_and_label_fraction",
        "evaluation_split":
            "validation",
        "validation_samples_per_run": 1000,
        "total_parameters":
            EXPECTED_TOTAL_PARAMETERS,
        "trainable_parameters":
            EXPECTED_TRAINABLE_PARAMETERS,
        "frozen_parameters":
            EXPECTED_FROZEN_PARAMETERS,
        "trainable_parameter_reduction_percent":
            parameter_reduction,
        "total_linear_probe_training_seconds":
            total_training_seconds,
        "total_checkpoint_verification_seconds":
            total_checkpoint_verification_seconds,
        "total_encoder_integrity_verification_seconds":
            total_integrity_verification_seconds,
        "simclr_pretraining_seed": 42,
        "simclr_encoder_epoch": 50,
        "simclr_source_checkpoint_sha256":
            simclr_source_hash,
        "simclr_source_checkpoint_hash_verified":
            True,
        "fixed_dataset_partitions":
            True,
        "dataset_partitions_reaudited":
            False,
        "pretraining_cost_included":
            False,
        "pilot_experiments_included":
            False,
        "checkpoint_reloaded_by_aggregation":
            False,
        "model_retraining": False,
        "model_reevaluation": False,
        "test_evaluated": False,
        "supplementary": True,
        "comparison_limitations": [
            "Results are based on validation "
            "rather than official test evaluation.",
            "Only three downstream seeds are used.",
            "SimCLR uses one fixed pretrained encoder.",
            "Random encoder initialization varies "
            "across downstream seeds.",
            "Full training and linear probing use "
            "different optimization scopes.",
            "Learning rates differ between linear "
            "probing and pretrained full fine-tuning.",
            "Training times include protocol-specific "
            "logging and verification overhead.",
            "External and local pretraining costs "
            "are excluded from downstream timing.",
            "Paired differences are descriptive "
            "and do not establish statistical significance.",
        ],
        "aggregation_duration_seconds":
            time.perf_counter() - start_time,
        "status": "completed",
    }

    save_json(
        report,
        OUTPUT_DIR
        / "aggregation_report.json",
    )

    print_aggregated_results(
        aggregated
    )

    print_encoder_comparisons(
        encoder_comparisons
    )

    print_full_training_comparisons(
        full_training_comparisons
    )

    print_label_efficiency(
        label_efficiency
    )

    print("\n" + "=" * 75)
    print("LINEAR PROBING AGGREGATION COMPLETED")
    print("=" * 75)

    print("Validated linear probing runs: 36/36")
    print("Validated full training runs: 36/36")
    print("Aggregated configurations: 12")
    print("Encoder comparisons: 12")
    print("Full training comparisons: 12")
    print("Reduced-label comparisons: 9")

    print(
        "Recorded checkpoint metric checks: "
        f"{checkpoint_metric_checks}/216"
    )

    print(
        "Recorded encoder integrity checks: "
        f"{encoder_integrity_checks}"
    )

    print(
        "Total completed epochs: "
        f"{total_completed_epochs}"
    )

    print(
        "Total linear probing training time: "
        f"{total_training_seconds:.2f}s"
    )

    print(
        "Total checkpoint verification time: "
        f"{total_checkpoint_verification_seconds:.2f}s"
    )

    print(
        "Trainable parameter reduction: "
        f"{parameter_reduction:.4f}%"
    )

    print(
        "SimCLR source checkpoint integrity: PASS"
    )

    print("Standard deviation: Sample (ddof=1)")
    print("Evaluation split: Validation")
    print("Model retraining: No")
    print("Model reevaluation: No")
    print("Official test evaluated: No")
    print("Pilot experiments included: No")

    print(f"Output directory: {OUTPUT_DIR}")
    print("Output files: 8")
    print("Status: COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
