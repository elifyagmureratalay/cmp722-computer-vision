
from pathlib import Path

import csv
import itertools
import json
import math
import statistics

from experiments.run_label_efficiency import (
    is_completed,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_ROOT = (
    PROJECT_ROOT / "results" / "metrics"
)

OUTPUT_DIR = (
    METRICS_ROOT / "label_efficiency"
)

METHODS = {
    "baseline": "Scratch",
    "transfer": "ImageNet",
    "simclr": "SimCLR",
}

PREFIXES = {
    "baseline": "baseline",
    "transfer": "transfer",
    "simclr": "simclr_finetune",
}

INITIALIZATIONS = {
    "baseline": "random",
    "transfer": "IMAGENET1K_V1",
    "simclr": "simclr",
}

FRACTIONS = [10, 25, 50, 100]

SEEDS = [42, 123, 3407]

METRIC_NAMES = [
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
    "loss",
]

AGGREGATE_FIELDS = METRIC_NAMES + [
    "best_epoch",
    "epochs_completed",
    "training_seconds",
    "mean_train_epoch_seconds",
    "mean_train_images_per_second",
]


def load_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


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

    if not rows:

        raise ValueError(
            "Cannot save empty results."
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


def require(condition, message):

    if not condition:
        raise ValueError(message)


def load_run(method, fraction, seed):

    prefix = PREFIXES[method]

    run_name = (
        f"{prefix}_f{fraction}_seed{seed}"
    )

    require(
        is_completed(method, fraction, seed),
        f"Incomplete experiment: {run_name}",
    )

    run_dir = METRICS_ROOT / run_name

    summary = load_json(
        run_dir / "summary.json"
    )

    config = load_json(
        run_dir / "config.json"
    )

    history = load_json(
        run_dir / "history.json"
    )

    metrics = summary[
        "best_validation_metrics"
    ]

    initialization = summary.get(
        "initialization"
    )

    # Preserve the original legacy baseline metadata.
    # Resolve the known missing field only in memory.

    if (
        run_name == "baseline_f100_seed42"
        and "initialization" not in summary
        and summary.get("pretrained") is False
        and config["model"]["pretrained"] is False
    ):

        initialization = "random"

    require(
        initialization == INITIALIZATIONS[method],
        f"Initialization mismatch: {run_name}",
    )

    completed_epochs = summary[
        "epochs_completed"
    ]

    best_epoch = summary["best_epoch"]

    require(
        len(history) == completed_epochs,
        f"History length mismatch: {run_name}",
    )

    require(
        [row["epoch"] for row in history]
        == list(
            range(1, completed_epochs + 1)
        ),
        f"Invalid epoch sequence: {run_name}",
    )

    for item in history:

        require(
            math.isfinite(
                float(item["val_macro_f1"])
            ),
            f"Non-finite history metric: {run_name}",
        )

    best_history = max(
        history,
        key=lambda row: row["val_macro_f1"],
    )

    require(
        best_history["epoch"] == best_epoch,
        f"Best epoch mismatch: {run_name}",
    )

    history_metric_names = {
        "accuracy": "val_accuracy",
        "macro_f1": "val_macro_f1",
        "loss": "val_loss",
    }

    for name in METRIC_NAMES:

        value = float(metrics[name])

        require(
            math.isfinite(value),
            f"Non-finite metric: {run_name}/{name}",
        )

        if name == "loss":

            require(
                value >= 0,
                f"Invalid loss: {run_name}",
            )

        else:

            require(
                0 <= value <= 1,
                f"Invalid metric: {run_name}/{name}",
            )

        if name in history_metric_names:

            history_key = history_metric_names[name]

            require(
                math.isclose(
                    value,
                    float(
                        best_history[history_key]
                    ),
                    rel_tol=0,
                    abs_tol=1e-6,
                ),
                f"History metric mismatch: "
                f"{run_name}/{name}",
            )

    # Validate the fixed downstream protocol.

    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    require(
        data_cfg["image_size"] == 96
        and data_cfg["num_classes"] == 10
        and data_cfg["batch_size"] == 64
        and data_cfg["num_workers"] == 0
        and model_cfg["architecture"] == "resnet18"
        and model_cfg["pretrained"]
        is (method == "transfer")
        and train_cfg["optimizer"] == "adamw"
        and train_cfg["loss"] == "cross_entropy"
        and train_cfg["scheduler"] == "cosine_annealing"
        and train_cfg["selection_metric"] == "macro_f1"
        and train_cfg["weight_decay"] == 0.0001
        and train_cfg["min_learning_rate"] == 0.000001
        and train_cfg["early_stopping_patience"] == 10,
        f"Protocol mismatch: {run_name}",
    )

    require(
        summary["parameters"]["total"] == 11181642
        and summary["parameters"]["trainable"]
        == 11181642,
        f"Parameter count mismatch: {run_name}",
    )

    require(
        summary["device"] == "mps",
        f"Unexpected training device: {run_name}",
    )

    require(
        summary["test_evaluated"] is False,
        f"Unexpected test evaluation: {run_name}",
    )

    # Preserve the raw early-stopping flag.
    # Normalize the known legacy reporting issue
    # without modifying the original summary.

    early_stopping_raw = summary["early_stopping"]

    stopped_before_budget = (
        completed_epochs
        < summary["epochs_requested"]
    )

    legacy_early_stopping_flag = (
        run_name == "baseline_f100_seed42"
        and early_stopping_raw is True
        and completed_epochs == 50
    )

    require(
        early_stopping_raw == stopped_before_budget
        or legacy_early_stopping_flag,
        f"Early stopping metadata mismatch: {run_name}",
    )

    if stopped_before_budget:

        require(
            completed_epochs - best_epoch
            == train_cfg["early_stopping_patience"],
            f"Early stopping patience mismatch: {run_name}",
        )

    row = {
        "run_name": run_name,
        "method": METHODS[method],
        "method_id": method,
        "initialization": initialization,
        "seed": seed,
        "label_fraction": fraction,
        "training_samples": summary["training_samples"],
        "validation_samples": summary["validation_samples"],
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "macro_precision": float(metrics["macro_precision"]),
        "macro_recall": float(metrics["macro_recall"]),
        "weighted_f1": float(metrics["weighted_f1"]),
        "loss": float(metrics["loss"]),
        "best_epoch": best_epoch,
        "epochs_completed": completed_epochs,
        "epochs_requested": summary["epochs_requested"],
        "early_stopping_raw": early_stopping_raw,
        "early_stopping": stopped_before_budget,
        "legacy_early_stopping_flag":
            legacy_early_stopping_flag,
        "training_seconds":
            float(summary["total_training_seconds"]),
        "mean_train_epoch_seconds":
            float(summary["mean_train_epoch_seconds"]),
        "mean_train_images_per_second":
            float(summary["mean_train_images_per_second"]),
        "parameters": summary["parameters"]["total"],
        "trainable_parameters":
            summary["parameters"]["trainable"],
        "device": summary["device"],
        "learning_rate": train_cfg["learning_rate"],
        "batch_size": data_cfg["batch_size"],
        "test_evaluated": False,
        "status": "completed",
    }

    for field in [
        "training_seconds",
        "mean_train_epoch_seconds",
        "mean_train_images_per_second",
    ]:

        require(
            math.isfinite(row[field])
            and row[field] > 0,
            f"Invalid timing metric: {run_name}/{field}",
        )

    return row


def aggregate_runs(rows):

    aggregated = []

    for method in METHODS:

        for fraction in FRACTIONS:

            group = [
                row
                for row in rows
                if row["method_id"] == method
                and row["label_fraction"] == fraction
            ]

            require(
                len(group) == 3
                and sorted(
                    row["seed"] for row in group
                ) == sorted(SEEDS),
                f"Invalid seed group: {method}/{fraction}",
            )

            result = {
                "method": METHODS[method],
                "method_id": method,
                "label_fraction": fraction,
                "training_samples":
                    group[0]["training_samples"],
                "n_seeds": len(group),
            }

            for field in AGGREGATE_FIELDS:

                values = [
                    float(row[field])
                    for row in group
                ]

                result[f"{field}_mean"] = (
                    statistics.mean(values)
                )

                result[f"{field}_std"] = (
                    statistics.stdev(values)
                )

                result[f"{field}_min"] = min(values)
                result[f"{field}_max"] = max(values)

            result["early_stopping_count"] = sum(
                row["early_stopping"]
                for row in group
            )

            aggregated.append(result)

    return aggregated


def compare_methods(rows):

    comparisons = []

    for fraction in FRACTIONS:

        for method in ["transfer", "simclr"]:

            accuracy_gains = []
            f1_gains = []

            for seed in SEEDS:

                baseline = next(
                    row
                    for row in rows
                    if row["method_id"] == "baseline"
                    and row["label_fraction"] == fraction
                    and row["seed"] == seed
                )

                candidate = next(
                    row
                    for row in rows
                    if row["method_id"] == method
                    and row["label_fraction"] == fraction
                    and row["seed"] == seed
                )

                accuracy_gains.append(
                    (
                        candidate["accuracy"]
                        - baseline["accuracy"]
                    ) * 100
                )

                f1_gains.append(
                    candidate["macro_f1"]
                    - baseline["macro_f1"]
                )

            comparisons.append({
                "method": METHODS[method],
                "reference": "Scratch",
                "label_fraction": fraction,
                "n_seeds": len(SEEDS),
                "accuracy_gain_pp_mean":
                    statistics.mean(accuracy_gains),
                "accuracy_gain_pp_std":
                    statistics.stdev(accuracy_gains),
                "accuracy_gain_pp_min":
                    min(accuracy_gains),
                "accuracy_gain_pp_max":
                    max(accuracy_gains),
                "macro_f1_gain_mean":
                    statistics.mean(f1_gains),
                "macro_f1_gain_std":
                    statistics.stdev(f1_gains),
                "positive_accuracy_gain_count":
                    sum(
                        gain > 0
                        for gain in accuracy_gains
                    ),
            })

    return comparisons


def print_results(aggregated, comparisons):

    print("\n" + "=" * 100)
    print("MULTI-SEED VALIDATION RESULTS")
    print("Mean +/- Sample Standard Deviation (n=3)")
    print("=" * 100)

    print(
        f"{'Method':<12}"
        f"{'Labels':>8}"
        f"{'Accuracy (%)':>24}"
        f"{'Macro F1':>24}"
        f"{'Training (s)':>24}"
    )

    print("-" * 100)

    for row in aggregated:

        accuracy = (
            f"{100 * row['accuracy_mean']:.2f}"
            f" +/- "
            f"{100 * row['accuracy_std']:.2f}"
        )

        f1 = (
            f"{row['macro_f1_mean']:.4f}"
            f" +/- "
            f"{row['macro_f1_std']:.4f}"
        )

        training = (
            f"{row['training_seconds_mean']:.2f}"
            f" +/- "
            f"{row['training_seconds_std']:.2f}"
        )

        print(
            f"{row['method']:<12}"
            f"{str(row['label_fraction']) + '%':>8}"
            f"{accuracy:>24}"
            f"{f1:>24}"
            f"{training:>24}"
        )

    print("\n" + "=" * 100)
    print("PAIRED PERFORMANCE GAINS OVER SCRATCH")
    print("=" * 100)

    for row in comparisons:

        print(
            f"{row['method']:<10} | "
            f"Labels: {row['label_fraction']:>3}% | "
            f"Accuracy gain: "
            f"{row['accuracy_gain_pp_mean']:+.2f}"
            f" +/- "
            f"{row['accuracy_gain_pp_std']:.2f} pp | "
            f"F1 gain: "
            f"{row['macro_f1_gain_mean']:+.6f} | "
            f"Positive gains: "
            f"{row['positive_accuracy_gain_count']}/3"
        )


def main():

    print("=" * 75)
    print("CMP722 - Experiment Result Aggregation")
    print("=" * 75)

    rows = []

    combinations = itertools.product(
        METHODS,
        FRACTIONS,
        SEEDS,
    )

    for method, fraction, seed in combinations:

        row = load_run(
            method,
            fraction,
            seed,
        )

        rows.append(row)

        print(
            f"[PASS] {row['run_name']}"
        )

    require(
        len(rows) == 36,
        "Expected exactly 36 completed runs.",
    )

    require(
        len({
            row["run_name"]
            for row in rows
        }) == 36,
        "Duplicate experiment names detected.",
    )

    aggregated = aggregate_runs(rows)

    require(
        len(aggregated) == 12,
        "Expected exactly 12 configurations.",
    )

    comparisons = compare_methods(rows)

    require(
        len(comparisons) == 8,
        "Expected exactly 8 comparisons.",
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_csv(
        rows,
        OUTPUT_DIR / "all_runs.csv",
    )

    save_json(
        rows,
        OUTPUT_DIR / "all_runs.json",
    )

    save_csv(
        aggregated,
        OUTPUT_DIR / "aggregated_results.csv",
    )

    save_json(
        aggregated,
        OUTPUT_DIR / "aggregated_results.json",
    )

    save_csv(
        comparisons,
        OUTPUT_DIR / "method_comparison.csv",
    )

    total_training_seconds = sum(
        row["training_seconds"]
        for row in rows
    )

    report = {
        "expected_runs": 36,
        "validated_runs": len(rows),
        "aggregated_configurations":
            len(aggregated),
        "paired_comparisons":
            len(comparisons),
        "seeds": SEEDS,
        "label_fractions": FRACTIONS,
        "methods": list(METHODS.values()),
        "standard_deviation": "sample",
        "ddof": 1,
        "split": "validation",
        "total_downstream_training_seconds":
            total_training_seconds,
        "total_downstream_training_minutes":
            total_training_seconds / 60,
        "simclr_pretraining_seed": 42,
        "fixed_dataset_partitions": True,
        "legacy_metadata_handled": [
            row["run_name"]
            for row in rows
            if row["legacy_early_stopping_flag"]
        ],
        "independent_checkpoint_verification":
            "not_performed_by_this_script",
        "test_evaluated": False,
        "status": "completed",
    }

    save_json(
        report,
        OUTPUT_DIR / "aggregation_report.json",
    )

    print_results(
        aggregated,
        comparisons,
    )

    print("\n" + "=" * 75)
    print("Aggregation completed successfully.")
    print(f"Validated experiments: {len(rows)}/36")
    print(
        f"Aggregated configurations: "
        f"{len(aggregated)}/12"
    )
    print(
        f"Paired comparisons: "
        f"{len(comparisons)}/8"
    )
    print(
        f"Total downstream training time: "
        f"{total_training_seconds:.2f}s"
    )
    print(f"Output directory: {OUTPUT_DIR}")
    print("Official test evaluated: No")
    print("=" * 75)


if __name__ == "__main__":
    main()
