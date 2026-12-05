
from pathlib import Path
import csv
import itertools
import json
import math
import statistics

import numpy as np

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

from src.evaluation.metrics import (
    calculate_classification_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_ROOT = PROJECT_ROOT / "results" / "metrics"

TEST_DIR = METRICS_ROOT / "official_test"
VALIDATION_DIR = METRICS_ROOT / "label_efficiency"
OUTPUT_DIR = TEST_DIR / "aggregated"

METHODS = {
    "baseline": "Scratch",
    "transfer": "ImageNet",
    "simclr": "SimCLR",
}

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

CLASSIFICATION_METRICS = [
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
]

AGGREGATE_FIELDS = CLASSIFICATION_METRICS + [
    "loss",
    "evaluation_seconds",
    "evaluation_images_per_second",
    "validation_accuracy",
    "validation_macro_f1",
    "test_minus_validation_accuracy_pp",
    "test_minus_validation_macro_f1",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(path)


def save_csv(rows, path):
    require(len(rows) > 0, "Empty result table.")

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


def summarize(values):
    values = [float(value) for value in values]

    require(
        len(values) == 3,
        "Expected exactly three seeds.",
    )

    require(
        all(math.isfinite(value) for value in values),
        "Non-finite statistical values.",
    )

    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
    }


def verify_test_result(
    result,
    validation_row,
    reference_targets,
):
    run_name = result["run_name"]

    require(
        result["status"] == "completed",
        f"Incomplete result: {run_name}",
    )

    require(
        result["test_evaluated"] is True,
        f"Missing test evaluation: {run_name}",
    )

    require(
        result["evaluation_split"] == "official_test",
        f"Invalid test split: {run_name}",
    )

    require(
        result["selection_metric"] == "validation_macro_f1",
        f"Invalid checkpoint selection: {run_name}",
    )

    for field in [
        "run_name",
        "method",
        "method_id",
        "initialization",
        "seed",
        "label_fraction",
        "training_samples",
    ]:
        require(
            result[field] == validation_row[field],
            f"Metadata mismatch: {run_name}/{field}",
        )

    require(
        result["checkpoint_epoch"]
        == validation_row["best_epoch"],
        f"Checkpoint epoch mismatch: {run_name}",
    )

    require(
        result["class_names"] == CLASS_NAMES,
        f"Class ordering mismatch: {run_name}",
    )

    require(
        result["batch_size"] == 64,
        f"Unexpected batch size: {run_name}",
    )

    require(
        math.isclose(
            result["validation_accuracy"],
            validation_row["accuracy"],
            rel_tol=0,
            abs_tol=1e-8,
        )
        and math.isclose(
            result["validation_macro_f1"],
            validation_row["macro_f1"],
            rel_tol=0,
            abs_tol=1e-8,
        ),
        f"Validation metric mismatch: {run_name}",
    )

    run_dir = TEST_DIR / run_name

    individual_result = load_json(
        run_dir / "test_results.json"
    )

    require(
        individual_result == result,
        f"Individual result mismatch: {run_name}",
    )

    prediction_record = load_json(
        run_dir / "predictions.json"
    )

    require(
        prediction_record["run_name"] == run_name,
        f"Prediction metadata mismatch: {run_name}",
    )

    targets = prediction_record["targets"]
    predictions = prediction_record["predictions"]

    require(
        len(targets) == 8000
        and len(predictions) == 8000,
        f"Prediction count mismatch: {run_name}",
    )

    require(
        all(
            type(value) is int and 0 <= value < 10
            for value in targets + predictions
        ),
        f"Invalid class IDs: {run_name}",
    )

    require(
        all(
            targets.count(class_id) == 800
            for class_id in range(10)
        ),
        f"Invalid class distribution: {run_name}",
    )

    if reference_targets is not None:
        require(
            targets == reference_targets,
            f"Target ordering mismatch: {run_name}",
        )

    calculated_metrics = (
        calculate_classification_metrics(
            targets,
            predictions,
            num_classes=10,
        )
    )

    saved_metrics = result["test_metrics"]

    require(
        saved_metrics["num_samples"] == 8000,
        f"Invalid test sample count: {run_name}",
    )

    for metric in CLASSIFICATION_METRICS:
        require(
            math.isclose(
                calculated_metrics[metric],
                saved_metrics[metric],
                rel_tol=0,
                abs_tol=1e-8,
            ),
            f"Metric mismatch: {run_name}/{metric}",
        )

    for metric in [
        "loss",
        "evaluation_seconds",
        "evaluation_images_per_second",
    ]:
        require(
            math.isfinite(saved_metrics[metric])
            and saved_metrics[metric] >= 0,
            f"Invalid metric: {run_name}/{metric}",
        )

    require(
        saved_metrics["evaluation_seconds"] > 0,
        f"Invalid evaluation time: {run_name}",
    )

    require(
        math.isclose(
            8000 / saved_metrics["evaluation_seconds"],
            saved_metrics["evaluation_images_per_second"],
            rel_tol=1e-8,
        ),
        f"Throughput mismatch: {run_name}",
    )

    calculated_matrix = confusion_matrix(
        targets,
        predictions,
        labels=list(range(10)),
    )

    require(
        calculated_matrix.tolist()
        == result["confusion_matrix"],
        f"Confusion matrix mismatch: {run_name}",
    )

    require(
        calculated_matrix.sum() == 8000,
        f"Invalid confusion matrix: {run_name}",
    )

    calculated_report = classification_report(
        targets,
        predictions,
        labels=list(range(10)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    for class_name in CLASS_NAMES:
        for metric in [
            "precision",
            "recall",
            "f1-score",
            "support",
        ]:
            require(
                math.isclose(
                    calculated_report[class_name][metric],
                    result["classification_report"]
                    [class_name][metric],
                    rel_tol=0,
                    abs_tol=1e-8,
                ),
                f"Per-class mismatch: "
                f"{run_name}/{class_name}/{metric}",
            )

    row = {
        "run_name": run_name,
        "method": result["method"],
        "method_id": result["method_id"],
        "initialization": result["initialization"],
        "seed": result["seed"],
        "label_fraction": result["label_fraction"],
        "training_samples": result["training_samples"],
        "test_samples": 8000,
        "checkpoint_epoch": result["checkpoint_epoch"],
    }

    for metric in CLASSIFICATION_METRICS + [
        "loss",
        "evaluation_seconds",
        "evaluation_images_per_second",
    ]:
        row[metric] = float(saved_metrics[metric])

    row.update({
        "validation_accuracy":
            validation_row["accuracy"],
        "validation_macro_f1":
            validation_row["macro_f1"],
        "test_minus_validation_accuracy_pp":
            (
                saved_metrics["accuracy"]
                - validation_row["accuracy"]
            ) * 100,
        "test_minus_validation_macro_f1":
            (
                saved_metrics["macro_f1"]
                - validation_row["macro_f1"]
            ),
        "downstream_training_seconds":
            validation_row["training_seconds"],
        "test_evaluated": True,
    })

    return row, targets


def aggregate_results(rows):
    aggregated = []

    for method, fraction in itertools.product(
        METHODS, FRACTIONS
    ):
        group = [
            row for row in rows
            if row["method_id"] == method
            and row["label_fraction"] == fraction
        ]

        require(
            sorted(row["seed"] for row in group)
            == sorted(SEEDS),
            f"Invalid seed group: {method}/{fraction}",
        )

        result = {
            "method": METHODS[method],
            "method_id": method,
            "label_fraction": fraction,
            "training_samples":
                group[0]["training_samples"],
            "test_samples_per_seed": 8000,
            "n_seeds": 3,
        }

        for field in AGGREGATE_FIELDS:
            stats = summarize([
                row[field] for row in group
            ])

            for key, value in stats.items():
                result[f"{field}_{key}"] = value

        aggregated.append(result)

    return aggregated


def paired_comparisons(rows):
    indexed = {
        (
            row["method_id"],
            row["label_fraction"],
            row["seed"],
        ): row
        for row in rows
    }

    comparisons = []

    for fraction in FRACTIONS:
        for method in ["transfer", "simclr"]:

            accuracy_gains = []
            f1_gains = []

            for seed in SEEDS:
                baseline = indexed[
                    ("baseline", fraction, seed)
                ]

                candidate = indexed[
                    (method, fraction, seed)
                ]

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

            acc_stats = summarize(accuracy_gains)
            f1_stats = summarize(f1_gains)

            comparisons.append({
                "method": METHODS[method],
                "reference": "Scratch",
                "label_fraction": fraction,
                "n_seeds": 3,
                "accuracy_gain_pp_mean":
                    acc_stats["mean"],
                "accuracy_gain_pp_std":
                    acc_stats["std"],
                "accuracy_gain_pp_min":
                    acc_stats["min"],
                "accuracy_gain_pp_max":
                    acc_stats["max"],
                "macro_f1_gain_mean":
                    f1_stats["mean"],
                "macro_f1_gain_std":
                    f1_stats["std"],
                "positive_accuracy_gain_count":
                    sum(gain > 0 for gain in accuracy_gains),
            })

    return comparisons


def aggregate_per_class(results):
    rows = []

    for method, fraction in itertools.product(
        METHODS, FRACTIONS
    ):
        group = [
            result for result in results
            if result["method_id"] == method
            and result["label_fraction"] == fraction
        ]

        for class_name in CLASS_NAMES:
            row = {
                "method": METHODS[method],
                "method_id": method,
                "label_fraction": fraction,
                "class_name": class_name,
                "n_seeds": 3,
                "support_per_seed": 800,
            }

            for metric in [
                "precision",
                "recall",
                "f1-score",
            ]:
                values = [
                    result["classification_report"]
                    [class_name][metric]
                    for result in group
                ]

                stats = summarize(values)
                field = metric.replace("-", "_")

                row[f"{field}_mean"] = stats["mean"]
                row[f"{field}_std"] = stats["std"]

            rows.append(row)

    return rows


def aggregate_confusion_matrices(results):
    matrices = []

    for method, fraction in itertools.product(
        METHODS, FRACTIONS
    ):
        group = [
            result for result in results
            if result["method_id"] == method
            and result["label_fraction"] == fraction
        ]

        stacked = np.array([
            result["confusion_matrix"]
            for result in group
        ])

        summed = stacked.sum(axis=0)

        require(
            stacked.shape == (3, 10, 10)
            and summed.sum() == 24000,
            f"Invalid confusion matrix: {method}/{fraction}",
        )

        require(
            np.all(summed.sum(axis=1) == 2400),
            f"Invalid class support: {method}/{fraction}",
        )

        normalized = (
            summed / summed.sum(axis=1, keepdims=True)
        )

        matrices.append({
            "method": METHODS[method],
            "method_id": method,
            "label_fraction": fraction,
            "n_seeds": 3,
            "class_names": CLASS_NAMES,
            "unique_test_images": 8000,
            "total_predictions": 24000,
            "summed_confusion_matrix":
                summed.tolist(),
            "mean_confusion_matrix":
                stacked.mean(axis=0).tolist(),
            "row_normalized_confusion_matrix":
                normalized.tolist(),
        })

    return matrices


def compare_reduced_labels(rows):
    indexed = {
        (
            row["method_id"],
            row["label_fraction"],
            row["seed"],
        ): row
        for row in rows
    }

    comparisons = []

    for method, fraction in itertools.product(
        ["transfer", "simclr"], FRACTIONS
    ):
        gains = []

        for seed in SEEDS:
            baseline = indexed[
                ("baseline", 100, seed)
            ]

            candidate = indexed[
                (method, fraction, seed)
            ]

            gains.append(
                (
                    candidate["accuracy"]
                    - baseline["accuracy"]
                ) * 100
            )

        stats = summarize(gains)

        comparisons.append({
            "method": METHODS[method],
            "label_fraction": fraction,
            "reference": "Scratch 100%",
            "n_seeds": 3,
            "accuracy_gain_pp_mean": stats["mean"],
            "accuracy_gain_pp_std": stats["std"],
            "positive_gain_count":
                sum(gain > 0 for gain in gains),
        })

    return comparisons


def print_results(aggregated, comparisons, reduced_label):

    print("\n" + "=" * 110)
    print("OFFICIAL TEST RESULTS")
    print("Mean +/- Sample Standard Deviation (n=3)")
    print("=" * 110)

    print(
        f"{'Method':<12}"
        f"{'Labels':>8}"
        f"{'Accuracy (%)':>24}"
        f"{'Macro F1':>24}"
        f"{'Test-Val Gap (pp)':>24}"
    )

    print("-" * 110)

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

        gap = (
            f"{row['test_minus_validation_accuracy_pp_mean']:+.2f}"
            f" +/- "
            f"{row['test_minus_validation_accuracy_pp_std']:.2f}"
        )

        print(
            f"{row['method']:<12}"
            f"{str(row['label_fraction']) + '%':>8}"
            f"{accuracy:>24}"
            f"{f1:>24}"
            f"{gap:>24}"
        )

    print("\n" + "=" * 100)
    print("PAIRED TEST PERFORMANCE GAINS OVER SCRATCH")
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

    print("\n" + "=" * 100)
    print("REDUCED-LABEL PERFORMANCE VS. FULL-DATA SCRATCH")
    print("=" * 100)

    for row in reduced_label:
        print(
            f"{row['method']:<10} | "
            f"Labels: {row['label_fraction']:>3}% | "
            f"Gain: "
            f"{row['accuracy_gain_pp_mean']:+.2f}"
            f" +/- "
            f"{row['accuracy_gain_pp_std']:.2f} pp | "
            f"Positive gains: "
            f"{row['positive_gain_count']}/3"
        )


def main():

    print("=" * 75)
    print("CMP722 - Official Test Result Aggregation")
    print("=" * 75)

    evaluation_report = load_json(
        TEST_DIR / "test_evaluation_report.json"
    )

    require(
        evaluation_report["status"] == "completed"
        and evaluation_report["expected_models"] == 36
        and evaluation_report["evaluated_models"] == 36
        and evaluation_report["test_evaluated"] is True
        and evaluation_report["model_retraining"] is False
        and evaluation_report["checkpoint_modification"]
        is False
        and evaluation_report["test_samples_per_model"]
        == 8000
        and evaluation_report["total_image_evaluations"]
        == 288000,
        "Incomplete or invalid test evaluation.",
    )

    results = load_json(
        TEST_DIR / "all_test_results.json"
    )

    validation_rows = load_json(
        VALIDATION_DIR / "all_runs.json"
    )

    require(
        len(results) == 36
        and len(validation_rows) == 36,
        "Expected 36 test and validation records.",
    )

    expected_combinations = set(
        itertools.product(METHODS, FRACTIONS, SEEDS)
    )

    actual_combinations = {
        (
            result["method_id"],
            result["label_fraction"],
            result["seed"],
        )
        for result in results
    }

    require(
        actual_combinations == expected_combinations,
        "Test experiment matrix mismatch.",
    )

    validation_index = {
        row["run_name"]: row
        for row in validation_rows
    }

    require(
        len(validation_index) == 36,
        "Duplicate validation records.",
    )

    require(
        {result["run_name"] for result in results}
        == set(validation_index),
        "Test-validation run names mismatch.",
    )

    rows = []
    reference_targets = None

    for index, result in enumerate(results, start=1):

        row, targets = verify_test_result(
            result,
            validation_index[result["run_name"]],
            reference_targets,
        )

        if reference_targets is None:
            reference_targets = targets

        rows.append(row)

        print(
            f"[{index:02d}/36] PASS | "
            f"{row['run_name']}"
        )

    aggregated = aggregate_results(rows)
    comparisons = paired_comparisons(rows)
    per_class = aggregate_per_class(results)
    matrices = aggregate_confusion_matrices(results)
    reduced_label = compare_reduced_labels(rows)

    require(
        len(aggregated) == 12,
        "Expected 12 aggregated configurations.",
    )

    require(
        len(comparisons) == 8,
        "Expected eight paired comparisons.",
    )

    require(
        len(reduced_label) == 8,
        "Expected eight reduced-label comparisons.",
    )

    require(
        len(per_class) == 120,
        "Expected 120 per-class records.",
    )

    require(
        len(matrices) == 12,
        "Expected 12 aggregated confusion matrices.",
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_csv(
        rows,
        OUTPUT_DIR / "all_test_runs.csv",
    )

    save_json(
        rows,
        OUTPUT_DIR / "all_test_runs.json",
    )

    save_csv(
        aggregated,
        OUTPUT_DIR / "aggregated_test_results.csv",
    )

    save_json(
        aggregated,
        OUTPUT_DIR / "aggregated_test_results.json",
    )

    save_csv(
        comparisons,
        OUTPUT_DIR / "test_method_comparison.csv",
    )

    save_csv(
        per_class,
        OUTPUT_DIR / "per_class_results.csv",
    )

    save_json(
        matrices,
        OUTPUT_DIR / "aggregated_confusion_matrices.json",
    )

    save_csv(
        reduced_label,
        OUTPUT_DIR / "reduced_label_comparison.csv",
    )

    report = {
        "validated_test_runs": 36,
        "aggregated_configurations": 12,
        "paired_comparisons": 8,
        "reduced_label_comparisons": 8,
        "per_class_records": 120,
        "aggregated_confusion_matrices": 12,
        "unique_test_images": 8000,
        "total_saved_predictions": 288000,
        "prediction_metric_checks": 180,
        "confusion_matrix_checks": 36,
        "per_class_metric_checks": 1440,
        "test_target_order_consistency": True,
        "standard_deviation": "sample",
        "ddof": 1,
        "seeds": SEEDS,
        "label_fractions": FRACTIONS,
        "evaluation_split": "official_test",
        "gap_definition": "test_minus_validation",
        "model_retraining": False,
        "model_reevaluation": False,
        "loss_recomputed_from_predictions": False,
        "test_evaluated": True,
        "status": "completed",
    }

    save_json(
        report,
        OUTPUT_DIR / "test_aggregation_report.json",
    )

    print_results(
        aggregated,
        comparisons,
        reduced_label,
    )

    print("\n" + "=" * 75)
    print("Test aggregation completed successfully.")
    print("Validated test runs: 36/36")
    print("Aggregated configurations: 12/12")
    print("Prediction metric checks: 180/180")
    print("Confusion matrix checks: 36/36")
    print("Per-class metric checks: 1440/1440")
    print("Per-class records: 120")
    print("Aggregated confusion matrices: 12")
    print("Model retraining: No")
    print("Model reevaluation: No")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 75)


if __name__ == "__main__":
    main()
