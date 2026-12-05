
from pathlib import Path

import gc
import json
import math
import time

import torch
import torch.nn as nn

from src.data.dataloaders import (
    get_supervised_dataloaders,
)

from src.models.resnet import (
    build_resnet18_classifier,
    count_parameters,
)

from src.training.supervised import (
    validate_one_epoch,
)

from src.utils.device import (
    get_device,
    synchronize_device,
)

from src.utils.seed import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_ROOT = PROJECT_ROOT / "results" / "metrics"

AGGREGATION_DIR = (
    METRICS_ROOT / "label_efficiency"
)

CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints"

METRIC_NAMES = [
    "loss",
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
]


def load_json(path):

    with path.open(
        "r", encoding="utf-8"
    ) as file:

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


def require(condition, message):

    if not condition:
        raise ValueError(message)


def verify_checkpoint(row, device, val_loader):

    run_name = row["run_name"]

    summary = load_json(
        METRICS_ROOT
        / run_name
        / "summary.json"
    )

    saved_config = load_json(
        METRICS_ROOT
        / run_name
        / "config.json"
    )

    checkpoint_path = (
        CHECKPOINT_ROOT
        / run_name
        / "best.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    require(
        checkpoint["epoch"] == row["best_epoch"],
        f"Checkpoint epoch mismatch: {run_name}",
    )

    require(
        checkpoint["epoch"] == summary["best_epoch"],
        f"Summary epoch mismatch: {run_name}",
    )

    config = checkpoint["config"]

    require(
        config == saved_config,
        f"Checkpoint configuration mismatch: {run_name}",
    )

    require(
        config["experiment"]["seed"] == row["seed"],
        f"Seed mismatch: {run_name}",
    )

    require(
        config["experiment"]["pilot"] is False,
        f"Unexpected pilot checkpoint: {run_name}",
    )

    require(
        config["experiment"]["method"]
        == summary["method"],
        f"Method mismatch: {run_name}",
    )

    require(
        config["data"]["label_fraction"]
        == row["label_fraction"],
        f"Label fraction mismatch: {run_name}",
    )

    require(
        config["model"]["architecture"] == "resnet18",
        f"Architecture mismatch: {run_name}",
    )

    if row["method_id"] == "simclr":

        require(
            config["model"]["encoder_checkpoint_epoch"]
            == 50,
            f"SSL encoder epoch mismatch: {run_name}",
        )

        require(
            config["model"]["encoder_checkpoint"]
            == (
                "checkpoints/simclr_b256_e50_seed42/"
                "encoder_final.pt"
            ),
            f"SSL checkpoint path mismatch: {run_name}",
        )

    # Restore the complete trained classifier.
    # No external or SSL initialization is required.

    set_seed(row["seed"])

    model = build_resnet18_classifier(
        num_classes=10,
        pretrained=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    for name, tensor in model.state_dict().items():

        require(
            torch.isfinite(tensor).all().item(),
            f"Non-finite model tensor: {run_name}/{name}",
        )

    parameters = count_parameters(model)

    require(
        parameters["total"] == 11181642,
        f"Parameter count mismatch: {run_name}",
    )

    model = model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()

    actual_metrics = validate_one_epoch(
        model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=device,
        epoch=checkpoint["epoch"],
    )

    require(
        actual_metrics["num_samples"] == 1000,
        f"Unexpected validation sample count: {run_name}",
    )

    comparisons = {}

    for name in METRIC_NAMES:

        expected = float(
            checkpoint["metrics"][name]
        )

        summary_value = float(
            summary["best_validation_metrics"][name]
        )

        aggregated_value = float(row[name])

        actual = float(actual_metrics[name])

        tolerance = (
            1e-4 if name == "loss" else 1e-6
        )

        passed = (
            math.isclose(
                expected,
                actual,
                rel_tol=0,
                abs_tol=tolerance,
            )
            and math.isclose(
                expected,
                summary_value,
                rel_tol=0,
                abs_tol=tolerance,
            )
            and math.isclose(
                expected,
                aggregated_value,
                rel_tol=0,
                abs_tol=tolerance,
            )
        )

        comparisons[name] = {
            "expected": expected,
            "actual": actual,
            "summary_value": summary_value,
            "aggregated_value": aggregated_value,
            "absolute_difference": abs(
                expected - actual
            ),
            "tolerance": tolerance,
            "passed": passed,
        }

    passed = all(
        item["passed"]
        for item in comparisons.values()
    )

    report = {
        "run_name": run_name,
        "method": row["method"],
        "seed": row["seed"],
        "label_fraction": row["label_fraction"],
        "checkpoint_epoch": checkpoint["epoch"],
        "parameters": parameters["total"],
        "validation_samples": 1000,
        "device": str(device),
        "comparisons": comparisons,
        "test_evaluated": False,
        "status": (
            "passed" if passed else "failed"
        ),
    }

    # Release resources before the next model.

    synchronize_device(device)

    del model
    del checkpoint
    del criterion

    gc.collect()

    if device.type == "mps":
        torch.mps.empty_cache()

    elif device.type == "cuda":
        torch.cuda.empty_cache()

    return report


def main():

    print("=" * 75)
    print("CMP722 - Independent Checkpoint Verification")
    print("=" * 75)

    rows = load_json(
        AGGREGATION_DIR / "all_runs.json"
    )

    aggregation_report = load_json(
        AGGREGATION_DIR / "aggregation_report.json"
    )

    require(
        aggregation_report["status"] == "completed",
        "Result aggregation is incomplete.",
    )

    require(
        aggregation_report["validated_runs"] == 36,
        "Expected 36 validated experiments.",
    )

    require(
        len(rows) == 36,
        "Expected exactly 36 experiment records.",
    )

    expected_combinations = {
        (method, fraction, seed)
        for method in ["baseline", "transfer", "simclr"]
        for fraction in [10, 25, 50, 100]
        for seed in [42, 123, 3407]
    }

    actual_combinations = {
        (
            row["method_id"],
            row["label_fraction"],
            row["seed"],
        )
        for row in rows
    }

    require(
        actual_combinations == expected_combinations,
        "Experiment matrix mismatch.",
    )

    require(
        len({
            row["run_name"] for row in rows
        }) == 36,
        "Duplicate experiment names.",
    )

    device = get_device()

    print(f"Device: {device}")
    print(f"Checkpoints to verify: {len(rows)}")
    print("Evaluation split: Validation")
    print("Official test evaluation: Disabled")
    print("-" * 75)

    # All experiments share the same validation split
    # and deterministic evaluation transformations.

    train_loader, val_loader = (
        get_supervised_dataloaders(
            label_fraction=100,
            batch_size=64,
            seed=42,
            num_workers=0,
        )
    )

    del train_loader

    require(
        len(val_loader.dataset) == 1000,
        "Unexpected validation dataset size.",
    )

    reports = []

    start_time = time.perf_counter()

    for index, row in enumerate(rows, start=1):

        run_name = row["run_name"]

        try:

            report = verify_checkpoint(
                row,
                device,
                val_loader,
            )

        except Exception as error:

            report = {
                "run_name": run_name,
                "status": "failed",
                "error": str(error),
                "test_evaluated": False,
            }

            gc.collect()

            if device.type == "mps":
                torch.mps.empty_cache()

            elif device.type == "cuda":
                torch.cuda.empty_cache()

        reports.append(report)

        if report["status"] == "passed":

            accuracy = report[
                "comparisons"
            ]["accuracy"]["actual"]

            f1 = report[
                "comparisons"
            ]["macro_f1"]["actual"]

            print(
                f"[{index:02d}/36] PASS | "
                f"{run_name:<35} | "
                f"Acc: {accuracy:.6f} | "
                f"F1: {f1:.6f}"
            )

        else:

            print(
                f"[{index:02d}/36] FAIL | "
                f"{run_name}"
            )

            if "error" in report:
                print(report["error"])

            else:

                for name, comparison in (
                    report["comparisons"].items()
                ):

                    if not comparison["passed"]:

                        print(
                            f"  {name}: "
                            f"expected="
                            f"{comparison['expected']:.8f}, "
                            f"actual="
                            f"{comparison['actual']:.8f}"
                        )

    elapsed = (
        time.perf_counter() - start_time
    )

    passed_count = sum(
        report["status"] == "passed"
        for report in reports
    )

    failed_count = (
        len(reports) - passed_count
    )

    final_report = {
        "expected_checkpoints": 36,
        "processed_checkpoints": len(reports),
        "passed_checkpoints": passed_count,
        "failed_checkpoints": failed_count,
        "evaluation_split": "validation",
        "validation_samples_per_run": 1000,
        "metrics_per_run": METRIC_NAMES,
        "device": str(device),
        "duration_seconds": elapsed,
        "test_evaluated": False,
        "status": (
            "passed"
            if failed_count == 0
            else "failed"
        ),
        "results": reports,
    }

    output_path = (
        AGGREGATION_DIR
        / "checkpoint_verification_report.json"
    )

    save_json(
        final_report,
        output_path,
    )

    print("\n" + "=" * 75)
    print("Checkpoint Verification Summary")
    print("=" * 75)

    print(f"Expected: 36")
    print(f"Processed: {len(reports)}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {failed_count}")

    print(
        f"Verification time: {elapsed:.2f}s"
    )

    print(f"Report: {output_path}")
    print("Official test evaluated: No")
    print("=" * 75)

    if failed_count:

        raise SystemExit(1)


if __name__ == "__main__":
    main()
