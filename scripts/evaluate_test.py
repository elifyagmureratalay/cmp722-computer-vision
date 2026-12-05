
from pathlib import Path

import gc
import json
import math
import time

import torch
import torch.nn as nn

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
)

from src.data.dataloaders import get_test_dataloader

from src.models.resnet import (
    build_resnet18_classifier,
)

from src.evaluation.metrics import (
    calculate_classification_metrics,
)

from src.utils.device import (
    get_device,
    synchronize_device,
)

from src.utils.seed import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

AGGREGATION_DIR = METRICS_DIR / "label_efficiency"

OUTPUT_DIR = METRICS_DIR / "official_test"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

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


def load_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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


def evaluate_model(model, loader, device):

    model.eval()

    criterion = nn.CrossEntropyLoss(
        reduction="sum"
    )

    predictions = []
    targets = []

    total_loss = 0.0
    total_samples = 0

    synchronize_device(device)

    start_time = time.perf_counter()

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            require(
                torch.isfinite(logits).all().item(),
                "Non-finite model predictions.",
            )

            loss = criterion(logits, labels)

            predicted = logits.argmax(dim=1)

            total_loss += loss.item()
            total_samples += labels.size(0)

            predictions.extend(
                predicted.cpu().tolist()
            )

            targets.extend(
                labels.cpu().tolist()
            )

    synchronize_device(device)

    elapsed = time.perf_counter() - start_time

    require(
        total_samples == 8000,
        "Expected exactly 8000 test samples.",
    )

    require(
        len(predictions) == 8000
        and len(targets) == 8000,
        "Prediction count mismatch.",
    )

    require(
        all(
            targets.count(class_id) == 800
            for class_id in range(10)
        ),
        "Unexpected test class distribution.",
    )

    metrics = calculate_classification_metrics(
        targets,
        predictions,
        num_classes=10,
    )

    metrics = {
        key: float(value)
        for key, value in metrics.items()
    }

    metrics["loss"] = (
        total_loss / total_samples
    )

    metrics["num_samples"] = total_samples

    metrics["evaluation_seconds"] = elapsed

    metrics["evaluation_images_per_second"] = (
        total_samples / elapsed
    )

    require(
        all(
            math.isfinite(value)
            for value in metrics.values()
        ),
        "Non-finite evaluation metrics.",
    )

    matrix = confusion_matrix(
        targets,
        predictions,
        labels=list(range(10)),
    )

    require(
        matrix.sum() == 8000,
        "Confusion matrix count mismatch.",
    )

    require(
        math.isclose(
            matrix.trace() / matrix.sum(),
            metrics["accuracy"],
            rel_tol=0,
            abs_tol=1e-8,
        ),
        "Confusion matrix accuracy mismatch.",
    )

    per_class = classification_report(
        targets,
        predictions,
        labels=list(range(10)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    return {
        "metrics": metrics,
        "class_names": CLASS_NAMES,
        "confusion_matrix": matrix.tolist(),
        "classification_report": per_class,
        "predictions": predictions,
        "targets": targets,
    }


def evaluate_checkpoint(
    row,
    test_loader,
    device,
):

    run_name = row["run_name"]

    checkpoint_path = (
        CHECKPOINT_DIR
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

    config = checkpoint["config"]

    require(
        config["experiment"]["seed"] == row["seed"],
        f"Seed mismatch: {run_name}",
    )

    require(
        config["data"]["label_fraction"]
        == row["label_fraction"],
        f"Label fraction mismatch: {run_name}",
    )

    require(
        config["experiment"]["pilot"] is False,
        f"Unexpected pilot checkpoint: {run_name}",
    )

    require(
        config["model"]["architecture"] == "resnet18",
        f"Architecture mismatch: {run_name}",
    )

    set_seed(row["seed"])

    # Restore the complete trained classifier.
    # Do not download or initialize pretrained weights.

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
            f"Invalid parameter: {run_name}/{name}",
        )

    model.requires_grad_(False)

    model = model.to(device)

    model.eval()

    result = evaluate_model(
        model,
        test_loader,
        device,
    )

    report = {
        "run_name": run_name,
        "method": row["method"],
        "method_id": row["method_id"],
        "initialization": row["initialization"],
        "seed": row["seed"],
        "label_fraction": row["label_fraction"],
        "training_samples": row["training_samples"],
        "checkpoint_epoch": checkpoint["epoch"],
        "selection_metric": "validation_macro_f1",
        "evaluation_split": "official_test",
        "device": str(device),
        "batch_size": 64,
        "validation_accuracy": row["accuracy"],
        "validation_macro_f1": row["macro_f1"],
        "test_metrics": result["metrics"],
        "class_names": result["class_names"],
        "confusion_matrix": result["confusion_matrix"],
        "classification_report":
            result["classification_report"],
        "test_evaluated": True,
        "status": "completed",
    }

    run_output_dir = OUTPUT_DIR / run_name

    save_json(
        report,
        run_output_dir / "test_results.json",
    )

    save_json(
        {
            "run_name": run_name,
            "targets": result["targets"],
            "predictions": result["predictions"],
        },
        run_output_dir / "predictions.json",
    )

    synchronize_device(device)

    del model
    del checkpoint

    gc.collect()

    if device.type == "mps":
        torch.mps.empty_cache()

    elif device.type == "cuda":
        torch.cuda.empty_cache()

    return report


def main():

    print("=" * 75)
    print("CMP722 - Official Test Evaluation")
    print("=" * 75)

    aggregation_report = load_json(
        AGGREGATION_DIR / "aggregation_report.json"
    )

    verification_report = load_json(
        AGGREGATION_DIR
        / "checkpoint_verification_report.json"
    )

    rows = load_json(
        AGGREGATION_DIR / "all_runs.json"
    )

    require(
        aggregation_report["status"] == "completed"
        and aggregation_report["validated_runs"] == 36,
        "Experiment aggregation is incomplete.",
    )

    require(
        verification_report["status"] == "passed"
        and verification_report["passed_checkpoints"] == 36
        and verification_report["failed_checkpoints"] == 0,
        "Checkpoint verification is incomplete.",
    )

    require(
        len(rows) == 36,
        "Expected exactly 36 experiments.",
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

    verified_names = {
        result["run_name"]
        for result in verification_report["results"]
        if result["status"] == "passed"
    }

    require(
        verified_names == {
            row["run_name"] for row in rows
        },
        "Verified checkpoint names mismatch.",
    )

    # Prevent accidental replacement of test results.

    require(
        not OUTPUT_DIR.exists(),
        "Official test output directory already exists. "
        "Inspect existing results before running again.",
    )

    device = get_device()

    test_loader = get_test_dataloader(
        batch_size=64,
        num_workers=0,
    )

    require(
        len(test_loader.dataset) == 8000,
        "Unexpected official test dataset size.",
    )

    require(
        test_loader.drop_last is False,
        "Test loader must retain all samples.",
    )

    require(
        isinstance(
            test_loader.sampler,
            torch.utils.data.SequentialSampler,
        ),
        "Test loader must use sequential sampling.",
    )

    dataset_classes = getattr(
        test_loader.dataset,
        "classes",
        None,
    )

    if dataset_classes is not None:

        require(
            list(dataset_classes) == CLASS_NAMES,
            "Unexpected STL-10 class ordering.",
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    print(f"Device: {device}")
    print("Evaluation split: Official STL-10 test")
    print("Test images: 8000")
    print("Models: 36")
    print("Training: Disabled")
    print("Checkpoint selection: Frozen")
    print("-" * 75)

    reports = []

    start_time = time.perf_counter()

    for index, row in enumerate(rows, start=1):

        report = evaluate_checkpoint(
            row,
            test_loader,
            device,
        )

        reports.append(report)

        metrics = report["test_metrics"]

        print(
            f"[{index:02d}/36] PASS | "
            f"{row['run_name']:<35} | "
            f"Acc: {metrics['accuracy']:.6f} | "
            f"F1: {metrics['macro_f1']:.6f} | "
            f"Time: {metrics['evaluation_seconds']:.2f}s"
        )

    elapsed = time.perf_counter() - start_time

    require(
        len(reports) == 36,
        "Incomplete test evaluation.",
    )

    save_json(
        reports,
        OUTPUT_DIR / "all_test_results.json",
    )

    final_report = {
        "expected_models": 36,
        "evaluated_models": len(reports),
        "test_samples_per_model": 8000,
        "total_image_evaluations": 288000,
        "evaluation_split": "official_test",
        "seeds": [42, 123, 3407],
        "label_fractions": [10, 25, 50, 100],
        "selection_metric": "validation_macro_f1",
        "model_retraining": False,
        "checkpoint_modification": False,
        "device": str(device),
        "duration_seconds": elapsed,
        "test_evaluated": True,
        "status": "completed",
    }

    save_json(
        final_report,
        OUTPUT_DIR / "test_evaluation_report.json",
    )

    print("\n" + "=" * 75)
    print("Official Test Evaluation Summary")
    print("=" * 75)
    print("Evaluated models: 36/36")
    print("Test samples per model: 8000")
    print("Total image evaluations: 288000")
    print(f"Evaluation time: {elapsed:.2f}s")
    print("Model retraining: No")
    print("Official test evaluated: Yes")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 75)


if __name__ == "__main__":
    main()
