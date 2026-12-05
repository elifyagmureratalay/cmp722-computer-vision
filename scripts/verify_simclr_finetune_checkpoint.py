
from pathlib import Path
import json
import math

import torch
import torch.nn as nn

from src.data.dataloaders import (
    get_supervised_dataloaders,
)

from src.models.resnet import (
    build_resnet18_classifier,
)

from src.training.supervised import (
    validate_one_epoch,
)

from src.utils.device import get_device
from src.utils.seed import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUN_NAME = "simclr_finetune_f100_seed42"

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "checkpoints"
    / RUN_NAME
)

METRICS_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / RUN_NAME
)


def main():

    print("=" * 65)
    print("CMP722 - SimCLR Fine-Tuning Checkpoint Verification")
    print("=" * 65)

    set_seed(42)

    device = get_device()

    with (METRICS_DIR / "summary.json").open(
        "r",
        encoding="utf-8",
    ) as file:

        summary = json.load(file)

    checkpoint = torch.load(
        CHECKPOINT_DIR / "best.pt",
        map_location="cpu",
        weights_only=True,
    )

    config = checkpoint["config"]

    # 1. Verify experiment metadata.

    assert summary["method"] == "simclr_finetuning"
    assert summary["initialization"] == "simclr"
    assert summary["pilot"] is False
    assert summary["status"] == "completed"

    assert summary["seed"] == 42
    assert summary["label_fraction"] == 100

    assert summary["training_samples"] == 4000
    assert summary["validation_samples"] == 1000

    assert summary["test_evaluated"] is False

    assert (
        config["experiment"]["method"]
        == "simclr_finetuning"
    )

    assert config["model"]["pretrained"] is False

    assert (
        config["model"]["encoder_checkpoint_epoch"]
        == 50
    )

    assert (
        config["model"]["encoder_checkpoint"]
        == "checkpoints/simclr_b256_e50_seed42/"
           "encoder_final.pt"
    )

    print("Experiment metadata: PASS")
    print("SimCLR initialization metadata: PASS")

    # 2. Verify checkpoint selection.

    assert checkpoint["epoch"] == 44
    assert summary["best_epoch"] == 44
    assert summary["epochs_completed"] == 50
    assert summary["epochs_requested"] == 50
    assert summary["early_stopping"] is False

    with (METRICS_DIR / "history.json").open(
        "r",
        encoding="utf-8",
    ) as file:

        history = json.load(file)

    assert len(history) == 50

    best_history_row = max(
        history,
        key=lambda row: row["val_macro_f1"],
    )

    assert best_history_row["epoch"] == 44

    print("Checkpoint epoch verification: PASS")
    print("Best checkpoint selection: PASS")
    print("Early stopping metadata: PASS")

    # 3. Reconstruct the downstream classifier.
    # The full fine-tuned state is restored directly.
    # Neither ImageNet nor the original SSL encoder
    # needs to be loaded separately.

    model = build_resnet18_classifier(
        num_classes=10,
        pretrained=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    # 4. Load the validation partition.

    train_loader, val_loader = (
        get_supervised_dataloaders(
            label_fraction=100,
            batch_size=64,
            seed=42,
            num_workers=0,
        )
    )

    del train_loader

    assert len(val_loader.dataset) == 1000

    criterion = nn.CrossEntropyLoss()

    actual_metrics = validate_one_epoch(
        model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=device,
        epoch=44,
    )

    expected_metrics = checkpoint["metrics"]

    summary_metrics = summary[
        "best_validation_metrics"
    ]

    metric_names = [
        "loss",
        "accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
    ]

    comparisons = {}

    print()
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Completed epochs: {summary['epochs_completed']}")
    print(f"Early stopping: {summary['early_stopping']}")
    print()

    # 5. Compare reproduced validation metrics.

    for name in metric_names:

        expected = float(
            expected_metrics[name]
        )

        actual = float(
            actual_metrics[name]
        )

        summary_value = float(
            summary_metrics[name]
        )

        tolerance = (
            1e-4
            if name == "loss"
            else 1e-6
        )

        passed = (
            math.isclose(
                expected,
                actual,
                rel_tol=0.0,
                abs_tol=tolerance,
            )
            and math.isclose(
                expected,
                summary_value,
                rel_tol=0.0,
                abs_tol=tolerance,
            )
        )

        comparisons[name] = {
            "expected": expected,
            "actual": actual,
            "absolute_difference": abs(
                expected - actual
            ),
            "tolerance": tolerance,
            "passed": passed,
        }

        status = "PASS" if passed else "FAIL"

        print(
            f"{name:<16} | "
            f"Expected: {expected:.6f} | "
            f"Actual: {actual:.6f} | "
            f"{status}"
        )

    all_passed = all(
        item["passed"]
        for item in comparisons.values()
    )

    report = {
        "experiment": RUN_NAME,
        "method": "simclr_finetuning",
        "initialization": "simclr",
        "encoder_pretraining_epoch": 50,
        "checkpoint_epoch": 44,
        "epochs_completed": 50,
        "early_stopping": False,
        "best_checkpoint_selection_verified": True,
        "device": str(device),
        "validation_samples": 1000,
        "comparisons": comparisons,
        "test_evaluated": False,
        "status": (
            "passed"
            if all_passed
            else "failed"
        ),
    }

    output_path = (
        METRICS_DIR
        / "checkpoint_verification.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    print()

    if not all_passed:

        raise AssertionError(
            "SimCLR fine-tuning checkpoint "
            "verification failed."
        )

    print(
        "SimCLR fine-tuning checkpoint "
        "verification: PASSED"
    )

    print(f"Report saved to: {output_path}")
    print("Official test evaluated: No")
    print("=" * 65)


if __name__ == "__main__":
    main()
