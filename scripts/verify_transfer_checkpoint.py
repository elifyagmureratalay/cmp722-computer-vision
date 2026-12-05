
from pathlib import Path
import json
import math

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

from src.utils.checkpoint import load_checkpoint
from src.utils.device import get_device
from src.utils.seed import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUN_NAME = "transfer_f100_seed42"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / RUN_NAME
    / "best.pt"
)

SUMMARY_PATH = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / RUN_NAME
    / "summary.json"
)


def main():

    print("=" * 65)
    print("CMP722 - ImageNet Checkpoint Verification")
    print("=" * 65)

    set_seed(42)

    device = get_device()

    with SUMMARY_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        summary = json.load(file)

    model = build_resnet18_classifier(
        num_classes=10,
        pretrained=False,
    )

    checkpoint = load_checkpoint(
        path=CHECKPOINT_PATH,
        model=model,
        device="cpu",
    )

    model = model.to(device)

    # Verify checkpoint identity.
    assert checkpoint["epoch"] == summary["best_epoch"]
    assert checkpoint["epoch"] == 17

    assert (
        checkpoint["config"]["model"]["pretrained"]
        is True
    )

    assert (
        checkpoint["config"]["experiment"]["method"]
        == "imagenet_finetuning"
    )

    # Verify early stopping metadata.
    assert summary["early_stopping"] is True
    assert summary["epochs_completed"] == 27

    assert (
        summary["epochs_completed"]
        - summary["best_epoch"]
        == checkpoint["config"]["training"][
            "early_stopping_patience"
        ]
    )

    print("Initialization metadata: PASS")
    print("Early stopping verification: PASS")

    train_loader, val_loader = (
        get_supervised_dataloaders(
            label_fraction=100,
            batch_size=64,
            seed=42,
            num_workers=0,
        )
    )

    del train_loader

    metrics = validate_one_epoch(
        model=model,
        dataloader=val_loader,
        criterion=nn.CrossEntropyLoss(),
        device=device,
        epoch=checkpoint["epoch"],
    )

    expected = checkpoint["metrics"]

    comparisons = {}

    print(f"\nCheckpoint epoch: {checkpoint['epoch']}")
    print(f"Completed epochs: {summary['epochs_completed']}")
    print(f"Early stopping: {summary['early_stopping']}")

    print()

    for metric in [
        "loss",
        "accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
    ]:

        actual_value = metrics[metric]
        expected_value = expected[metric]

        tolerance = (
            1e-4 if metric == "loss" else 1e-6
        )

        passed = math.isclose(
            actual_value,
            expected_value,
            rel_tol=0.0,
            abs_tol=tolerance,
        )

        summary_matches = math.isclose(
            expected_value,
            summary["best_validation_metrics"][metric],
            rel_tol=0.0,
            abs_tol=tolerance,
        )

        passed = passed and summary_matches

        comparisons[metric] = {
            "expected": expected_value,
            "actual": actual_value,
            "summary_matches_checkpoint": summary_matches,
            "passed": passed,
        }

        status = "PASS" if passed else "FAIL"

        print(
            f"{metric:16s} | "
            f"Expected: {expected_value:.6f} | "
            f"Actual: {actual_value:.6f} | "
            f"{status}"
        )

    all_passed = all(
        item["passed"]
        for item in comparisons.values()
    )

    report = {
        "experiment": RUN_NAME,
        "method": "imagenet_finetuning",
        "initialization": "IMAGENET1K_V1",
        "checkpoint_epoch": checkpoint["epoch"],
        "epochs_completed": summary["epochs_completed"],
        "early_stopping": summary["early_stopping"],
        "early_stopping_verified": True,
        "device": str(device),
        "comparisons": comparisons,
        "test_evaluated": False,
        "status": (
            "passed" if all_passed else "failed"
        ),
    }

    output_path = (
        SUMMARY_PATH.parent
        / "checkpoint_verification.json"
    )

    with output_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    assert all_passed, (
        "Reloaded checkpoint metrics do not match."
    )

    print("\nImageNet checkpoint verification: PASSED")
    print(f"Report saved to: {output_path}")
    print("Official test evaluated: No")
    print("=" * 65)


if __name__ == "__main__":
    main()
