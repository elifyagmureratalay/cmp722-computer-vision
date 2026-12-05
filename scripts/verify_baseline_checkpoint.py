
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

RUN_NAME = "baseline_f100_seed42"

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
    print("CMP722 - Baseline Checkpoint Verification")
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

    assert checkpoint["epoch"] == summary["best_epoch"]
    assert checkpoint["epoch"] == 40
    assert not checkpoint["config"]["model"]["pretrained"]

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

        comparisons[metric] = {
            "expected": expected_value,
            "actual": actual_value,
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
        "checkpoint_epoch": checkpoint["epoch"],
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

    print("\nCheckpoint verification: PASSED")
    print(f"Report saved to: {output_path}")
    print("Official test evaluated: No")
    print("=" * 65)


if __name__ == "__main__":
    main()
