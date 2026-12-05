
from pathlib import Path
import json
import math

import torch

from src.models.simclr import build_simclr_model

from src.models.resnet import (
    build_resnet18_encoder,
    count_parameters,
)

from src.utils.device import get_device
from src.utils.seed import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUN_NAME = "simclr_b256_e50_seed42"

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
    print("CMP722 - SimCLR Checkpoint Verification")
    print("=" * 65)

    set_seed(42)

    device = get_device()

    with (METRICS_DIR / "summary.json").open(
        "r", encoding="utf-8"
    ) as file:

        summary = json.load(file)

    last_checkpoint = torch.load(
        CHECKPOINT_DIR / "last.pt",
        map_location="cpu",
        weights_only=True,
    )

    best_checkpoint = torch.load(
        CHECKPOINT_DIR / "best.pt",
        map_location="cpu",
        weights_only=True,
    )

    encoder_checkpoint = torch.load(
        CHECKPOINT_DIR / "encoder_final.pt",
        map_location="cpu",
        weights_only=True,
    )

    # 1. Verify experiment metadata.

    assert summary["status"] == "completed"
    assert summary["epochs_requested"] == 50
    assert summary["epochs_completed"] == 50
    assert summary["best_epoch"] == 50
    assert summary["batch_size"] == 256
    assert summary["seed"] == 42
    assert summary["ssl_images"] == 87447

    assert summary["labels_used"] is False
    assert summary["test_evaluated"] is False
    assert summary["encoder_exported"] is True
    assert summary["pilot"] is False

    print("Experiment metadata: PASS")

    # 2. Verify checkpoint epochs.

    assert last_checkpoint["epoch"] == 50
    assert best_checkpoint["epoch"] == 50
    assert encoder_checkpoint["epoch"] == 50

    assert (
        encoder_checkpoint["architecture"]
        == "resnet18"
    )

    assert (
        encoder_checkpoint["method"]
        == "simclr"
    )

    assert (
        encoder_checkpoint["feature_dim"]
        == 512
    )

    config = last_checkpoint["config"]

    assert best_checkpoint["config"] == config
    assert encoder_checkpoint["config"] == config
    assert config["model"]["pretrained"] is False

    print("Checkpoint epoch verification: PASS")
    print("Configuration consistency: PASS")

    # 3. Verify training history.

    history = last_checkpoint["history"]

    assert len(history) == 50

    assert [
        row["epoch"] for row in history
    ] == list(range(1, 51))

    assert all(
        math.isfinite(row["loss"])
        for row in history
    )

    assert all(
        row["num_steps"] == 341
        for row in history
    )

    assert all(
        row["num_samples"] == 87296
        for row in history
    )

    assert sum(
        row["num_steps"]
        for row in history
    ) == 17050

    assert sum(
        row["num_samples"]
        for row in history
    ) == 4364800

    assert sum(
        row["num_views"]
        for row in history
    ) == 8729600

    assert math.isclose(
        history[-1]["loss"],
        summary["final_contrastive_loss"],
        abs_tol=1e-6,
    )

    assert math.isclose(
        min(row["loss"] for row in history),
        summary["best_contrastive_loss"],
        abs_tol=1e-6,
    )

    print("Training history verification: PASS")

    # 4. Verify best and final model weights.

    last_state = last_checkpoint[
        "model_state_dict"
    ]

    best_state = best_checkpoint[
        "model_state_dict"
    ]

    assert last_state.keys() == best_state.keys()

    assert all(
        torch.equal(last_state[name], best_state[name])
        for name in last_state
    )

    print("Best/final model consistency: PASS")

    # 5. Reconstruct full SimCLR model.

    model = build_simclr_model(
        projection_hidden_dim=config["model"][
            "projection_hidden_dim"
        ],
        projection_dim=config["model"][
            "projection_dim"
        ],
    )

    model.load_state_dict(
        last_state,
        strict=True,
    )

    # 6. Verify exported encoder weights.

    encoder = build_resnet18_encoder(
        pretrained=False,
    )

    encoder.load_state_dict(
        encoder_checkpoint["encoder_state_dict"],
        strict=True,
    )

    full_encoder_state = model.encoder.state_dict()
    exported_state = encoder.state_dict()

    assert (
        full_encoder_state.keys()
        == exported_state.keys()
    )

    assert all(
        torch.equal(
            full_encoder_state[name],
            exported_state[name],
        )
        for name in full_encoder_state
    )

    assert all(
        torch.isfinite(tensor).all()
        for tensor in exported_state.values()
    )

    print("Encoder weight verification: PASS")
    print("Finite encoder parameters: PASS")

    # Release the large checkpoint objects.

    del last_checkpoint
    del best_checkpoint
    del last_state
    del best_state
    del full_encoder_state
    del exported_state

    # 7. Verify inference consistency.

    model = model.to(device).eval()
    encoder = encoder.to(device).eval()

    images = torch.randn(
        8, 3, 96, 96,
        device=device,
    )

    with torch.no_grad():

        full_features = model.encode(images)
        exported_features = encoder(images)

    assert exported_features.shape == (8, 512)

    assert torch.isfinite(
        exported_features
    ).all()

    assert torch.allclose(
        full_features,
        exported_features,
        atol=1e-5,
        rtol=1e-5,
    )

    max_difference = (
        full_features - exported_features
    ).abs().max().item()

    print("Encoder forward pass: PASS")
    print("Feature consistency: PASS")

    # 8. Verify learned weights differ
    # from random initialization.

    random_encoder = build_resnet18_encoder(
        pretrained=False,
    )

    weights_different = not torch.equal(
        random_encoder.conv1.weight.detach(),
        encoder.conv1.weight.detach().cpu(),
    )

    assert weights_different

    print("Non-identical random initialization: PASS")

    encoder_parameters = count_parameters(
        encoder
    )

    assert (
        encoder_parameters["total"]
        == 11176512
    )

    report = {
        "experiment": RUN_NAME,
        "checkpoint_epoch": 50,
        "completed_epochs": 50,
        "optimizer_steps": 17050,
        "initial_epoch_loss": history[0]["loss"],
        "final_contrastive_loss": history[-1]["loss"],
        "encoder_parameters": encoder_parameters,
        "feature_shape": list(
            exported_features.shape
        ),
        "max_feature_difference": max_difference,
        "encoder_weights_verified": True,
        "best_final_weights_match": True,
        "feature_consistency_verified": True,
        "labels_used": False,
        "test_evaluated": False,
        "device": str(device),
        "status": "passed",
    }

    output_path = (
        METRICS_DIR
        / "checkpoint_verification.json"
    )

    with output_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    print()
    print("Encoder parameters: 11,176,512")

    print(
        f"Feature shape: "
        f"{exported_features.shape}"
    )

    print(
        f"Maximum feature difference: "
        f"{max_difference:.8f}"
    )

    print()
    print("SimCLR checkpoint verification: PASSED")
    print(f"Report saved to: {output_path}")
    print("Official test evaluated: No")
    print("=" * 65)


if __name__ == "__main__":
    main()
