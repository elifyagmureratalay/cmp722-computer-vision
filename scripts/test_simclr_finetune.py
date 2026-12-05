
from pathlib import Path

import json

import torch
import torch.nn as nn

from src.data.dataloaders import (
    get_supervised_dataloaders,
)

from src.models.resnet import (
    build_resnet18_encoder,
    count_parameters,
)

from src.models.ssl_transfer import (
    build_simclr_classifier,
)

from src.utils.device import (
    get_device,
    synchronize_device,
    print_device_info,
)

from src.utils.seed import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ENCODER_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "simclr_b256_e50_seed42"
    / "encoder_final.pt"
)


def main():

    print("=" * 65)
    print("CMP722 - SimCLR Fine-Tuning Smoke Test")
    print("=" * 65)

    set_seed(42)

    device = get_device()

    print_device_info(device)

    checkpoint = torch.load(
        ENCODER_PATH,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["epoch"] == 50

    model = build_simclr_classifier(
        encoder_checkpoint_path=ENCODER_PATH,
        num_classes=10,
        expected_epoch=50,
    )

    print("SimCLR encoder initialization: PASS")

    parameters = count_parameters(model)

    assert parameters["total"] == 11181642

    assert (
        parameters["trainable"]
        == parameters["total"]
    )

    print(
        f"Total parameters: "
        f"{parameters['total']:,}"
    )

    print(
        f"Trainable parameters: "
        f"{parameters['trainable']:,}"
    )

    print("Full fine-tuning configuration: PASS")

    reference_encoder = build_resnet18_encoder(
        pretrained=False,
    )

    reference_encoder.load_state_dict(
        checkpoint["encoder_state_dict"],
        strict=True,
    )

    reference_encoder.eval()

    model.eval()

    reference_images = torch.randn(
        8, 3, 96, 96
    )

    feature_extractor = nn.Sequential(
        *list(model.children())[:-1],
        nn.Flatten(1),
    )

    feature_extractor.eval()

    with torch.no_grad():

        expected_features = reference_encoder(
            reference_images
        )

        actual_features = feature_extractor(
            reference_images
        )

    assert actual_features.shape == (8, 512)

    assert torch.allclose(
        expected_features,
        actual_features,
        atol=1e-5,
        rtol=1e-5,
    )

    max_feature_difference = (
        expected_features - actual_features
    ).abs().max().item()

    print("Encoder feature consistency: PASS")

    print(
        f"Maximum feature difference: "
        f"{max_feature_difference:.8f}"
    )

    del reference_encoder
    del feature_extractor
    del checkpoint

    model = model.to(device)

    train_loader, val_loader = (
        get_supervised_dataloaders(
            label_fraction=100,
            batch_size=64,
            seed=42,
            num_workers=0,
        )
    )

    del val_loader

    images, labels = next(
        iter(train_loader)
    )

    images = images.to(device)
    labels = labels.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0001,
        weight_decay=0.0001,
    )

    model.train()

    encoder_before = (
        model.conv1.weight.detach().clone()
    )

    classifier_before = (
        model.fc.weight.detach().clone()
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    logits = model(images)

    assert logits.shape == (64, 10)

    assert torch.isfinite(logits).all()

    loss = criterion(
        logits,
        labels,
    )

    assert torch.isfinite(loss)

    loss.backward()

    assert model.conv1.weight.grad is not None

    assert model.fc.weight.grad is not None

    for parameter in model.parameters():

        if parameter.grad is not None:

            assert torch.isfinite(
                parameter.grad
            ).all()

    optimizer.step()

    synchronize_device(device)

    encoder_updated = not torch.equal(
        encoder_before,
        model.conv1.weight.detach(),
    )

    classifier_updated = not torch.equal(
        classifier_before,
        model.fc.weight.detach(),
    )

    assert encoder_updated
    assert classifier_updated

    print(f"\nOutput shape: {logits.shape}")

    print(
        f"Initial classification loss: "
        f"{loss.item():.6f}"
    )

    print("Forward pass: PASS")
    print("Backward pass: PASS")
    print("Finite gradients: PASS")
    print("Encoder weight update: PASS")
    print("Classifier weight update: PASS")

    report = {
        "architecture": "resnet18",
        "initialization": "simclr",
        "encoder_checkpoint": str(
            ENCODER_PATH.relative_to(PROJECT_ROOT)
        ),
        "encoder_epoch": 50,
        "device": str(device),
        "parameters": parameters,
        "max_feature_difference":
            max_feature_difference,
        "initial_loss": float(loss.item()),
        "encoder_updated": encoder_updated,
        "classifier_updated": classifier_updated,
        "test_evaluated": False,
        "status": "passed",
    }

    output_path = (
        PROJECT_ROOT
        / "results"
        / "metrics"
        / "simclr_finetune_smoke_test.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    print("\nAll SimCLR fine-tuning smoke tests passed.")

    print(f"Report saved to: {output_path}")
    print("Official test evaluated: No")
    print("=" * 65)


if __name__ == "__main__":
    main()
