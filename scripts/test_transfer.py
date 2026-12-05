
from pathlib import Path
import json

import torch
import torch.nn as nn

from src.models.resnet import (
    build_resnet18_classifier,
    count_parameters,
)

from src.data.dataloaders import (
    get_supervised_dataloaders,
)

from src.utils.device import (
    get_device,
    synchronize_device,
)

from src.utils.seed import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():

    print("=" * 65)
    print("CMP722 - ImageNet Transfer Learning Smoke Test")
    print("=" * 65)

    set_seed(42)

    device = get_device()

    scratch_model = build_resnet18_classifier(
        pretrained=False,
    )

    pretrained_model = build_resnet18_classifier(
        pretrained=True,
    )

    weights_different = not torch.equal(
        scratch_model.conv1.weight.detach(),
        pretrained_model.conv1.weight.detach(),
    )

    assert weights_different

    print("Pretrained initialization check: PASS")

    del scratch_model

    parameter_counts = count_parameters(
        pretrained_model
    )

    assert parameter_counts["total"] == 11181642

    assert (
        parameter_counts["total"]
        == parameter_counts["trainable"]
    )

    assert all(
        parameter.requires_grad
        for parameter in pretrained_model.parameters()
    )

    print(
        f"Total parameters: "
        f"{parameter_counts['total']:,}"
    )

    print(
        f"Trainable parameters: "
        f"{parameter_counts['trainable']:,}"
    )

    print("Full fine-tuning configuration: PASS")

    model = pretrained_model.to(device)

    train_loader, _ = get_supervised_dataloaders(
        label_fraction=100,
        batch_size=64,
        seed=42,
        num_workers=0,
    )

    images, labels = next(iter(train_loader))

    images = images.to(device)
    labels = labels.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0001,
        weight_decay=0.0001,
    )

    criterion = nn.CrossEntropyLoss()

    model.train()

    encoder_before = (
        model.conv1.weight.detach().clone()
    )

    classifier_before = (
        model.fc.weight.detach().clone()
    )

    optimizer.zero_grad(set_to_none=True)

    logits = model(images)

    assert logits.shape == (64, 10)
    assert torch.isfinite(logits).all()

    loss = criterion(logits, labels)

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

    print(f"Output shape: {logits.shape}")
    print(f"Loss: {loss.item():.6f}")
    print(f"Device: {device}")

    print("Forward pass: PASS")
    print("Backward pass: PASS")
    print("Finite gradients: PASS")
    print("Encoder weight update: PASS")
    print("Classifier weight update: PASS")

    report = {
        "architecture": "resnet18",
        "initialization": "IMAGENET1K_V1",
        "device": str(device),
        "parameters": parameter_counts,
        "loss": float(loss.item()),
        "pretrained_initialization_check":
            weights_different,
        "encoder_updated": encoder_updated,
        "classifier_updated": classifier_updated,
        "status": "passed",
    }

    output_path = (
        PROJECT_ROOT
        / "results"
        / "metrics"
        / "transfer_smoke_test.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(report, file, indent=4)

    print("\nAll transfer learning smoke tests passed.")
    print(f"Report saved to: {output_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
