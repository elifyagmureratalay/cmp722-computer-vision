
import gc
import json
import time

from pathlib import Path

import torch
import torch.nn as nn

from src.data.datasets import (
    get_train_dataset,
    get_validation_dataset,
)

from src.data.dataloaders import (
    get_supervised_dataloaders,
    get_ssl_dataloader,
)

from src.models.resnet import (
    build_resnet18_classifier,
    build_resnet18_encoder,
    count_parameters,
)

from src.utils.device import (
    get_device,
    synchronize_device,
    print_device_info,
)

from src.utils.seed import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"


def test_label_fractions():

    print("\n[1] Testing labeled dataset subsets")

    expected_sizes = {
        10: 400,
        25: 1000,
        50: 2000,
        100: 4000,
    }

    for fraction, expected in expected_sizes.items():

        dataset = get_train_dataset(fraction)

        assert len(dataset) == expected

        print(
            f"{fraction:3d}% | "
            f"{len(dataset):5,d} images | PASS"
        )

        del dataset


def test_validation_transform():

    print("\n[2] Testing validation transform")

    dataset = get_validation_dataset()

    assert len(dataset) == 1000

    image_one, label_one = dataset[0]
    image_two, label_two = dataset[0]

    assert torch.equal(image_one, image_two)
    assert label_one == label_two

    assert image_one.shape == (3, 96, 96)
    assert torch.isfinite(image_one).all()

    print("Validation size: 1,000")
    print("Deterministic transform: PASS")
    print("Image shape: PASS")

    del dataset


def test_supervised_training(device):

    print("\n[3] Testing supervised DataLoader")

    train_loader, val_loader = (
        get_supervised_dataloaders(
            label_fraction=100,
            batch_size=64,
            seed=42,
            num_workers=0,
        )
    )

    images, labels = next(iter(train_loader))

    assert images.shape == (64, 3, 96, 96)
    assert labels.shape == (64,)

    assert images.dtype == torch.float32
    assert labels.dtype == torch.int64

    assert int(labels.min()) >= 0
    assert int(labels.max()) < 10

    assert torch.isfinite(images).all()

    print(f"Image batch: {images.shape}")
    print(f"Label batch: {labels.shape}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")

    print("\n[4] Testing ResNet-18 training on device")

    model = build_resnet18_classifier(
        pretrained=False,
    ).to(device)

    parameter_counts = count_parameters(model)

    print(
        f"Total parameters: "
        f"{parameter_counts['total']:,}"
    )

    print(
        f"Trainable parameters: "
        f"{parameter_counts['trainable']:,}"
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )

    images = images.to(device)
    labels = labels.to(device)

    model.train()

    weights_before = (
        model.fc.weight.detach().clone()
    )

    optimizer.zero_grad(set_to_none=True)

    synchronize_device(device)

    start = time.perf_counter()

    logits = model(images)

    assert logits.shape == (64, 10)
    assert torch.isfinite(logits).all()

    loss = criterion(logits, labels)

    assert torch.isfinite(loss)

    loss.backward()

    for parameter in model.parameters():

        if parameter.grad is not None:

            assert torch.isfinite(
                parameter.grad
            ).all()

    optimizer.step()

    synchronize_device(device)

    elapsed = time.perf_counter() - start

    weights_changed = not torch.equal(
        weights_before,
        model.fc.weight.detach(),
    )

    assert weights_changed

    print(f"Output shape: {logits.shape}")
    print(f"Loss: {loss.item():.6f}")
    print(f"Device: {logits.device}")
    print(f"Training step time: {elapsed:.4f} s")

    print("Forward pass: PASS")
    print("Backward pass: PASS")
    print("Finite gradients: PASS")
    print("Weight update: PASS")

    return {
        "batch_size": 64,
        "output_shape": list(logits.shape),
        "loss": float(loss.item()),
        "training_step_seconds": elapsed,
        "weights_updated": weights_changed,
        "parameters": parameter_counts,
        "status": "passed",
    }


def test_ssl_pipeline(device):

    print("\n[5] Testing cleaned SSL DataLoader")

    ssl_loader = get_ssl_dataloader(
        batch_size=128,
        seed=42,
        num_workers=0,
    )

    assert len(ssl_loader.dataset) == 87447

    views, labels = next(iter(ssl_loader))

    view_one, view_two = views

    assert view_one.shape == (128, 3, 96, 96)
    assert view_two.shape == (128, 3, 96, 96)

    assert torch.all(labels == -1)

    assert torch.isfinite(view_one).all()
    assert torch.isfinite(view_two).all()

    assert not torch.equal(view_one, view_two)

    print(
        f"Clean SSL images: "
        f"{len(ssl_loader.dataset):,}"
    )

    print(f"View 1 shape: {view_one.shape}")
    print(f"View 2 shape: {view_two.shape}")
    print(f"SSL batches: {len(ssl_loader)}")

    print("Clean dataset size: PASS")
    print("Independent augmentations: PASS")
    print("Unlabeled targets: PASS")

    print("\n[6] Testing ResNet-18 encoder")

    encoder = build_resnet18_encoder(
        pretrained=False,
    ).to(device)

    encoder.eval()

    # Test representation extraction without
    # performing expensive SSL training yet.

    with torch.no_grad():

        features = encoder(
            view_one[:16].to(device)
        )

    synchronize_device(device)

    assert features.shape == (16, 512)
    assert torch.isfinite(features).all()

    print(f"Feature shape: {features.shape}")
    print("Encoder forward pass: PASS")

    return {
        "clean_ssl_images": len(ssl_loader.dataset),
        "batch_size": 128,
        "view_one_shape": list(view_one.shape),
        "view_two_shape": list(view_two.shape),
        "encoder_output_shape": list(features.shape),
        "status": "passed",
    }


def main():

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    set_seed(42)

    device = get_device()

    print("=" * 65)
    print("CMP722 - Data and Model Pipeline Smoke Test")
    print("=" * 65)

    print_device_info(device)

    test_label_fractions()

    test_validation_transform()

    supervised_results = (
        test_supervised_training(device)
    )

    gc.collect()

    if device.type == "mps":
        torch.mps.empty_cache()

    ssl_results = test_ssl_pipeline(device)

    report = {
        "device": str(device),
        "seed": 42,
        "label_fraction_test": "passed",
        "validation_transform_test": "passed",
        "supervised_training": supervised_results,
        "ssl_pipeline": ssl_results,
        "status": "passed",
    }

    output_path = (
        METRICS_DIR / "pipeline_test.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("All pipeline smoke tests passed.")
    print(f"Report saved to: {output_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
