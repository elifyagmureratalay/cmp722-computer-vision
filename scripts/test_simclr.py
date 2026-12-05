
from pathlib import Path

import json
import math
import time

import torch

from src.data.dataloaders import (
    get_ssl_dataloader,
)

from src.models.simclr import (
    build_simclr_model,
)

from src.models.resnet import (
    count_parameters,
)

from src.losses.contrastive import (
    NTXentLoss,
)

from src.utils.device import (
    get_device,
    synchronize_device,
    print_device_info,
)

from src.utils.seed import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():

    print("=" * 65)
    print("CMP722 - SimCLR Smoke Test")
    print("=" * 65)

    set_seed(42)

    device = get_device()

    print_device_info(device)

    batch_size = 128

    loader = get_ssl_dataloader(
        batch_size=batch_size,
        seed=42,
        num_workers=0,
    )

    assert len(loader.dataset) == 87447

    views, labels = next(iter(loader))

    view_one, view_two = views

    assert view_one.shape == (
        batch_size, 3, 96, 96
    )

    assert view_two.shape == (
        batch_size, 3, 96, 96
    )

    assert torch.all(labels == -1)

    assert not torch.equal(
        view_one,
        view_two,
    )

    print(
        f"\nClean SSL dataset: "
        f"{len(loader.dataset):,}"
    )

    print(f"Batch size: {batch_size}")

    print("Clean dataset verification: PASS")
    print("Independent augmented views: PASS")
    print("Unlabeled targets: PASS")

    model = build_simclr_model().to(device)

    parameter_counts = count_parameters(model)

    print(
        f"Total parameters: "
        f"{parameter_counts['total']:,}"
    )

    print(
        f"Trainable parameters: "
        f"{parameter_counts['trainable']:,}"
    )

    criterion = NTXentLoss(
        temperature=0.5
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    images = torch.cat(
        [view_one, view_two],
        dim=0,
    ).to(device)

    model.train()

    encoder_before = (
        model.encoder.conv1.weight
        .detach()
        .clone()
    )

    projector_before = (
        model.projector.network[0].weight
        .detach()
        .clone()
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    synchronize_device(device)

    start = time.perf_counter()

    features, projections = model(
        images
    )

    assert features.shape == (
        batch_size * 2, 512
    )

    assert projections.shape == (
        batch_size * 2, 128
    )

    assert torch.isfinite(features).all()

    assert torch.isfinite(projections).all()

    z1, z2 = projections.chunk(
        2,
        dim=0,
    )

    loss = criterion(z1, z2)

    assert torch.isfinite(loss)

    assert loss.item() >= 0

    loss.backward()

    assert (
        model.encoder.conv1.weight.grad
        is not None
    )

    assert (
        model.projector.network[0].weight.grad
        is not None
    )

    for parameter in model.parameters():

        if parameter.grad is not None:

            assert torch.isfinite(
                parameter.grad
            ).all()

    optimizer.step()

    synchronize_device(device)

    elapsed = (
        time.perf_counter() - start
    )

    encoder_updated = not torch.equal(
        encoder_before,
        model.encoder.conv1.weight.detach(),
    )

    projector_updated = not torch.equal(
        projector_before,
        model.projector.network[0].weight.detach(),
    )

    assert encoder_updated
    assert projector_updated

    reference_loss = math.log(
        2 * batch_size - 1
    )

    print(
        f"\nFeature shape: "
        f"{features.shape}"
    )

    print(
        f"Projection shape: "
        f"{projections.shape}"
    )

    print(
        f"Similarity matrix: "
        f"{batch_size * 2} x "
        f"{batch_size * 2}"
    )

    print(
        f"Initial contrastive loss: "
        f"{loss.item():.6f}"
    )

    print(
        f"Uniform-similarity reference loss: "
        f"{reference_loss:.6f}"
    )

    print(
        f"First SSL training step: "
        f"{elapsed:.4f} s"
    )

    print("\nForward pass: PASS")
    print("Contrastive loss: PASS")
    print("Backward pass: PASS")
    print("Finite gradients: PASS")
    print("Encoder weight update: PASS")
    print("Projection head update: PASS")

    report = {
        "architecture": "simclr_resnet18",
        "initialization": "random",
        "device": str(device),
        "clean_ssl_images": len(loader.dataset),
        "batch_size": batch_size,
        "temperature": 0.5,
        "parameters": parameter_counts,
        "feature_shape": list(features.shape),
        "projection_shape": list(projections.shape),
        "initial_loss": float(loss.item()),
        "uniform_similarity_reference_loss":
            reference_loss,
        "first_training_step_seconds": elapsed,
        "encoder_updated": encoder_updated,
        "projector_updated": projector_updated,
        "status": "passed",
    }

    output_path = (
        PROJECT_ROOT
        / "results"
        / "metrics"
        / "simclr_smoke_test.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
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

    print("\n" + "=" * 65)
    print("All SimCLR smoke tests passed.")
    print(f"Report saved to: {output_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
