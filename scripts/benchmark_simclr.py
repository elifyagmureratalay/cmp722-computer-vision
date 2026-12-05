
from pathlib import Path

import argparse
import gc
import json
import math

import torch

from src.data.dataloaders import (
    get_ssl_dataset,
    create_dataloader,
)

from src.models.simclr import (
    build_simclr_model,
)

from src.losses.contrastive import (
    NTXentLoss,
)

from src.training.self_supervised import (
    train_ssl_epoch,
)

from src.utils.device import (
    get_device,
    synchronize_device,
    print_device_info,
)

from src.utils.seed import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():

    parser = argparse.ArgumentParser(
        description="Benchmark SimCLR training."
    )

    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[64, 128, 256],
    )

    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=50,
    )

    return parser.parse_args()


def clear_memory(device):

    gc.collect()

    if device.type == "mps":

        synchronize_device(device)

        torch.mps.empty_cache()

    elif device.type == "cuda":

        torch.cuda.empty_cache()


def benchmark_batch_size(
    dataset,
    batch_size,
    device,
    warmup_steps,
    measured_steps,
):

    set_seed(42)

    loader = create_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        seed=42,
        num_workers=0,
        drop_last=True,
    )

    model = build_simclr_model().to(device)

    criterion = NTXentLoss(
        temperature=0.5
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    print(
        f"\nBenchmarking batch size: "
        f"{batch_size}"
    )

    print(
        f"Warm-up steps: {warmup_steps}"
    )

    if warmup_steps > 0:

        train_ssl_epoch(
            model=model,
            dataloader=loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=0,
            max_steps=warmup_steps,
        )

    print(
        f"Measured steps: {measured_steps}"
    )

    metrics = train_ssl_epoch(
        model=model,
        dataloader=loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epoch=1,
        max_steps=measured_steps,
    )

    steps_per_epoch = len(loader)

    estimated_epoch_seconds = (
        steps_per_epoch
        * metrics["mean_step_seconds"]
    )

    result = {
        "batch_size": batch_size,
        "augmented_views_per_batch":
            batch_size * 2,

        "negative_views_per_anchor":
            batch_size * 2 - 2,

        "steps_per_epoch":
            steps_per_epoch,

        "measured_steps":
            metrics["num_steps"],

        "mean_step_seconds":
            metrics["mean_step_seconds"],

        "images_per_second":
            metrics["images_per_second"],

        "views_per_second":
            metrics["views_per_second"],

        "mean_loss":
            metrics["loss"],

        "uniform_similarity_reference_loss":
            math.log(2 * batch_size - 1),

        "estimated_epoch_seconds":
            estimated_epoch_seconds,

        "estimated_25_epochs_hours":
            estimated_epoch_seconds * 25 / 3600,

        "estimated_50_epochs_hours":
            estimated_epoch_seconds * 50 / 3600,

        "estimated_100_epochs_hours":
            estimated_epoch_seconds * 100 / 3600,

        "status": "passed",
    }

    if device.type == "mps":

        result["mps_current_allocated_gb"] = (
            torch.mps.current_allocated_memory()
            / (1024 ** 3)
        )

        result["mps_driver_allocated_gb"] = (
            torch.mps.driver_allocated_memory()
            / (1024 ** 3)
        )

    print(
        f"Mean step: "
        f"{result['mean_step_seconds']:.4f} s"
    )

    print(
        f"Images/s: "
        f"{result['images_per_second']:.2f}"
    )

    print(
        f"Views/s: "
        f"{result['views_per_second']:.2f}"
    )

    print(
        f"Estimated epoch: "
        f"{estimated_epoch_seconds / 60:.2f} min"
    )

    print(
        f"Estimated 50 epochs: "
        f"{result['estimated_50_epochs_hours']:.2f} h"
    )

    del model
    del optimizer
    del loader
    del criterion

    clear_memory(device)

    return result


def main():

    args = parse_args()

    if args.steps < 1:
        raise ValueError(
            "Measured steps must be positive."
        )

    if args.warmup_steps < 0:
        raise ValueError(
            "Warm-up steps cannot be negative."
        )

    if any(
        batch_size < 2
        for batch_size in args.batch_sizes
    ):
        raise ValueError(
            "Batch sizes must be at least two."
        )

    print("=" * 65)
    print("CMP722 - SimCLR Training Benchmark")
    print("=" * 65)

    device = get_device()

    print_device_info(device)

    print("\nLoading clean SSL dataset...")

    dataset = get_ssl_dataset()

    assert len(dataset) == 87447

    print(f"SSL images: {len(dataset):,}")

    results = []

    for batch_size in args.batch_sizes:

        try:

            result = benchmark_batch_size(
                dataset=dataset,
                batch_size=batch_size,
                device=device,
                warmup_steps=args.warmup_steps,
                measured_steps=args.steps,
            )

            results.append(result)

        except RuntimeError as error:

            message = str(error)

            if "out of memory" not in message.lower():

                raise

            results.append({
                "batch_size": batch_size,
                "status": "out_of_memory",
                "error": message,
            })

            print(
                f"Batch size {batch_size}: "
                "OUT OF MEMORY"
            )

        clear_memory(device)

    print("\n" + "=" * 90)

    print(
        f"{'Batch':>6} | "
        f"{'Step(s)':>9} | "
        f"{'Images/s':>10} | "
        f"{'Epoch(min)':>11} | "
        f"{'50 Epoch(h)':>12}"
    )

    print("-" * 90)

    for result in results:

        if result["status"] != "passed":

            print(
                f"{result['batch_size']:6d} | "
                f"{result['status']}"
            )

            continue

        print(
            f"{result['batch_size']:6d} | "
            f"{result['mean_step_seconds']:9.4f} | "
            f"{result['images_per_second']:10.2f} | "
            f"{result['estimated_epoch_seconds']/60:11.2f} | "
            f"{result['estimated_50_epochs_hours']:12.2f}"
        )

    report = {
        "device": str(device),
        "clean_ssl_images": len(dataset),
        "warmup_steps": args.warmup_steps,
        "measured_steps": args.steps,
        "results": results,
    }

    output_path = (
        PROJECT_ROOT
        / "results"
        / "metrics"
        / "simclr_benchmark.json"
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

    print("\nBenchmark completed.")
    print(f"Report saved to: {output_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
