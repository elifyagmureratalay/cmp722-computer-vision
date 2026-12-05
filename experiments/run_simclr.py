
from pathlib import Path

import argparse
import csv
import json
import math
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch
import yaml

from torch.utils.tensorboard import SummaryWriter

from src.data.datasets import get_ssl_dataset

from src.data.dataloaders import create_dataloader

from src.models.simclr import build_simclr_model

from src.models.resnet import count_parameters

from src.losses.contrastive import NTXentLoss

from src.training.self_supervised import train_ssl_epoch

from src.utils.device import (
    get_device,
    print_device_info,
    synchronize_device,
)

from src.utils.seed import set_seed

from src.utils.ssl_checkpoint import (
    save_ssl_checkpoint,
    load_ssl_checkpoint,
    export_ssl_encoder,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():

    parser = argparse.ArgumentParser(
        description="Train SimCLR on clean STL-10."
    )

    parser.add_argument(
        "--config",
        default="configs/simclr.yaml",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help=(
            "Pause after a specified epoch without "
            "changing the scheduler horizon."
        ),
    )

    return parser.parse_args()


def load_config(args):

    config_path = PROJECT_ROOT / args.config

    with config_path.open(
        "r", encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs

    if args.batch_size is not None:
        config["data"]["batch_size"] = args.batch_size

    if args.seed is not None:
        config["experiment"]["seed"] = args.seed

    if args.num_workers is not None:
        config["data"]["num_workers"] = args.num_workers

    config["experiment"]["pilot"] = args.pilot

    if args.pilot and args.epochs is None:
        config["training"]["epochs"] = 1

    return config


def validate_config(config):

    data_cfg = config["data"]
    model_cfg = config["model"]
    training_cfg = config["training"]

    if data_cfg["batch_size"] < 2:
        raise ValueError("Batch size must be at least 2.")

    if data_cfg["num_workers"] < 0:
        raise ValueError("Invalid worker count.")

    if data_cfg["image_size"] != 96:
        raise ValueError("Expected 96x96 images.")

    if data_cfg["drop_last"] is not True:
        raise ValueError("SSL requires drop_last=True.")

    if model_cfg["architecture"] != "resnet18":
        raise ValueError("Expected ResNet-18.")

    if model_cfg["pretrained"] is not False:
        raise ValueError(
            "SimCLR must use random initialization."
        )

    if model_cfg["feature_dim"] != 512:
        raise ValueError("Invalid feature dimension.")

    if (
        model_cfg["projection_dim"] < 1
        or model_cfg["projection_hidden_dim"] < 1
    ):
        raise ValueError("Invalid projection dimensions.")

    if training_cfg["epochs"] < 1:
        raise ValueError("Epochs must be positive.")

    if training_cfg["learning_rate"] <= 0:
        raise ValueError("Invalid learning rate.")

    if training_cfg["weight_decay"] < 0:
        raise ValueError("Invalid weight decay.")

    if not (
        0 <= training_cfg["min_learning_rate"]
        <= training_cfg["learning_rate"]
    ):
        raise ValueError("Invalid minimum learning rate.")

    if training_cfg["optimizer"] != "adamw":
        raise ValueError("Unsupported optimizer.")

    if training_cfg["scheduler"] != "cosine_annealing":
        raise ValueError("Unsupported scheduler.")

    if training_cfg["precision"] != "fp32":
        raise ValueError("Only FP32 is supported.")

    if training_cfg["checkpoint_every"] != 1:
        raise ValueError(
            "Checkpointing is required every epoch."
        )


def save_json(data, path):

    path = Path(path)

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


def save_history(history, metrics_dir):

    if not history:
        return

    save_json(
        history,
        metrics_dir / "history.json",
    )

    csv_path = metrics_dir / "history.csv"
    temporary_path = csv_path.with_suffix(".csv.tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys()),
        )

        writer.writeheader()
        writer.writerows(history)

    temporary_path.replace(csv_path)


def plot_ssl_history(history, figures_dir):

    if not history:
        return

    epochs = [
        row["epoch"]
        for row in history
    ]

    losses = [
        row["loss"]
        for row in history
    ]

    learning_rates = [
        row["learning_rate"]
        for row in history
    ]

    throughputs = [
        row["images_per_second"]
        for row in history
    ]

    plots = [
        (
            losses,
            "NT-Xent Contrastive Loss",
            "Loss",
            "contrastive_loss_curve.png",
        ),
        (
            learning_rates,
            "Learning Rate Schedule",
            "Learning Rate",
            "learning_rate_curve.png",
        ),
        (
            throughputs,
            "SSL Training Throughput",
            "Original Images / Second",
            "throughput_curve.png",
        ),
    ]

    for values, title, ylabel, filename in plots:

        plt.figure(figsize=(8, 5))

        plt.plot(
            epochs,
            values,
            marker="o",
            markersize=3,
        )

        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)

        plt.grid(
            True,
            alpha=0.3,
        )

        plt.tight_layout()

        plt.savefig(
            figures_dir / filename,
            dpi=200,
            bbox_inches="tight",
        )

        plt.close()


def main():

    args = parse_args()

    config = load_config(args)

    validate_config(config)

    experiment_cfg = config["experiment"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    training_cfg = config["training"]
    output_cfg = config["output"]

    seed = experiment_cfg["seed"]
    batch_size = data_cfg["batch_size"]
    epochs = training_cfg["epochs"]

    if args.stop_after_epoch is not None:

        if not 1 <= args.stop_after_epoch <= epochs:

            raise ValueError(
                "Invalid stop-after-epoch value."
            )

    set_seed(seed)

    device = get_device()

    run_name = (
        f"simclr_b{batch_size}"
        f"_e{epochs}"
        f"_seed{seed}"
    )

    if args.pilot:
        run_name = f"pilot_{run_name}"

    checkpoint_dir = (
        PROJECT_ROOT
        / output_cfg["checkpoint_dir"]
        / run_name
    )

    metrics_dir = (
        PROJECT_ROOT
        / output_cfg["metrics_dir"]
        / run_name
    )

    figures_dir = (
        PROJECT_ROOT
        / output_cfg["figures_dir"]
        / run_name
    )

    logs_dir = (
        PROJECT_ROOT
        / output_cfg["logs_dir"]
        / run_name
    )

    output_dirs = [
        checkpoint_dir,
        metrics_dir,
        figures_dir,
        logs_dir,
    ]

    last_checkpoint_path = (
        checkpoint_dir / "last.pt"
    )

    if args.resume:

        if not last_checkpoint_path.is_file():

            raise FileNotFoundError(
                f"Missing resume checkpoint: "
                f"{last_checkpoint_path}"
            )

        config_path = metrics_dir / "config.json"

        with config_path.open(
            "r", encoding="utf-8"
        ) as file:

            saved_config = json.load(file)

        if saved_config != config:

            raise ValueError(
                "Resume configuration mismatch."
            )

    else:

        if any(path.exists() for path in output_dirs):

            raise FileExistsError(
                f"Experiment already exists: {run_name}. "
                "Use --resume to continue."
            )

    dataset = get_ssl_dataset()

    if len(dataset) != data_cfg["expected_samples"]:

        raise ValueError(
            f"Unexpected SSL dataset size: "
            f"{len(dataset)}"
        )

    if batch_size > len(dataset):

        raise ValueError(
            "Batch size exceeds the dataset size."
        )

    model = build_simclr_model(
        projection_hidden_dim=model_cfg[
            "projection_hidden_dim"
        ],
        projection_dim=model_cfg[
            "projection_dim"
        ],
    ).to(device)

    parameters = count_parameters(model)

    criterion = NTXentLoss(
        temperature=training_cfg["temperature"]
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=training_cfg["min_learning_rate"],
        )
    )

    history = []

    start_epoch = 1

    best_loss = float("inf")
    best_epoch = 0

    total_training_seconds = 0.0

    if args.resume:

        checkpoint = load_ssl_checkpoint(
            path=last_checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            expected_config=config,
        )

        start_epoch = checkpoint["epoch"] + 1

        history = checkpoint["history"]

        best_loss = checkpoint["best_loss"]
        best_epoch = checkpoint["best_epoch"]

        total_training_seconds = checkpoint[
            "total_training_seconds"
        ]

        if len(history) != checkpoint["epoch"]:

            raise ValueError(
                "Checkpoint history length mismatch."
            )

        if (
            start_epoch <= epochs
            and args.stop_after_epoch is not None
            and args.stop_after_epoch < start_epoch
        ):

            raise ValueError(
                "Pause epoch precedes the resume epoch."
            )

        # Repair a missing best checkpoint if the
        # previous run stopped during checkpoint saving.
        best_path = checkpoint_dir / "best.pt"

        if best_epoch == checkpoint["epoch"]:

            saved_best_epoch = None

            if best_path.exists():

                saved_best = torch.load(
                    best_path,
                    map_location="cpu",
                    weights_only=True,
                )

                saved_best_epoch = saved_best["epoch"]

                del saved_best

            if saved_best_epoch != best_epoch:

                save_ssl_checkpoint(
                    path=best_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=checkpoint["epoch"],
                    config=config,
                    history=history,
                    best_loss=best_loss,
                    best_epoch=best_epoch,
                    total_training_seconds=(
                        total_training_seconds
                    ),
                )

        del checkpoint

    for path in output_dirs:

        path.mkdir(
            parents=True,
            exist_ok=args.resume,
        )

    save_json(
        config,
        metrics_dir / "config.json",
    )

    print("=" * 65)
    print("CMP722 - SimCLR Self-Supervised Pretraining")
    print("=" * 65)

    print_device_info(device)

    print(f"Experiment: {run_name}")
    print(f"Seed: {seed}")
    print(f"SSL images: {len(dataset):,}")
    print(f"Maximum epochs: {epochs}")
    print(f"Starting epoch: {start_epoch}")
    print(f"Batch size: {batch_size}")

    print(
        f"Augmented views per batch: "
        f"{batch_size * 2}"
    )

    print(
        f"Negatives per anchor: "
        f"{batch_size * 2 - 2}"
    )

    print(
        f"Temperature: "
        f"{training_cfg['temperature']}"
    )

    print(
        f"Learning rate: "
        f"{optimizer.param_groups[0]['lr']}"
    )

    print(
        f"Steps per epoch: "
        f"{len(dataset) // batch_size}"
    )

    print(
        f"Trainable parameters: "
        f"{parameters['trainable']:,}"
    )

    print("Initialization: Random")
    print("Precision: FP32")
    print("Labels used: No")
    print("Resume:", args.resume)

    writer = SummaryWriter(
        log_dir=str(logs_dir),
        purge_step=(
            start_epoch if args.resume else None
        ),
    )

    try:

        for epoch in range(
            start_epoch,
            epochs + 1,
        ):

            # Deterministic epoch-level seeding.
            # The data order and augmentations can
            # be reconstructed when resuming.
            epoch_seed = seed + epoch - 1

            set_seed(epoch_seed)

            loader = create_dataloader(
                dataset=dataset,
                batch_size=batch_size,
                shuffle=True,
                seed=epoch_seed,
                num_workers=data_cfg["num_workers"],
                drop_last=True,
            )

            current_lr = (
                optimizer.param_groups[0]["lr"]
            )

            synchronize_device(device)

            epoch_start = time.perf_counter()

            metrics = train_ssl_epoch(
                model=model,
                dataloader=loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
            )

            scheduler.step()

            synchronize_device(device)

            total_training_seconds += (
                time.perf_counter() - epoch_start
            )

            row = {
                "epoch": epoch,
                "epoch_seed": epoch_seed,
                "learning_rate": current_lr,
                **metrics,
            }

            history.append(row)

            improved = (
                metrics["loss"] < best_loss
            )

            if improved:

                best_loss = metrics["loss"]
                best_epoch = epoch

            save_ssl_checkpoint(
                path=last_checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                config=config,
                history=history,
                best_loss=best_loss,
                best_epoch=best_epoch,
                total_training_seconds=(
                    total_training_seconds
                ),
            )

            if improved:

                save_ssl_checkpoint(
                    path=checkpoint_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    config=config,
                    history=history,
                    best_loss=best_loss,
                    best_epoch=best_epoch,
                    total_training_seconds=(
                        total_training_seconds
                    ),
                )

            save_history(
                history,
                metrics_dir,
            )

            writer.add_scalar(
                "SSL/contrastive_loss",
                metrics["loss"],
                epoch,
            )

            writer.add_scalar(
                "SSL/learning_rate",
                current_lr,
                epoch,
            )

            writer.add_scalar(
                "SSL/images_per_second",
                metrics["images_per_second"],
                epoch,
            )

            writer.flush()

            marker = (
                " | BEST LOSS"
                if improved
                else ""
            )

            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"Loss: {metrics['loss']:.6f} | "
                f"LR: {current_lr:.8f} | "
                f"Images/s: "
                f"{metrics['images_per_second']:.2f} | "
                f"Time: "
                f"{metrics['duration_seconds']:.2f}s"
                f"{marker}"
            )

            del loader

            if (
                args.stop_after_epoch is not None
                and epoch >= args.stop_after_epoch
            ):

                print(
                    "Requested epoch boundary reached."
                )

                break

    finally:

        writer.close()

    completed_epochs = len(history)

    completed = (
        completed_epochs == epochs
    )

    save_history(
        history,
        metrics_dir,
    )

    plot_ssl_history(
        history,
        figures_dir,
    )

    if completed:

        export_ssl_encoder(
            path=(
                checkpoint_dir
                / "encoder_final.pt"
            ),
            model=model,
            epoch=completed_epochs,
            config=config,
        )

    result = {
        "experiment_name": run_name,

        "method":
            experiment_cfg["method"],

        "pilot": args.pilot,

        "architecture": "simclr_resnet18",

        "initialization": "random",

        "device": str(device),

        "seed": seed,

        "batch_size": batch_size,

        "ssl_images": len(dataset),

        "parameters": parameters,

        "epochs_requested": epochs,

        "epochs_completed": completed_epochs,

        "best_epoch": best_epoch,

        "best_contrastive_loss": best_loss,

        "final_contrastive_loss":
            history[-1]["loss"],

        "uniform_similarity_reference_loss":
            math.log(2 * batch_size - 1),

        "total_training_seconds":
            total_training_seconds,

        "total_optimizer_steps":
            sum(
                row["num_steps"]
                for row in history
            ),

        "total_image_presentations":
            sum(
                row["num_samples"]
                for row in history
            ),

        "total_view_presentations":
            sum(
                row["num_views"]
                for row in history
            ),

        "mean_images_per_second":
            sum(
                row["num_samples"]
                for row in history
            )
            / sum(
                row["duration_seconds"]
                for row in history
            ),

        "encoder_exported": completed,

        "labels_used": False,

        "test_evaluated": False,

        "status": (
            "completed"
            if completed
            else "paused"
        ),
    }

    save_json(
        result,
        metrics_dir / "summary.json",
    )

    print("\n" + "=" * 65)

    print(
        "SimCLR pretraining completed."
        if completed
        else "SimCLR pretraining paused."
    )

    print(
        f"Completed epochs: "
        f"{completed_epochs}/{epochs}"
    )

    print(
        f"Best loss epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best contrastive loss: "
        f"{best_loss:.6f}"
    )

    print(
        f"Final contrastive loss: "
        f"{history[-1]['loss']:.6f}"
    )

    print(
        f"Total training time: "
        f"{total_training_seconds:.2f}s"
    )

    print(
        f"Checkpoints: {checkpoint_dir}"
    )

    print(
        f"Metrics: {metrics_dir}"
    )

    print(
        f"Figures: {figures_dir}"
    )

    print(
        f"Encoder exported: {completed}"
    )

    print("Official test evaluated: No")
    print("=" * 65)


if __name__ == "__main__":
    main()
