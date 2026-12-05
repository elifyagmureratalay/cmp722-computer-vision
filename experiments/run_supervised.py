
from pathlib import Path

import argparse
import json
import time

import torch
import torch.nn as nn
import yaml

from src.data.dataloaders import (
    get_supervised_dataloaders,
)

from src.models.resnet import (
    build_resnet18_classifier,
    count_parameters,
)

from src.models.ssl_transfer import (
    build_simclr_classifier,
)

from src.training.supervised import (
    train_one_epoch,
    validate_one_epoch,
)

from src.evaluation.visualization import (
    plot_training_history,
)

from src.utils.checkpoint import (
    save_checkpoint,
)

from src.utils.logging import (
    ExperimentLogger,
)

from src.utils.device import (
    get_device,
    print_device_info,
    synchronize_device,
)

from src.utils.seed import set_seed


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]


def parse_args(default_config):

    parser = argparse.ArgumentParser(
        description=(
            "Train a ResNet-18 supervised classifier."
        )
    )

    parser.add_argument(
        "--config",
        type=str,
        default=default_config,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--label-fraction",
        type=int,
        choices=[10, 25, 50, 100],
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    return parser.parse_args()


def load_config(args):

    config_path = (
        PROJECT_ROOT / args.config
    )

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        config = yaml.safe_load(file)

    if args.epochs is not None:

        config["training"]["epochs"] = (
            args.epochs
        )

    if args.label_fraction is not None:

        config["data"]["label_fraction"] = (
            args.label_fraction
        )

    if args.seed is not None:

        config["experiment"]["seed"] = (
            args.seed
        )

    if args.batch_size is not None:

        config["data"]["batch_size"] = (
            args.batch_size
        )

    if args.num_workers is not None:

        config["data"]["num_workers"] = (
            args.num_workers
        )

    if args.learning_rate is not None:

        config["training"]["learning_rate"] = (
            args.learning_rate
        )

    if args.pilot:

        if args.epochs is None:

            config["training"]["epochs"] = 5

        config["experiment"]["pilot"] = True

    else:

        config["experiment"]["pilot"] = False

    return config


def save_json(data, path):

    with Path(path).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(data, file, indent=4)


def main(default_config="configs/baseline.yaml"):

    args = parse_args(default_config)

    config = load_config(args)

    experiment_cfg = config["experiment"]
    data_cfg = config["data"]
    training_cfg = config["training"]
    output_cfg = config["output"]

    seed = experiment_cfg["seed"]

    label_fraction = (
        data_cfg["label_fraction"]
    )

    epochs = training_cfg["epochs"]

    if epochs < 1:
        raise ValueError("Epochs must be positive.")

    if data_cfg["batch_size"] < 1:
        raise ValueError("Invalid batch size.")

    if data_cfg["num_workers"] < 0:
        raise ValueError("Invalid worker count.")

    if training_cfg["learning_rate"] <= 0:
        raise ValueError("Invalid learning rate.")

    method = experiment_cfg["method"]
    pretrained = config["model"]["pretrained"]

    allowed_methods = {
        "supervised_from_scratch": {
            "name": "baseline",
            "pretrained": False,
        },
        "imagenet_finetuning": {
            "name": "transfer",
            "pretrained": True,
        },
        "simclr_finetuning": {
            "name": "simclr_finetune",
            "pretrained": False,
        },
    }

    if method not in allowed_methods:
        raise ValueError(
            f"Unsupported training method: {method}"
        )

    method_spec = allowed_methods[method]

    if type(pretrained) is not bool:
        raise ValueError(
            "Model pretrained must be a boolean."
        )

    if pretrained != method_spec["pretrained"]:
        raise ValueError(
            f"Invalid initialization for method: {method}"
        )

    if experiment_cfg["name"] != method_spec["name"]:
        raise ValueError(
            "Experiment name and method do not match."
        )

    if (
        config["model"]["architecture"] != "resnet18"
        or data_cfg["image_size"] != 96
        or data_cfg["num_classes"] != 10
    ):
        raise ValueError(
            "Training requires the fixed STL-10 protocol."
        )

    if (
        training_cfg["optimizer"] != "adamw"
        or training_cfg["loss"] != "cross_entropy"
        or training_cfg["scheduler"] != "cosine_annealing"
        or training_cfg["selection_metric"] != "macro_f1"
    ):
        raise ValueError(
            "Unsupported supervised training configuration."
        )

    encoder_path = None

    if method == "simclr_finetuning":
        encoder_checkpoint = config["model"].get("encoder_checkpoint")
        if not encoder_checkpoint:
            raise ValueError("SimCLR encoder checkpoint is required.")

        if config["model"].get("encoder_checkpoint_epoch") != 50:
            raise ValueError("Expected the verified epoch-50 SimCLR encoder.")

        encoder_path = PROJECT_ROOT / encoder_checkpoint
        if not encoder_path.is_file():
            raise FileNotFoundError(f"Missing SimCLR encoder: {encoder_path}")

    set_seed(seed)

    device = get_device()

    run_name = (
        f"{experiment_cfg['name']}"
        f"_f{label_fraction}"
        f"_seed{seed}"
    )

    if experiment_cfg["pilot"]:

        run_name = f"pilot_{run_name}"

    metrics_dir = (
        PROJECT_ROOT
        / output_cfg["metrics_dir"]
        / run_name
    )

    checkpoint_dir = (
        PROJECT_ROOT
        / output_cfg["checkpoint_dir"]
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
        metrics_dir,
        checkpoint_dir,
        figures_dir,
        logs_dir,
    ]

    if any(path.exists() for path in output_dirs):

        raise FileExistsError(
            f"Experiment already exists: "
            f"{run_name}. "
            "Preserve or rename existing outputs "
            "before restarting."
        )

    for path in output_dirs:

        path.mkdir(
            parents=True,
            exist_ok=False,
        )

    save_json(
        config,
        metrics_dir / "config.json",
    )

    print("=" * 65)
    print("CMP722 - Supervised Classification Training")
    print(f"Method: {method}")
    print("=" * 65)

    print(f"Experiment: {run_name}")

    print_device_info(device)

    print(f"Seed: {seed}")
    print(f"Label fraction: {label_fraction}%")
    print(f"Maximum epochs: {epochs}")

    print(
        f"Batch size: "
        f"{data_cfg['batch_size']}"
    )

    print(
        f"Learning rate: "
        f"{training_cfg['learning_rate']}"
    )

    train_loader, val_loader = (
        get_supervised_dataloaders(
            label_fraction=label_fraction,
            batch_size=data_cfg["batch_size"],
            seed=seed,
            num_workers=data_cfg["num_workers"],
        )
    )

    print(
        f"Training samples: "
        f"{len(train_loader.dataset):,}"
    )

    print(
        f"Validation samples: "
        f"{len(val_loader.dataset):,}"
    )

    if method == "simclr_finetuning":
        model = build_simclr_classifier(
            encoder_checkpoint_path=encoder_path,
            num_classes=data_cfg["num_classes"],
            expected_epoch=config["model"]["encoder_checkpoint_epoch"],
        ).to(device)
        initialization = "simclr"
        print("Initialization: SimCLR pretrained")
        print(f"Encoder checkpoint: {encoder_path}")
        print(f"Encoder checkpoint epoch: {config['model']['encoder_checkpoint_epoch']}")
    else:
        model = build_resnet18_classifier(
            num_classes=data_cfg["num_classes"],
            pretrained=pretrained,
        ).to(device)
        initialization = "IMAGENET1K_V1" if pretrained else "random"
        print("Initialization: " + ("ImageNet pretrained" if pretrained else "Random"))

    parameters = count_parameters(model)

    print(
        f"Trainable parameters: "
        f"{parameters['trainable']:,}"
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=training_cfg[
                "min_learning_rate"
            ],
        )
    )

    logger = ExperimentLogger(
        output_dir=metrics_dir,
        tensorboard_dir=logs_dir,
    )

    best_f1 = -float("inf")
    best_epoch = 0
    best_metrics = None

    epochs_without_improvement = 0

    stopped_early = False

    synchronize_device(device)

    start_time = time.perf_counter()

    print("\nStarting training...")
    print("-" * 65)

    try:

        for epoch in range(1, epochs + 1):

            current_lr = optimizer.param_groups[
                0
            ]["lr"]

            train_metrics = train_one_epoch(
                model=model,
                dataloader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
            )

            val_metrics = validate_one_epoch(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                device=device,
                epoch=epoch,
            )

            scheduler.step()

            logger.log_epoch(
                epoch=epoch,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                learning_rate=current_lr,
            )

            improved = (
                val_metrics["macro_f1"] > best_f1
            )

            if improved:

                best_f1 = val_metrics["macro_f1"]

                best_epoch = epoch

                best_metrics = dict(val_metrics)

                epochs_without_improvement = 0

                save_checkpoint(
                    path=checkpoint_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metrics=val_metrics,
                    config=config,
                )

            else:

                epochs_without_improvement += 1

            save_checkpoint(
                path=checkpoint_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=val_metrics,
                config=config,
            )

            epoch_duration = (
                train_metrics["duration_seconds"]
                + val_metrics["duration_seconds"]
            )

            marker = " | BEST" if improved else ""

            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: "
                f"{train_metrics['loss']:.4f} | "
                f"Train Acc: "
                f"{train_metrics['accuracy']:.4f} | "
                f"Val Loss: "
                f"{val_metrics['loss']:.4f} | "
                f"Val Acc: "
                f"{val_metrics['accuracy']:.4f} | "
                f"Val F1: "
                f"{val_metrics['macro_f1']:.4f} | "
                f"Time: {epoch_duration:.2f}s"
                f"{marker}"
            )

            if (
                epoch < epochs
                and epochs_without_improvement
                >= training_cfg[
                    "early_stopping_patience"
                ]
            ):

                print(
                    "\nEarly stopping triggered."
                )

                stopped_early = True

                break

    finally:

        logger.close()

    synchronize_device(device)

    total_time = (
        time.perf_counter() - start_time
    )

    history = logger.history

    result = {
        "experiment_name": run_name,

        "method":
            experiment_cfg["method"],

        "pilot":
            experiment_cfg["pilot"],

        "architecture": "resnet18",

        "pretrained": pretrained,
        "initialization": initialization,

        "device": str(device),

        "seed": seed,

        "label_fraction": label_fraction,

        "training_samples":
            len(train_loader.dataset),

        "validation_samples":
            len(val_loader.dataset),

        "parameters": parameters,

        "epochs_requested": epochs,

        "epochs_completed": len(history),

        "early_stopping": stopped_early,

        "best_epoch": best_epoch,

        "best_validation_metrics":
            best_metrics,

        "total_training_seconds":
            total_time,

        "mean_train_epoch_seconds": (
            sum(
                row["train_duration_seconds"]
                for row in history
            ) / len(history)
        ),

        "mean_train_images_per_second": (
            sum(
                row["train_num_samples"]
                for row in history
            )
            / sum(
                row["train_duration_seconds"]
                for row in history
            )
        ),

        "test_evaluated": False,

        "status": "completed",
    }

    if method == "simclr_finetuning":
        result["encoder_checkpoint"] = config["model"]["encoder_checkpoint"]
        result["encoder_checkpoint_epoch"] = config["model"]["encoder_checkpoint_epoch"]

    save_json(
        result,
        metrics_dir / "summary.json",
    )

    plot_training_history(
        history=history,
        output_dir=figures_dir,
        experiment_name=run_name,
    )

    print("\n" + "=" * 65)

    print("Supervised training completed.")

    print(
        f"Completed epochs: "
        f"{len(history)}"
    )

    print(f"Best epoch: {best_epoch}")

    print(
        f"Best validation accuracy: "
        f"{best_metrics['accuracy']:.4f}"
    )

    print(
        f"Best validation macro F1: "
        f"{best_f1:.4f}"
    )

    print(
        f"Mean train epoch time: "
        f"{result['mean_train_epoch_seconds']:.2f}s"
    )

    print(
        f"Mean training throughput: "
        f"{result['mean_train_images_per_second']:.2f} "
        "images/s"
    )

    print(
        f"Total training time: "
        f"{total_time:.2f}s"
    )

    print(f"Metrics: {metrics_dir}")
    print(f"Checkpoints: {checkpoint_dir}")
    print(f"Figures: {figures_dir}")

    print(
        "Official test evaluated: No"
    )

    print("=" * 65)


if __name__ == "__main__":

    main()
