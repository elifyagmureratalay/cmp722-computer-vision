
from pathlib import Path

import argparse
import hashlib
import json
import math
import time

import torch
import torch.nn as nn
import yaml

from src.data.dataloaders import (
    get_supervised_dataloaders,
)

from src.models.linear_probe import (
    build_linear_probe,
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


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INITIALIZATIONS = [
    "random",
    "imagenet",
    "simclr",
]

LABEL_FRACTIONS = [10, 25, 50, 100]

MAIN_SEEDS = [42, 123, 3407]

EXPECTED_TOTAL_PARAMETERS = 11_181_642
EXPECTED_TRAINABLE_PARAMETERS = 5_130
EXPECTED_FROZEN_PARAMETERS = 11_176_512

EXPECTED_TRAINING_SAMPLES = {
    10: 400,
    25: 1000,
    50: 2000,
    100: 4000,
}

EXPECTED_OUTPUT_DIRS = {
    "checkpoint_dir": "checkpoints/linear_probe",
    "metrics_dir": "results/metrics/linear_probe",
    "figures_dir": "results/figures/linear_probe",
    "logs_dir": "results/logs/linear_probe",
}


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Train a frozen-encoder linear probe."
        )
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/linear_probe.yaml",
    )

    parser.add_argument(
        "--initialization",
        choices=INITIALIZATIONS,
        default=None,
    )

    parser.add_argument(
        "--label-fraction",
        type=int,
        choices=LABEL_FRACTIONS,
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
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

    overrides = [
        (
            args.initialization,
            "model",
            "initialization",
        ),
        (
            args.label_fraction,
            "data",
            "label_fraction",
        ),
        (
            args.seed,
            "experiment",
            "seed",
        ),
        (
            args.epochs,
            "training",
            "epochs",
        ),
        (
            args.batch_size,
            "data",
            "batch_size",
        ),
        (
            args.num_workers,
            "data",
            "num_workers",
        ),
        (
            args.learning_rate,
            "training",
            "learning_rate",
        ),
    ]

    for value, section, key in overrides:

        if value is not None:

            config[section][key] = value

    config["experiment"]["pilot"] = (
        bool(args.pilot)
    )

    if args.pilot and args.epochs is None:

        config["training"]["epochs"] = 5

    return config


def validate_config(config):

    experiment = config["experiment"]
    data = config["data"]
    model = config["model"]
    training = config["training"]
    evaluation = config["evaluation"]
    output = config["output"]

    require(
        experiment["name"] == "linear_probe"
        and experiment["method"]
        == "frozen_encoder_linear_probing"
        and experiment["supplementary"] is True,
        "Invalid supplementary experiment metadata.",
    )

    require(
        type(experiment["seed"]) is int
        and experiment["seed"] >= 0,
        "Invalid experiment seed.",
    )

    require(
        data["dataset"] == "STL10"
        and data["image_size"] == 96
        and data["num_classes"] == 10
        and data["evaluation_split"] == "validation",
        "Invalid STL-10 evaluation protocol.",
    )

    require(
        data["label_fraction"] in LABEL_FRACTIONS,
        "Invalid label fraction.",
    )

    require(
        type(data["batch_size"]) is int
        and data["batch_size"] > 0,
        "Invalid batch size.",
    )

    require(
        type(data["num_workers"]) is int
        and data["num_workers"] >= 0,
        "Invalid worker count.",
    )

    require(
        model["architecture"] == "resnet18"
        and model["feature_dim"] == 512
        and model["classifier"] == "linear",
        "Invalid model architecture.",
    )

    require(
        model["initialization"]
        in INITIALIZATIONS,
        "Invalid encoder initialization.",
    )

    require(
        model["freeze_encoder"] is True
        and model["freeze_batch_norm"] is True,
        "Encoder freezing is mandatory.",
    )

    require(
        model["expected_total_parameters"]
        == EXPECTED_TOTAL_PARAMETERS
        and model["expected_trainable_parameters"]
        == EXPECTED_TRAINABLE_PARAMETERS
        and model["expected_frozen_parameters"]
        == EXPECTED_FROZEN_PARAMETERS,
        "Invalid parameter-count configuration.",
    )

    require(
        model["imagenet_weights"]
        == "IMAGENET1K_V1",
        "Unsupported ImageNet weights.",
    )

    require(
        model["simclr"]["encoder_checkpoint"]
        == (
            "checkpoints/"
            "simclr_b256_e50_seed42/"
            "encoder_final.pt"
        )
        and model["simclr"][
            "encoder_checkpoint_epoch"
        ] == 50,
        "Expected the verified SimCLR encoder.",
    )

    require(
        type(training["epochs"]) is int
        and training["epochs"] > 0,
        "Invalid epoch count.",
    )

    require(
        math.isfinite(training["learning_rate"])
        and training["learning_rate"] > 0,
        "Invalid learning rate.",
    )

    require(
        math.isfinite(
            training["min_learning_rate"]
        )
        and 0 <= training["min_learning_rate"]
        <= training["learning_rate"],
        "Invalid minimum learning rate.",
    )

    require(
        math.isfinite(training["weight_decay"])
        and training["weight_decay"] >= 0,
        "Invalid weight decay.",
    )

    require(
        training["optimizer"] == "adamw"
        and training["loss"] == "cross_entropy"
        and training["scheduler"]
        == "cosine_annealing"
        and training["selection_metric"]
        == "macro_f1",
        "Unsupported training configuration.",
    )

    require(
        type(
            training["early_stopping_patience"]
        ) is int
        and training[
            "early_stopping_patience"
        ] > 0,
        "Invalid early stopping patience.",
    )

    require(
        training[
            "verify_encoder_every_epoch"
        ] is True,
        "Epoch-level encoder verification is required.",
    )

    require(
        evaluation["official_test"] is False
        and evaluation[
            "verify_best_checkpoint"
        ] is True,
        "Invalid evaluation configuration.",
    )

    for key, expected in (
        EXPECTED_OUTPUT_DIRS.items()
    ):

        require(
            output[key] == expected,
            f"Unexpected output directory: {key}",
        )

    # Protect the fixed main experiment protocol.
    # Alternative configurations must use --pilot.

    if not experiment["pilot"]:

        require(
            experiment["seed"] in MAIN_SEEDS,
            "Unsupported main experiment seed.",
        )

        require(
            training["epochs"] == 50
            and data["batch_size"] == 64
            and data["num_workers"] == 0
            and training["learning_rate"] == 0.001
            and training["min_learning_rate"]
            == 0.000001
            and training["weight_decay"]
            == 0.0001
            and training[
                "early_stopping_patience"
            ] == 10,
            "Main experiment protocol mismatch. "
            "Use --pilot for exploratory configurations.",
        )


# ---------------------------------------------------------
# Output utilities
# ---------------------------------------------------------


def save_json(data, path):

    path = Path(path)

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(path)


def file_sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def create_output_directories(
    config,
    run_name,
):

    output = config["output"]

    directories = {
        "metrics": (
            PROJECT_ROOT
            / output["metrics_dir"]
            / run_name
        ),
        "checkpoints": (
            PROJECT_ROOT
            / output["checkpoint_dir"]
            / run_name
        ),
        "figures": (
            PROJECT_ROOT
            / output["figures_dir"]
            / run_name
        ),
        "logs": (
            PROJECT_ROOT
            / output["logs_dir"]
            / run_name
        ),
    }

    existing = [
        path
        for path in directories.values()
        if path.exists()
    ]

    if existing:

        raise FileExistsError(
            f"Experiment output already exists: "
            f"{run_name}. Existing files will "
            f"not be overwritten."
        )

    for path in directories.values():

        path.mkdir(
            parents=True,
            exist_ok=False,
        )

    return directories


# ---------------------------------------------------------
# Model initialization and encoder integrity
# ---------------------------------------------------------


def create_model(config):

    model_cfg = config["model"]

    initialization = (
        model_cfg["initialization"]
    )

    if initialization == "simclr":

        encoder_path = (
            PROJECT_ROOT
            / model_cfg["simclr"][
                "encoder_checkpoint"
            ]
        )

        model = build_linear_probe(
            initialization="simclr",
            num_classes=10,
            encoder_checkpoint_path=encoder_path,
            expected_epoch=50,
        )

    else:

        model = build_linear_probe(
            initialization=initialization,
            num_classes=10,
        )

    # Use the same classifier initialization
    # for all methods under the same seed,
    # independently of encoder construction.

    set_seed(
        config["experiment"]["seed"]
    )

    model.classifier.reset_parameters()

    model.verify_configuration()

    return model


def snapshot_encoder(model):

    return {
        name: tensor.detach().cpu().clone()
        for name, tensor
        in model.encoder.state_dict().items()
    }


def snapshot_classifier(model):

    return {
        name: tensor.detach().cpu().clone()
        for name, tensor
        in model.classifier.state_dict().items()
    }


def verify_encoder_integrity(
    model,
    original_state,
):

    model.verify_configuration()

    current_state = (
        model.encoder.state_dict()
    )

    require(
        set(current_state)
        == set(original_state),
        "Encoder state dictionary keys changed.",
    )

    for name, tensor in current_state.items():

        require(
            torch.equal(
                tensor.detach().cpu(),
                original_state[name],
            ),
            f"Frozen encoder tensor changed: {name}",
        )

    require(
        all(
            parameter.grad is None
            for parameter
            in model.encoder.parameters()
        ),
        "Frozen encoder contains gradients.",
    )

    return len(current_state)


def verify_classifier_updated(
    model,
    original_state,
):

    updated = []

    for name, tensor in (
        model.classifier.state_dict().items()
    ):

        current = tensor.detach().cpu()

        require(
            torch.isfinite(current).all().item(),
            f"Non-finite classifier tensor: {name}",
        )

        if not torch.equal(
            current,
            original_state[name],
        ):

            updated.append(name)

    require(
        set(updated) == {"weight", "bias"},
        "Classifier weights or bias did not update.",
    )

    return updated


def verify_optimizer_scope(
    model,
    optimizer,
):

    optimizer_parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]

    classifier_parameters = list(
        model.classifier.parameters()
    )

    require(
        {id(p) for p in optimizer_parameters}
        == {
            id(p)
            for p in classifier_parameters
        }
        and len(optimizer_parameters)
        == len(classifier_parameters),
        "Optimizer parameter isolation failed.",
    )

    require(
        sum(
            parameter.numel()
            for parameter in optimizer_parameters
        )
        == EXPECTED_TRAINABLE_PARAMETERS,
        "Unexpected optimizer parameter count.",
    )


# ---------------------------------------------------------
# Validation checkpoint verification
# ---------------------------------------------------------


def verify_best_checkpoint(
    checkpoint_path,
    model,
    config,
    original_encoder,
    original_classifier,
    expected_epoch,
    expected_metrics,
    val_loader,
    criterion,
    device,
):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    require(
        checkpoint["epoch"] == expected_epoch,
        "Best checkpoint epoch mismatch.",
    )

    require(
        checkpoint["config"] == config,
        "Best checkpoint configuration mismatch.",
    )

    # Reconstruct the model independently
    # rather than reuse its final training state.

    restored_model = create_model(config)

    restored_model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    restored_model = restored_model.to(device)

    restored_model.eval()

    verified_encoder_tensors = (
        verify_encoder_integrity(
            restored_model,
            original_encoder,
        )
    )

    verify_classifier_updated(
        restored_model,
        original_classifier,
    )

    reproduced_metrics = validate_one_epoch(
        model=restored_model,
        dataloader=val_loader,
        criterion=criterion,
        device=device,
        epoch=expected_epoch,
    )

    require(
        reproduced_metrics["num_samples"] == 1000,
        "Unexpected validation sample count.",
    )

    comparisons = {}

    metric_names = [
        "loss",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    ]

    for metric in metric_names:

        tolerance = (
            1e-4 if metric == "loss"
            else 1e-6
        )

        expected = float(
            expected_metrics[metric]
        )

        recorded = float(
            checkpoint["metrics"][metric]
        )

        actual = float(
            reproduced_metrics[metric]
        )

        require(
            all(
                math.isfinite(value)
                for value in [
                    expected,
                    recorded,
                    actual,
                ]
            ),
            f"Non-finite checkpoint metric: {metric}",
        )

        require(
            abs(expected - recorded)
            <= tolerance
            and abs(expected - actual)
            <= tolerance,
            f"Checkpoint metric mismatch: "
            f"{metric}. Expected {expected}, "
            f"received {actual}.",
        )

        comparisons[metric] = {
            "expected": expected,
            "checkpoint_value": recorded,
            "actual": actual,
            "absolute_difference": abs(
                expected - actual
            ),
            "tolerance": tolerance,
            "passed": True,
        }

    verify_encoder_integrity(
        restored_model,
        original_encoder,
    )

    return {
        "checkpoint_epoch": expected_epoch,
        "evaluation_split": "validation",
        "validation_samples": 1000,
        "verified_encoder_tensors":
            verified_encoder_tensors,
        "encoder_state_unchanged": True,
        "verified_metrics": len(comparisons),
        "metric_comparisons": comparisons,
        "test_evaluated": False,
        "status": "passed",
    }


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------


def main():

    args = parse_args()

    config = load_config(args)

    validate_config(config)

    experiment_cfg = config["experiment"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    training_cfg = config["training"]

    seed = experiment_cfg["seed"]

    initialization = (
        model_cfg["initialization"]
    )

    label_fraction = (
        data_cfg["label_fraction"]
    )

    epochs = training_cfg["epochs"]

    run_name = (
        f"linear_probe_{initialization}"
        f"_f{label_fraction}"
        f"_seed{seed}"
    )

    if experiment_cfg["pilot"]:

        run_name = f"pilot_{run_name}"

    set_seed(seed)

    device = get_device()

    encoder_path = None
    encoder_file_hash_before = None

    if initialization == "simclr":

        encoder_path = (
            PROJECT_ROOT
            / model_cfg["simclr"][
                "encoder_checkpoint"
            ]
        )

        require(
            encoder_path.is_file(),
            f"Missing SimCLR checkpoint: "
            f"{encoder_path}",
        )

        encoder_file_hash_before = (
            file_sha256(encoder_path)
        )

    # Prevent accidental reruns before training.

    for key, directory in (
        EXPECTED_OUTPUT_DIRS.items()
    ):

        path = (
            PROJECT_ROOT
            / directory
            / run_name
        )

        if path.exists():

            raise FileExistsError(
                f"Experiment already exists: {path}"
            )

    train_loader, val_loader = (
        get_supervised_dataloaders(
            label_fraction=label_fraction,
            batch_size=data_cfg["batch_size"],
            seed=seed,
            num_workers=data_cfg["num_workers"],
        )
    )

    require(
        len(train_loader.dataset)
        == EXPECTED_TRAINING_SAMPLES[
            label_fraction
        ],
        "Unexpected training subset size.",
    )

    require(
        len(val_loader.dataset) == 1000,
        "Unexpected validation subset size.",
    )

    model = create_model(config).to(device)

    model_configuration = (
        model.verify_configuration()
    )

    original_encoder = snapshot_encoder(model)

    original_classifier = (
        snapshot_classifier(model)
    )

    verified_encoder_tensors = (
        verify_encoder_integrity(
            model,
            original_encoder,
        )
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
    )

    verify_optimizer_scope(
        model,
        optimizer,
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

    directories = create_output_directories(
        config,
        run_name,
    )

    metrics_dir = directories["metrics"]

    checkpoint_dir = (
        directories["checkpoints"]
    )

    figures_dir = directories["figures"]

    logs_dir = directories["logs"]

    save_json(
        config,
        metrics_dir / "config.json",
    )

    logger = ExperimentLogger(
        output_dir=metrics_dir,
        tensorboard_dir=logs_dir,
    )

    print("=" * 75)
    print("CMP722 - Frozen Encoder Linear Probing")
    print("=" * 75)

    print(f"Experiment: {run_name}")

    print_device_info(device)

    print(f"Initialization: {initialization}")
    print(f"Seed: {seed}")
    print(f"Pilot: {experiment_cfg['pilot']}")
    print(f"Label fraction: {label_fraction}%")
    print(f"Maximum epochs: {epochs}")
    print(f"Batch size: {data_cfg['batch_size']}")

    print(
        f"Learning rate: "
        f"{training_cfg['learning_rate']}"
    )

    print(
        f"Training samples: "
        f"{len(train_loader.dataset):,}"
    )

    print(
        f"Validation samples: "
        f"{len(val_loader.dataset):,}"
    )

    print(
        f"Total parameters: "
        f"{EXPECTED_TOTAL_PARAMETERS:,}"
    )

    print(
        f"Trainable parameters: "
        f"{EXPECTED_TRAINABLE_PARAMETERS:,}"
    )

    print(
        f"Frozen parameters: "
        f"{EXPECTED_FROZEN_PARAMETERS:,}"
    )

    print("[PASS] Model configuration")
    print("[PASS] Initial encoder integrity")
    print("[PASS] Optimizer parameter isolation")
    print("[PASS] Training and validation subsets")
    print("Official test evaluation: Disabled")

    best_f1 = -float("inf")
    best_epoch = 0
    best_metrics = None

    epochs_without_improvement = 0

    stopped_early = False

    integrity_history = []

    synchronize_device(device)

    training_start = time.perf_counter()

    print("\nStarting linear probing...")
    print("-" * 75)

    try:

        for epoch in range(1, epochs + 1):

            current_lr = (
                optimizer.param_groups[0]["lr"]
            )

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

            require(
                train_metrics["num_samples"]
                == len(train_loader.dataset),
                "Training sample count mismatch.",
            )

            require(
                val_metrics["num_samples"] == 1000,
                "Validation sample count mismatch.",
            )

            for metric in [
                "loss",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
            ]:

                require(
                    math.isfinite(
                        train_metrics[metric]
                    )
                    and math.isfinite(
                        val_metrics[metric]
                    ),
                    f"Non-finite epoch metric: "
                    f"{metric}",
                )

            integrity_start = time.perf_counter()

            checked_tensors = (
                verify_encoder_integrity(
                    model,
                    original_encoder,
                )
            )

            integrity_seconds = (
                time.perf_counter()
                - integrity_start
            )

            integrity_history.append({
                "epoch": epoch,
                "verified_encoder_tensors":
                    checked_tensors,
                "encoder_state_unchanged": True,
                "encoder_gradients_absent": True,
                "encoder_eval_mode": True,
                "verification_seconds":
                    integrity_seconds,
                "status": "passed",
            })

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

            save_json(
                integrity_history,
                metrics_dir
                / "encoder_integrity_history.json",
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
                f"Time: {epoch_duration:.2f}s | "
                f"Encoder: PASS"
                f"{marker}"
            )

            if (
                epoch < epochs
                and epochs_without_improvement
                >= training_cfg[
                    "early_stopping_patience"
                ]
            ):

                stopped_early = True

                print("\nEarly stopping triggered.")

                break

    finally:

        logger.close()

    synchronize_device(device)

    total_training_seconds = (
        time.perf_counter() - training_start
    )

    history = logger.history

    require(
        len(history) > 0,
        "No completed training epochs.",
    )

    require(
        len(integrity_history) == len(history),
        "Incomplete encoder integrity history.",
    )

    require(
        best_epoch > 0
        and best_metrics is not None,
        "No valid best checkpoint.",
    )

    verify_encoder_integrity(
        model,
        original_encoder,
    )

    updated_classifier_tensors = (
        verify_classifier_updated(
            model,
            original_classifier,
        )
    )

    print("\n[PASS] Final encoder integrity")
    print("[PASS] Classifier parameter updates")

    verification_start = time.perf_counter()

    checkpoint_verification = (
        verify_best_checkpoint(
            checkpoint_path=(
                checkpoint_dir / "best.pt"
            ),
            model=model,
            config=config,
            original_encoder=original_encoder,
            original_classifier=original_classifier,
            expected_epoch=best_epoch,
            expected_metrics=best_metrics,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
        )
    )

    synchronize_device(device)

    verification_seconds = (
        time.perf_counter()
        - verification_start
    )

    checkpoint_verification[
        "duration_seconds"
    ] = verification_seconds

    save_json(
        checkpoint_verification,
        metrics_dir
        / "checkpoint_verification.json",
    )

    print("[PASS] Best checkpoint restoration")
    print("[PASS] Validation metrics reproduced (6/6)")

    encoder_file_hash_after = None

    if initialization == "simclr":

        encoder_file_hash_after = (
            file_sha256(encoder_path)
        )

        require(
            encoder_file_hash_before
            == encoder_file_hash_after,
            "Original SimCLR encoder file changed.",
        )

        print(
            "[PASS] Source SimCLR checkpoint "
            "SHA-256 unchanged"
        )

    plot_training_history(
        history=history,
        output_dir=figures_dir,
        experiment_name=run_name,
    )

    total_train_epoch_seconds = sum(
        row["train_duration_seconds"]
        for row in history
    )

    total_train_samples = sum(
        row["train_num_samples"]
        for row in history
    )

    result = {
        "experiment_name": run_name,
        "method":
            experiment_cfg["method"],
        "pilot":
            experiment_cfg["pilot"],
        "supplementary": True,
        "architecture": "resnet18",
        "initialization": initialization,
        "pretrained":
            initialization != "random",
        "encoder_frozen": True,
        "batch_norm_frozen": True,
        "classifier": "linear",
        "feature_dim": 512,
        "classifier_initialization_seed": seed,
        "device": str(device),
        "seed": seed,
        "label_fraction": label_fraction,
        "training_samples":
            len(train_loader.dataset),
        "validation_samples":
            len(val_loader.dataset),
        "parameters": {
            "total":
                EXPECTED_TOTAL_PARAMETERS,
            "trainable":
                EXPECTED_TRAINABLE_PARAMETERS,
            "frozen":
                EXPECTED_FROZEN_PARAMETERS,
        },
        "model_configuration":
            model_configuration,
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "early_stopping": stopped_early,
        "best_epoch": best_epoch,
        "selection_metric": "macro_f1",
        "best_validation_metrics": best_metrics,
        "total_training_seconds":
            total_training_seconds,
        "mean_train_epoch_seconds": (
            total_train_epoch_seconds
            / len(history)
        ),
        "mean_train_images_per_second": (
            total_train_samples
            / total_train_epoch_seconds
        ),
        "encoder_integrity_checks":
            len(integrity_history),
        "verified_encoder_state_tensors":
            verified_encoder_tensors,
        "encoder_integrity_verified": True,
        "encoder_integrity_verification_seconds": (
            sum(
                row["verification_seconds"]
                for row in integrity_history
            )
        ),
        "updated_classifier_tensors":
            updated_classifier_tensors,
        "checkpoint_verified": True,
        "checkpoint_metric_checks": 6,
        "checkpoint_verification_seconds":
            verification_seconds,
        "evaluation_split": "validation",
        "test_evaluated": False,
        "status": "completed",
    }

    if initialization == "imagenet":

        result["imagenet_weights"] = (
            "IMAGENET1K_V1"
        )

    if initialization == "simclr":

        result["encoder_checkpoint"] = (
            model_cfg["simclr"][
                "encoder_checkpoint"
            ]
        )

        result["encoder_checkpoint_epoch"] = 50

        result["encoder_checkpoint_sha256"] = (
            encoder_file_hash_before
        )

        result[
            "source_encoder_file_unchanged"
        ] = (
            encoder_file_hash_before
            == encoder_file_hash_after
        )

    save_json(
        result,
        metrics_dir / "summary.json",
    )

    print("\n" + "=" * 75)
    print("Linear probing completed.")
    print("=" * 75)

    print(f"Experiment: {run_name}")
    print(f"Initialization: {initialization}")
    print(f"Completed epochs: {len(history)}")
    print(f"Best epoch: {best_epoch}")

    print(
        f"Best validation accuracy: "
        f"{best_metrics['accuracy']:.4f}"
    )

    print(
        f"Best validation Macro F1: "
        f"{best_f1:.4f}"
    )

    print(
        f"Encoder integrity checks: "
        f"{len(integrity_history)}/{len(history)}"
    )

    print("Best checkpoint verification: 6/6")
    print("Encoder state unchanged: Yes")
    print("Batch Normalization unchanged: Yes")
    print("Classifier parameters updated: Yes")

    print(
        f"Total training time: "
        f"{total_training_seconds:.2f}s"
    )

    print(
        f"Checkpoint verification time: "
        f"{verification_seconds:.2f}s"
    )

    print("Evaluation split: Validation")
    print("Official test evaluated: No")
    print("Supplementary experiment: Yes")

    print(f"Metrics: {metrics_dir}")
    print(f"Checkpoints: {checkpoint_dir}")
    print(f"Figures: {figures_dir}")
    print(f"Logs: {logs_dir}")

    print("=" * 75)


if __name__ == "__main__":
    main()
