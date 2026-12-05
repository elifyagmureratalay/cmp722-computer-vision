
from pathlib import Path

import torch


def save_ssl_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    config,
    history,
    best_loss,
    best_epoch,
    total_training_seconds,
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "format_version": 1,

        "epoch": epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "config": config,

        "history": history,

        "best_loss": best_loss,

        "best_epoch": best_epoch,

        "total_training_seconds":
            total_training_seconds,
    }

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(
        checkpoint,
        temporary_path,
    )

    temporary_path.replace(path)


def load_ssl_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    expected_config=None,
):

    checkpoint = torch.load(
        Path(path),
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["format_version"] != 1:

        raise ValueError(
            "Unsupported SSL checkpoint format."
        )

    if expected_config is not None:

        if checkpoint["config"] != expected_config:

            raise ValueError(
                "Checkpoint configuration does not "
                "match the requested experiment."
            )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    if optimizer is not None:

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    if scheduler is not None:

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

    return checkpoint


def export_ssl_encoder(
    path,
    model,
    epoch,
    config,
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    encoder_checkpoint = {
        "architecture": "resnet18",

        "method": "simclr",

        "epoch": epoch,

        "feature_dim": 512,

        "encoder_state_dict": {
            name: tensor.detach().cpu()
            for name, tensor
            in model.encoder.state_dict().items()
        },

        "config": config,
    }

    torch.save(
        encoder_checkpoint,
        temporary_path,
    )

    temporary_path.replace(path)
