
import pytest

import torch
import torch.nn as nn

from src.utils.ssl_checkpoint import (
    save_ssl_checkpoint,
    load_ssl_checkpoint,
)


def create_training_objects():

    model = nn.Linear(4, 2)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=10,
        )
    )

    return model, optimizer, scheduler


def train_step(model, optimizer, scheduler):

    x = torch.ones(3, 4)

    optimizer.zero_grad()

    loss = model(x).square().mean()

    loss.backward()

    optimizer.step()
    scheduler.step()

    return float(loss.item())


def test_ssl_checkpoint_roundtrip(tmp_path):

    model, optimizer, scheduler = (
        create_training_objects()
    )

    loss = train_step(
        model,
        optimizer,
        scheduler,
    )

    config = {
        "training": {
            "epochs": 10
        }
    }

    history = [
        {
            "epoch": 1,
            "loss": loss,
        }
    ]

    path = tmp_path / "last.pt"

    save_ssl_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        config=config,
        history=history,
        best_loss=loss,
        best_epoch=1,
        total_training_seconds=1.0,
    )

    restored_model, restored_optimizer, restored_scheduler = (
        create_training_objects()
    )

    checkpoint = load_ssl_checkpoint(
        path=path,
        model=restored_model,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        expected_config=config,
    )

    assert checkpoint["epoch"] == 1
    assert checkpoint["history"] == history

    for original, restored in zip(
        model.parameters(),
        restored_model.parameters(),
    ):

        assert torch.equal(
            original,
            restored,
        )

    assert (
        optimizer.param_groups[0]["lr"]
        == restored_optimizer.param_groups[0]["lr"]
    )

    assert (
        scheduler.state_dict()
        == restored_scheduler.state_dict()
    )


def test_resume_matches_continuous_training(tmp_path):

    torch.manual_seed(42)

    model, optimizer, scheduler = (
        create_training_objects()
    )

    loss = train_step(
        model,
        optimizer,
        scheduler,
    )

    path = tmp_path / "last.pt"

    save_ssl_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        config={},
        history=[
            {
                "epoch": 1,
                "loss": loss,
            }
        ],
        best_loss=loss,
        best_epoch=1,
        total_training_seconds=1.0,
    )

    train_step(
        model,
        optimizer,
        scheduler,
    )

    resumed_model, resumed_optimizer, resumed_scheduler = (
        create_training_objects()
    )

    load_ssl_checkpoint(
        path=path,
        model=resumed_model,
        optimizer=resumed_optimizer,
        scheduler=resumed_scheduler,
        expected_config={},
    )

    train_step(
        resumed_model,
        resumed_optimizer,
        resumed_scheduler,
    )

    for original, restored in zip(
        model.parameters(),
        resumed_model.parameters(),
    ):

        assert torch.allclose(
            original,
            restored,
            atol=1e-7,
            rtol=1e-6,
        )


def test_resume_rejects_config_mismatch(tmp_path):

    model, optimizer, scheduler = (
        create_training_objects()
    )

    path = tmp_path / "last.pt"

    save_ssl_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        config={"batch_size": 256},
        history=[],
        best_loss=5.0,
        best_epoch=1,
        total_training_seconds=1.0,
    )

    with pytest.raises(
        ValueError,
        match="configuration",
    ):

        load_ssl_checkpoint(
            path=path,
            model=model,
            expected_config={
                "batch_size": 128
            },
        )


def test_checkpoint_atomic_write(tmp_path):

    model, optimizer, scheduler = (
        create_training_objects()
    )

    path = tmp_path / "last.pt"

    save_ssl_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        config={},
        history=[],
        best_loss=5.0,
        best_epoch=1,
        total_training_seconds=1.0,
    )

    assert path.exists()

    assert not (
        tmp_path / "last.pt.tmp"
    ).exists()
