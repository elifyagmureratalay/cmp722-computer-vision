
import random

import numpy as np
import torch

from torch.utils.data import DataLoader

from src.data.datasets import (
    get_train_dataset,
    get_validation_dataset,
    get_test_dataset,
    get_ssl_dataset,
)


def seed_worker(worker_id):
    """Initialize DataLoader worker random states."""

    worker_seed = torch.initial_seed() % (2 ** 32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloader(
    dataset,
    batch_size,
    shuffle,
    seed=42,
    num_workers=0,
    drop_last=False,
):

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=seed_worker,
        persistent_workers=num_workers > 0,
    )


def get_supervised_dataloaders(
    label_fraction=100,
    batch_size=64,
    seed=42,
    num_workers=0,
):

    train_loader = create_dataloader(
        dataset=get_train_dataset(
            label_fraction
        ),
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        num_workers=num_workers,
    )

    val_loader = create_dataloader(
        dataset=get_validation_dataset(),
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
        num_workers=num_workers,
    )

    return train_loader, val_loader


def get_test_dataloader(
    batch_size=64,
    seed=42,
    num_workers=0,
):

    return create_dataloader(
        dataset=get_test_dataset(),
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
        num_workers=num_workers,
    )


def get_ssl_dataloader(
    batch_size=128,
    seed=42,
    num_workers=0,
):

    if batch_size < 2:
        raise ValueError(
            "SimCLR requires at least two images "
            "per batch."
        )

    return create_dataloader(
        dataset=get_ssl_dataset(),
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        num_workers=num_workers,
        drop_last=True,
    )
