
from pathlib import Path
import json

from torch.utils.data import Subset
from torchvision.datasets import STL10

from src.data.transforms import (
    TwoViewTransform,
    get_supervised_train_transform,
    get_evaluation_transform,
    get_simclr_transform,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

ALLOWED_FRACTIONS = (10, 25, 50, 100)


def load_indices(filename):
    """Load reproducible indices from a JSON file."""

    path = SPLITS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Split file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        indices = json.load(file)

    if not isinstance(indices, list):
        raise ValueError(
            f"Invalid index file: {path}"
        )

    if len(indices) != len(set(indices)):
        raise ValueError(
            f"Duplicate indices in: {path}"
        )

    return indices


def create_indexed_dataset(
    official_split,
    index_filename,
    transform,
):

    dataset = STL10(
        root=str(DATA_DIR),
        split=official_split,
        transform=transform,
        download=False,
    )

    indices = load_indices(index_filename)

    if not indices:
        raise ValueError("Empty dataset split.")

    if min(indices) < 0 or max(indices) >= len(dataset):
        raise ValueError("Dataset index out of bounds.")

    return Subset(dataset, indices)


def get_train_dataset(
    label_fraction=100,
):

    if label_fraction not in ALLOWED_FRACTIONS:
        raise ValueError(
            f"Invalid label fraction: {label_fraction}"
        )

    return create_indexed_dataset(
        official_split="train",
        index_filename=(
            f"train_{label_fraction}_percent.json"
        ),
        transform=get_supervised_train_transform(),
    )


def get_validation_dataset():

    return create_indexed_dataset(
        official_split="train",
        index_filename="val_indices.json",
        transform=get_evaluation_transform(),
    )


def get_test_dataset():

    return create_indexed_dataset(
        official_split="test",
        index_filename="test_indices.json",
        transform=get_evaluation_transform(),
    )


def get_ssl_dataset():

    transform = TwoViewTransform(
        get_simclr_transform()
    )

    return create_indexed_dataset(
        official_split="unlabeled",
        index_filename="unlabeled_indices.json",
        transform=transform,
    )
