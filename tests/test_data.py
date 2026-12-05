
import pytest
import torch

from src.data.datasets import (
    load_indices,
    get_validation_dataset,
)


@pytest.mark.parametrize(
    "fraction,expected_size",
    [
        (10, 400),
        (25, 1000),
        (50, 2000),
        (100, 4000),
    ],
)
def test_labeled_subset_size(
    fraction,
    expected_size,
):

    indices = load_indices(
        f"train_{fraction}_percent.json"
    )

    assert len(indices) == expected_size

    assert len(indices) == len(set(indices))


def test_train_validation_disjoint():

    train_indices = set(
        load_indices("train_indices.json")
    )

    val_indices = set(
        load_indices("val_indices.json")
    )

    assert not train_indices & val_indices

    assert len(train_indices) == 4000

    assert len(val_indices) == 1000


def test_nested_training_subsets():

    subsets = [
        set(
            load_indices(
                f"train_{fraction}_percent.json"
            )
        )
        for fraction in [10, 25, 50, 100]
    ]

    assert (
        subsets[0]
        <= subsets[1]
        <= subsets[2]
        <= subsets[3]
    )

    assert subsets[3] == set(
        load_indices("train_indices.json")
    )


def test_clean_ssl_indices():

    indices = load_indices(
        "unlabeled_indices.json"
    )

    assert len(indices) == 87447

    assert len(indices) == len(set(indices))

    assert min(indices) >= 0

    assert max(indices) < 100000


def test_validation_transform_deterministic():

    dataset = get_validation_dataset()

    image_one, label_one = dataset[0]

    image_two, label_two = dataset[0]

    assert torch.equal(
        image_one,
        image_two,
    )

    assert label_one == label_two
