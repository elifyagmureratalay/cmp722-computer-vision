
import math

import pytest

import torch

from src.losses.contrastive import (
    NTXentLoss,
)


def test_loss_is_scalar_and_finite():

    criterion = NTXentLoss(
        temperature=0.5
    )

    z1 = torch.randn(8, 128)
    z2 = torch.randn(8, 128)

    loss = criterion(z1, z2)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0


def test_uniform_similarity_expected_loss():

    batch_size = 4

    z1 = torch.ones(
        batch_size, 128
    )

    z2 = torch.ones(
        batch_size, 128
    )

    criterion = NTXentLoss(
        temperature=0.5
    )

    loss = criterion(z1, z2)

    expected = math.log(
        2 * batch_size - 1
    )

    assert loss.item() == pytest.approx(
        expected,
        abs=1e-5,
    )


def test_positive_alignment_reduces_loss():

    criterion = NTXentLoss(
        temperature=0.5
    )

    z1 = torch.eye(8)

    aligned = z1.clone()

    misaligned = torch.roll(
        z1,
        shifts=1,
        dims=0,
    )

    aligned_loss = criterion(
        z1,
        aligned,
    )

    misaligned_loss = criterion(
        z1,
        misaligned,
    )

    assert aligned_loss < misaligned_loss


def test_loss_symmetry():

    torch.manual_seed(42)

    z1 = torch.randn(8, 128)
    z2 = torch.randn(8, 128)

    criterion = NTXentLoss()

    loss_one = criterion(z1, z2)
    loss_two = criterion(z2, z1)

    assert loss_one.item() == pytest.approx(
        loss_two.item(),
        abs=1e-6,
    )


def test_finite_gradients():

    z1 = torch.randn(
        8, 128,
        requires_grad=True,
    )

    z2 = torch.randn(
        8, 128,
        requires_grad=True,
    )

    criterion = NTXentLoss()

    loss = criterion(z1, z2)

    loss.backward()

    assert z1.grad is not None
    assert z2.grad is not None

    assert torch.isfinite(z1.grad).all()
    assert torch.isfinite(z2.grad).all()


@pytest.mark.parametrize(
    "temperature",
    [0, -0.5, float("nan"), float("inf")],
)
def test_invalid_temperature(temperature):

    with pytest.raises(ValueError):

        NTXentLoss(
            temperature=temperature
        )


def test_mismatched_shapes():

    criterion = NTXentLoss()

    with pytest.raises(ValueError):

        criterion(
            torch.randn(8, 128),
            torch.randn(4, 128),
        )


def test_single_image_batch():

    criterion = NTXentLoss()

    with pytest.raises(ValueError):

        criterion(
            torch.randn(1, 128),
            torch.randn(1, 128),
        )
