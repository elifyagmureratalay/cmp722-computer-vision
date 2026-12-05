
import torch

from src.models.simclr import (
    build_simclr_model,
)

from src.losses.contrastive import (
    NTXentLoss,
)


def test_simclr_output_shapes():

    model = build_simclr_model()

    model.eval()

    images = torch.randn(
        4, 3, 96, 96
    )

    with torch.no_grad():

        features, projections = model(
            images
        )

    assert features.shape == (4, 512)
    assert projections.shape == (4, 128)

    assert torch.isfinite(features).all()
    assert torch.isfinite(projections).all()


def test_encoder_feature_extraction():

    model = build_simclr_model()

    model.eval()

    images = torch.randn(
        2, 3, 96, 96
    )

    with torch.no_grad():

        features = model.encode(images)

    assert features.shape == (2, 512)


def test_configurable_projection_dimension():

    model = build_simclr_model(
        projection_dim=64
    )

    model.eval()

    images = torch.randn(
        2, 3, 96, 96
    )

    with torch.no_grad():

        _, projections = model(images)

    assert projections.shape == (2, 64)


def test_simclr_backward_pass():

    model = build_simclr_model()

    model.train()

    images = torch.randn(
        4, 3, 96, 96
    )

    criterion = NTXentLoss()

    _, projections = model(images)

    z1, z2 = projections.chunk(
        2, dim=0
    )

    loss = criterion(z1, z2)

    loss.backward()

    encoder_gradient = (
        model.encoder.conv1.weight.grad
    )

    projector_gradient = (
        model.projector.network[0].weight.grad
    )

    assert encoder_gradient is not None
    assert projector_gradient is not None

    assert torch.isfinite(
        encoder_gradient
    ).all()

    assert torch.isfinite(
        projector_gradient
    ).all()


def test_all_parameters_trainable():

    model = build_simclr_model()

    assert all(
        parameter.requires_grad
        for parameter in model.parameters()
    )
