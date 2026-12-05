
import torch

from src.models.resnet import (
    build_resnet18_classifier,
    build_resnet18_encoder,
    count_parameters,
)


def test_classifier_output_shape():

    model = build_resnet18_classifier(
        pretrained=False
    )

    model.eval()

    inputs = torch.randn(
        2, 3, 96, 96
    )

    with torch.no_grad():

        outputs = model(inputs)

    assert outputs.shape == (2, 10)

    assert torch.isfinite(outputs).all()


def test_encoder_output_shape():

    encoder = build_resnet18_encoder(
        pretrained=False
    )

    encoder.eval()

    inputs = torch.randn(
        2, 3, 96, 96
    )

    with torch.no_grad():

        features = encoder(inputs)

    assert features.shape == (2, 512)

    assert torch.isfinite(features).all()


def test_classifier_parameter_count():

    model = build_resnet18_classifier(
        pretrained=False
    )

    counts = count_parameters(model)

    assert counts["total"] == 11181642

    assert (
        counts["trainable"]
        == counts["total"]
    )
