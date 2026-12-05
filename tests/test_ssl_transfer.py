
import pytest
import torch

from src.models.resnet import (
    build_resnet18_encoder,
    build_resnet18_classifier,
    count_parameters,
)

from src.models.ssl_transfer import (
    build_simclr_classifier,
)


@pytest.fixture
def encoder_checkpoint(tmp_path):

    torch.manual_seed(123)

    encoder = build_resnet18_encoder(
        pretrained=False,
    )

    path = tmp_path / "encoder_final.pt"

    checkpoint = {
        "architecture": "resnet18",
        "method": "simclr",
        "epoch": 50,
        "feature_dim": 512,
        "encoder_state_dict": encoder.state_dict(),
        "config": {},
    }

    torch.save(checkpoint, path)

    return path


def test_encoder_weights_loaded_exactly(
    encoder_checkpoint,
):

    model = build_simclr_classifier(
        encoder_checkpoint,
        expected_epoch=50,
    )

    checkpoint = torch.load(
        encoder_checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model_state = model.state_dict()

    for name, tensor in checkpoint[
        "encoder_state_dict"
    ].items():

        assert torch.equal(
            model_state[name],
            tensor,
        )


def test_classifier_head_preserved(
    encoder_checkpoint,
):

    torch.manual_seed(42)

    reference = build_resnet18_classifier(
        num_classes=10,
        pretrained=False,
    )

    torch.manual_seed(42)

    model = build_simclr_classifier(
        encoder_checkpoint,
        num_classes=10,
        expected_epoch=50,
    )

    assert torch.equal(
        reference.fc.weight,
        model.fc.weight,
    )

    assert torch.equal(
        reference.fc.bias,
        model.fc.bias,
    )


def test_all_parameters_trainable(
    encoder_checkpoint,
):

    model = build_simclr_classifier(
        encoder_checkpoint
    )

    parameters = count_parameters(model)

    assert parameters["total"] == 11181642

    assert (
        parameters["trainable"]
        == parameters["total"]
    )


def test_classifier_output_shape(
    encoder_checkpoint,
):

    model = build_simclr_classifier(
        encoder_checkpoint
    )

    model.eval()

    images = torch.randn(
        4, 3, 96, 96
    )

    with torch.no_grad():

        logits = model(images)

    assert logits.shape == (4, 10)

    assert torch.isfinite(logits).all()


def test_wrong_encoder_epoch_rejected(
    encoder_checkpoint,
):

    with pytest.raises(
        ValueError,
        match="Expected encoder epoch",
    ):

        build_simclr_classifier(
            encoder_checkpoint,
            expected_epoch=25,
        )


def test_missing_checkpoint_rejected(tmp_path):

    missing_path = (
        tmp_path / "missing.pt"
    )

    with pytest.raises(FileNotFoundError):

        build_simclr_classifier(
            missing_path
        )


def test_missing_encoder_weights_rejected(
    encoder_checkpoint,
):

    checkpoint = torch.load(
        encoder_checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    del checkpoint[
        "encoder_state_dict"
    ]["conv1.weight"]

    torch.save(
        checkpoint,
        encoder_checkpoint,
    )

    with pytest.raises(
        ValueError,
        match="Encoder state mismatch",
    ):

        build_simclr_classifier(
            encoder_checkpoint
        )


def test_invalid_method_rejected(
    encoder_checkpoint,
):

    checkpoint = torch.load(
        encoder_checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    checkpoint["method"] = "invalid"

    torch.save(
        checkpoint,
        encoder_checkpoint,
    )

    with pytest.raises(
        ValueError,
        match="Expected a SimCLR",
    ):

        build_simclr_classifier(
            encoder_checkpoint
        )


def test_nonfinite_weights_rejected(
    encoder_checkpoint,
):

    checkpoint = torch.load(
        encoder_checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    checkpoint[
        "encoder_state_dict"
    ]["conv1.weight"][0, 0, 0, 0] = float("nan")

    torch.save(
        checkpoint,
        encoder_checkpoint,
    )

    with pytest.raises(
        ValueError,
        match="Non-finite encoder tensor",
    ):

        build_simclr_classifier(
            encoder_checkpoint
        )
