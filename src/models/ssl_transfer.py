
from pathlib import Path

import torch

from src.models.resnet import (
    build_resnet18_classifier,
)


def build_simclr_classifier(
    encoder_checkpoint_path,
    num_classes=10,
    expected_epoch=None,
):
    """
    Build a ResNet-18 classifier initialized with
    a locally pretrained SimCLR encoder.

    The classification head is randomly initialized.

    All encoder and classification head parameters
    remain trainable for full fine-tuning.
    """

    checkpoint_path = Path(
        encoder_checkpoint_path
    )

    if not checkpoint_path.is_file():

        raise FileNotFoundError(
            f"Missing SimCLR encoder checkpoint: "
            f"{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["architecture"] != "resnet18":

        raise ValueError(
            "Expected a ResNet-18 encoder."
        )

    if checkpoint["method"] != "simclr":

        raise ValueError(
            "Expected a SimCLR encoder checkpoint."
        )

    if checkpoint["feature_dim"] != 512:

        raise ValueError(
            "Expected 512-dimensional features."
        )

    if expected_epoch is not None:

        if checkpoint["epoch"] != expected_epoch:

            raise ValueError(
                f"Expected encoder epoch "
                f"{expected_epoch}, but received "
                f"{checkpoint['epoch']}."
            )

    encoder_state = checkpoint[
        "encoder_state_dict"
    ]

    # Initialize the downstream architecture.
    # No ImageNet weights are loaded.

    model = build_resnet18_classifier(
        num_classes=num_classes,
        pretrained=False,
    )

    classifier_state_before = {
        name: tensor.detach().clone()
        for name, tensor
        in model.fc.state_dict().items()
    }

    expected_encoder_keys = {
        name
        for name in model.state_dict()
        if not name.startswith("fc.")
    }

    received_encoder_keys = set(
        encoder_state.keys()
    )

    if received_encoder_keys != expected_encoder_keys:

        missing = (
            expected_encoder_keys
            - received_encoder_keys
        )

        unexpected = (
            received_encoder_keys
            - expected_encoder_keys
        )

        raise ValueError(
            f"Encoder state mismatch. "
            f"Missing keys: {sorted(missing)}. "
            f"Unexpected keys: {sorted(unexpected)}."
        )

    for name, tensor in encoder_state.items():

        if not torch.isfinite(tensor).all():

            raise ValueError(
                f"Non-finite encoder tensor: {name}"
            )

    # Preserve the randomly initialized classifier.

    load_result = model.load_state_dict(
        encoder_state,
        strict=False,
    )

    if set(load_result.missing_keys) != {
        "fc.weight",
        "fc.bias",
    }:

        raise RuntimeError(
            f"Unexpected missing keys: "
            f"{load_result.missing_keys}"
        )

    if load_result.unexpected_keys:

        raise RuntimeError(
            f"Unexpected state keys: "
            f"{load_result.unexpected_keys}"
        )

    # Verify that the encoder was loaded exactly.

    loaded_state = model.state_dict()

    for name, tensor in encoder_state.items():

        if not torch.equal(
            loaded_state[name],
            tensor,
        ):

            raise RuntimeError(
                f"Encoder loading verification "
                f"failed for {name}."
            )

    # Verify that the classification head
    # was not overwritten.

    for name, tensor in model.fc.state_dict().items():

        if not torch.equal(
            tensor,
            classifier_state_before[name],
        ):

            raise RuntimeError(
                "Classification head was overwritten."
            )

    # Enable full fine-tuning.

    for parameter in model.parameters():

        parameter.requires_grad = True

    return model
