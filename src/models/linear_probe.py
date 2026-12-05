
import torch
import torch.nn as nn

from src.models.resnet import (
    NUM_CLASSES,
    FEATURE_DIM,
    build_resnet18_encoder,
    count_parameters,
)

from src.models.ssl_transfer import (
    build_simclr_classifier,
)


SUPPORTED_INITIALIZATIONS = (
    "random",
    "imagenet",
    "simclr",
)

EXPECTED_ENCODER_PARAMETERS = 11_176_512


class LinearProbe(nn.Module):
    """
    Frozen ResNet-18 encoder followed by a
    trainable linear classification head.

    The encoder remains in evaluation mode,
    including all Batch Normalization layers,
    throughout linear probing.
    """

    def __init__(
        self,
        encoder,
        num_classes=NUM_CLASSES,
        feature_dim=FEATURE_DIM,
    ):

        super().__init__()

        if num_classes < 2:
            raise ValueError(
                "num_classes must be at least 2."
            )

        if feature_dim != FEATURE_DIM:
            raise ValueError(
                "Expected 512-dimensional features."
            )

        self.encoder = encoder
        self.feature_dim = feature_dim
        self.num_classes = num_classes

        # Freeze all encoder parameters.

        self.encoder.requires_grad_(False)

        # Freeze Batch Normalization behavior.

        self.encoder.eval()

        # Create a new trainable linear classifier.

        self.classifier = nn.Linear(
            feature_dim,
            num_classes,
        )

        self.classifier.requires_grad_(True)

        self.verify_configuration()

    def train(self, mode=True):
        """
        Override the default training-mode behavior.

        Calling model.train() must not switch
        the frozen encoder back to training mode.
        """

        super().train(mode)

        self.encoder.eval()

        return self

    def extract_features(self, images):
        """
        Extract fixed encoder representations
        without constructing a gradient graph.
        """

        with torch.no_grad():

            features = self.encoder(images)

        if (
            features.ndim != 2
            or features.shape[1]
            != self.feature_dim
        ):

            raise RuntimeError(
                f"Unexpected encoder output shape: "
                f"{tuple(features.shape)}."
            )

        return features

    def forward(self, images):

        features = self.extract_features(images)

        logits = self.classifier(features)

        return logits

    def verify_configuration(self):
        """
        Verify parameter counts, freezing,
        and encoder evaluation mode.
        """

        parameter_counts = count_parameters(self)

        expected_classifier_parameters = (
            self.feature_dim
            * self.num_classes
            + self.num_classes
        )

        expected_total_parameters = (
            EXPECTED_ENCODER_PARAMETERS
            + expected_classifier_parameters
        )

        if (
            parameter_counts["total"]
            != expected_total_parameters
        ):

            raise RuntimeError(
                "Unexpected total parameter count."
            )

        if (
            parameter_counts["trainable"]
            != expected_classifier_parameters
        ):

            raise RuntimeError(
                "Unexpected trainable parameter count."
            )

        for name, parameter in (
            self.encoder.named_parameters()
        ):

            if parameter.requires_grad:

                raise RuntimeError(
                    f"Encoder parameter is not frozen: "
                    f"{name}"
                )

        for name, parameter in (
            self.classifier.named_parameters()
        ):

            if not parameter.requires_grad:

                raise RuntimeError(
                    f"Classifier parameter is frozen: "
                    f"{name}"
                )

        for name, module in (
            self.encoder.named_modules()
        ):

            if module.training:

                raise RuntimeError(
                    f"Encoder module is in training mode: "
                    f"{name}"
                )

        return {
            "total_parameters":
                parameter_counts["total"],
            "trainable_parameters":
                parameter_counts["trainable"],
            "frozen_parameters": (
                parameter_counts["total"]
                - parameter_counts["trainable"]
            ),
            "feature_dim": self.feature_dim,
            "num_classes": self.num_classes,
            "encoder_frozen": True,
            "encoder_eval_mode": True,
            "classifier_trainable": True,
        }


def build_linear_probe(
    initialization,
    num_classes=NUM_CLASSES,
    encoder_checkpoint_path=None,
    expected_epoch=None,
):
    """
    Build a linear probe using one of three
    frozen encoder initializations:

    - random
    - imagenet
    - simclr
    """

    if initialization not in SUPPORTED_INITIALIZATIONS:

        raise ValueError(
            f"Unsupported initialization: "
            f"{initialization}. "
            f"Expected one of "
            f"{SUPPORTED_INITIALIZATIONS}."
        )

    if initialization != "simclr":

        if (
            encoder_checkpoint_path is not None
            or expected_epoch is not None
        ):

            raise ValueError(
                "SimCLR checkpoint arguments are only "
                "valid for SimCLR initialization."
            )

    # Method A: Random frozen encoder.

    if initialization == "random":

        encoder = build_resnet18_encoder(
            pretrained=False,
        )

    # Method B: ImageNet frozen encoder.

    elif initialization == "imagenet":

        encoder = build_resnet18_encoder(
            pretrained=True,
        )

    # Method C: SimCLR frozen encoder.

    else:

        if encoder_checkpoint_path is None:

            raise ValueError(
                "SimCLR initialization requires "
                "an encoder checkpoint."
            )

        encoder = build_simclr_classifier(
            encoder_checkpoint_path=(
                encoder_checkpoint_path
            ),
            num_classes=num_classes,
            expected_epoch=expected_epoch,
        )

        # Remove the temporary classification head
        # while retaining the verified SSL encoder.

        encoder.fc = nn.Identity()

    model = LinearProbe(
        encoder=encoder,
        num_classes=num_classes,
        feature_dim=FEATURE_DIM,
    )

    return model
