
import torch.nn as nn

from torchvision.models import (
    resnet18,
    ResNet18_Weights,
)


NUM_CLASSES = 10
FEATURE_DIM = 512


def build_resnet18_classifier(
    num_classes=NUM_CLASSES,
    pretrained=False,
):
    """Build a standard ResNet-18 classifier."""

    if pretrained:

        weights = (
            ResNet18_Weights.IMAGENET1K_V1
        )

    else:

        weights = None

    model = resnet18(weights=weights)

    input_features = model.fc.in_features

    model.fc = nn.Linear(
        input_features,
        num_classes,
    )

    return model


def build_resnet18_encoder(
    pretrained=False,
):
    """Build ResNet-18 without classification head."""

    if pretrained:

        weights = (
            ResNet18_Weights.IMAGENET1K_V1
        )

    else:

        weights = None

    model = resnet18(weights=weights)

    model.fc = nn.Identity()

    return model


def count_parameters(model):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total": total_parameters,
        "trainable": trainable_parameters,
    }
