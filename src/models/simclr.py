
import torch
import torch.nn as nn

from src.models.resnet import (
    build_resnet18_encoder,
)


class ProjectionHead(nn.Module):
    """
    Nonlinear projection head used during
    contrastive self-supervised learning.
    """

    def __init__(
        self,
        input_dim=512,
        hidden_dim=512,
        output_dim=128,
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim,
                bias=False,
            ),

            nn.BatchNorm1d(hidden_dim),

            nn.ReLU(inplace=True),

            nn.Linear(
                hidden_dim,
                output_dim,
            ),
        )

    def forward(self, features):

        return self.network(features)


class SimCLR(nn.Module):
    """
    ResNet-18-based SimCLR model.

    The encoder is initialized from scratch.
    No ImageNet pretrained weights are used.
    """

    def __init__(
        self,
        feature_dim=512,
        projection_hidden_dim=512,
        projection_dim=128,
    ):

        super().__init__()

        if feature_dim != 512:
            raise ValueError(
                "ResNet-18 encoder produces "
                "512-dimensional features."
            )

        self.encoder = build_resnet18_encoder(
            pretrained=False,
        )

        self.projector = ProjectionHead(
            input_dim=feature_dim,
            hidden_dim=projection_hidden_dim,
            output_dim=projection_dim,
        )

        self.feature_dim = feature_dim
        self.projection_dim = projection_dim

    def encode(self, images):

        return self.encoder(images)

    def forward(self, images):

        features = self.encode(images)

        projections = self.projector(features)

        return features, projections


def build_simclr_model(
    projection_hidden_dim=512,
    projection_dim=128,
):

    return SimCLR(
        feature_dim=512,
        projection_hidden_dim=projection_hidden_dim,
        projection_dim=projection_dim,
    )
