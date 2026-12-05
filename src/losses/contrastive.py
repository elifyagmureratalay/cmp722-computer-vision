
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled
    Cross-Entropy Loss for SimCLR.

    Inputs:
        z1: [batch_size, projection_dim]
        z2: [batch_size, projection_dim]

    Returns:
        Scalar contrastive loss.
    """

    def __init__(self, temperature=0.5):

        super().__init__()

        if (
            not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError(
                "Temperature must be finite "
                "and positive."
            )

        self.temperature = float(temperature)

    def forward(self, z1, z2):

        if z1.ndim != 2 or z2.ndim != 2:

            raise ValueError(
                "Expected two-dimensional "
                "projection tensors."
            )

        if z1.shape != z2.shape:

            raise ValueError(
                "Projection shapes must match."
            )

        batch_size = z1.shape[0]

        if batch_size < 2:

            raise ValueError(
                "NT-Xent requires at least "
                "two original images."
            )

        z = torch.cat(
            [z1, z2],
            dim=0,
        )

        z = F.normalize(
            z,
            p=2,
            dim=1,
        )

        logits = (
            torch.matmul(z, z.T)
            / self.temperature
        )

        total_views = 2 * batch_size

        diagonal_mask = torch.eye(
            total_views,
            dtype=torch.bool,
            device=z.device,
        )

        # Exclude self-similarity.
        logits = logits.masked_fill(
            diagonal_mask,
            float("-inf"),
        )

        # Positive pair:
        # i -> i + N for first view
        # i -> i - N for second view
        targets = (
            torch.arange(
                total_views,
                device=z.device,
            )
            + batch_size
        ) % total_views

        loss = F.cross_entropy(
            logits,
            targets,
        )

        return loss
