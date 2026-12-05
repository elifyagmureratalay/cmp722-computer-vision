
import time

import torch

from tqdm import tqdm

from src.utils.device import (
    synchronize_device,
)


def train_ssl_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    epoch,
    max_steps=None,
):

    model.train()

    running_loss = 0.0
    total_samples = 0
    total_steps = 0

    synchronize_device(device)

    start_time = time.perf_counter()

    progress_bar = tqdm(
        dataloader,
        desc=f"SSL Epoch {epoch:03d}",
        leave=False,
        total=(
            min(len(dataloader), max_steps)
            if max_steps is not None
            else len(dataloader)
        ),
    )

    for views, _ in progress_bar:

        view_one, view_two = views

        view_one = view_one.to(device)
        view_two = view_two.to(device)

        batch_size = view_one.shape[0]

        # Process both augmented views
        # through the shared encoder.
        images = torch.cat(
            [view_one, view_two],
            dim=0,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        _, projections = model(images)

        z1, z2 = torch.split(
            projections,
            batch_size,
            dim=0,
        )

        loss = criterion(z1, z2)

        if not torch.isfinite(loss).item():

            raise FloatingPointError(
                "Non-finite SSL loss detected."
            )

        loss.backward()

        optimizer.step()

        loss_value = loss.item()

        running_loss += (
            loss_value * batch_size
        )

        total_samples += batch_size
        total_steps += 1

        progress_bar.set_postfix(
            loss=f"{loss_value:.4f}"
        )

        if (
            max_steps is not None
            and total_steps >= max_steps
        ):

            break

    synchronize_device(device)

    elapsed = (
        time.perf_counter() - start_time
    )

    if total_samples == 0:

        raise RuntimeError(
            "SSL DataLoader produced no samples."
        )

    return {
        "loss": running_loss / total_samples,

        "num_samples": total_samples,

        "num_views": total_samples * 2,

        "num_steps": total_steps,

        "duration_seconds": elapsed,

        "images_per_second": (
            total_samples / elapsed
        ),

        "views_per_second": (
            total_samples * 2 / elapsed
        ),

        "mean_step_seconds": (
            elapsed / total_steps
        ),
    }
