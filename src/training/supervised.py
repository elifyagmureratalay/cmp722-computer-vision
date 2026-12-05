
import time

import torch

from tqdm import tqdm

from src.evaluation.metrics import (
    calculate_classification_metrics,
)

from src.utils.device import (
    synchronize_device,
)


def run_epoch(
    model,
    dataloader,
    criterion,
    device,
    optimizer=None,
    description="Epoch",
):

    is_training = optimizer is not None

    model.train(is_training)

    running_loss = 0.0
    total_samples = 0

    all_targets = []
    all_predictions = []

    synchronize_device(device)

    start_time = time.perf_counter()

    progress_bar = tqdm(
        dataloader,
        desc=description,
        leave=False,
    )

    with torch.set_grad_enabled(is_training):

        for images, labels in progress_bar:

            images = images.to(device)
            labels = labels.to(device)

            if is_training:

                optimizer.zero_grad(
                    set_to_none=True
                )

            logits = model(images)

            loss = criterion(
                logits,
                labels,
            )

            if not torch.isfinite(loss).item():

                raise FloatingPointError(
                    f"Non-finite loss detected: "
                    f"{loss.item()}"
                )

            if is_training:

                loss.backward()

                optimizer.step()

            batch_size = labels.size(0)

            loss_value = loss.item()

            running_loss += (
                loss_value * batch_size
            )

            total_samples += batch_size

            predictions = logits.argmax(
                dim=1
            )

            all_targets.extend(
                labels.detach().cpu().tolist()
            )

            all_predictions.extend(
                predictions.detach().cpu().tolist()
            )

            progress_bar.set_postfix(
                loss=f"{loss_value:.4f}"
            )

    synchronize_device(device)

    elapsed = (
        time.perf_counter() - start_time
    )

    if total_samples == 0:

        raise RuntimeError(
            "DataLoader produced no samples."
        )

    metrics = calculate_classification_metrics(
        y_true=all_targets,
        y_pred=all_predictions,
    )

    metrics.update({
        "loss": running_loss / total_samples,
        "num_samples": total_samples,
        "duration_seconds": elapsed,
        "images_per_second": (
            total_samples / elapsed
        ),
    })

    return metrics


def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    epoch,
):

    return run_epoch(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        optimizer=optimizer,
        description=f"Train {epoch:03d}",
    )


def validate_one_epoch(
    model,
    dataloader,
    criterion,
    device,
    epoch,
):

    return run_epoch(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        optimizer=None,
        description=f"Valid {epoch:03d}",
    )
