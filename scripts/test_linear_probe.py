
from pathlib import Path
import gc
import json

import torch
import torch.nn as nn

from src.models.linear_probe import (
    build_linear_probe,
)

from src.data.dataloaders import (
    get_supervised_dataloaders,
)

from src.utils.device import (
    get_device,
    synchronize_device,
)

from src.utils.seed import set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ENCODER_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "simclr_b256_e50_seed42"
    / "encoder_final.pt"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "linear_probe_smoke_test.json"
)

INITIALIZATIONS = [
    "random",
    "imagenet",
    "simclr",
]

SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

EXPECTED_TOTAL_PARAMETERS = 11_181_642
EXPECTED_TRAINABLE_PARAMETERS = 5_130
EXPECTED_FROZEN_PARAMETERS = 11_176_512


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def snapshot_state(module):

    return {
        name: tensor.detach().cpu().clone()
        for name, tensor
        in module.state_dict().items()
    }


def verify_state_unchanged(
    module,
    original_state,
):

    current_state = module.state_dict()

    require(
        set(current_state)
        == set(original_state),
        "State dictionary keys changed.",
    )

    for name, tensor in current_state.items():

        require(
            torch.equal(
                tensor.detach().cpu(),
                original_state[name],
            ),
            f"Frozen encoder state changed: {name}",
        )

    return len(current_state)


def verify_batch_norm_buffers(
    model,
    original_state,
):

    verified_buffers = 0

    for module_name, module in (
        model.encoder.named_modules()
    ):

        if isinstance(
            module,
            nn.BatchNorm2d,
        ):

            require(
                not module.training,
                f"Batch Normalization module "
                f"is in training mode: {module_name}",
            )

            for buffer_name, buffer in (
                module.named_buffers(
                    recurse=False
                )
            ):

                full_name = (
                    f"{module_name}.{buffer_name}"
                    if module_name
                    else buffer_name
                )

                require(
                    torch.equal(
                        buffer.detach().cpu(),
                        original_state[full_name],
                    ),
                    f"Batch Normalization buffer "
                    f"changed: {full_name}",
                )

                verified_buffers += 1

    require(
        verified_buffers > 0,
        "No Batch Normalization buffers verified.",
    )

    return verified_buffers


def create_model(initialization):

    set_seed(SEED)

    if initialization == "simclr":

        return build_linear_probe(
            initialization="simclr",
            num_classes=10,
            encoder_checkpoint_path=ENCODER_CHECKPOINT,
            expected_epoch=50,
        )

    return build_linear_probe(
        initialization=initialization,
        num_classes=10,
    )


def run_smoke_test(
    initialization,
    images,
    targets,
    device,
):

    print("\n" + "=" * 75)
    print(
        f"Encoder initialization: "
        f"{initialization.upper()}"
    )
    print("=" * 75)

    model = create_model(initialization)

    configuration = model.verify_configuration()

    require(
        configuration["total_parameters"]
        == EXPECTED_TOTAL_PARAMETERS,
        "Unexpected total parameter count.",
    )

    require(
        configuration["trainable_parameters"]
        == EXPECTED_TRAINABLE_PARAMETERS,
        "Unexpected trainable parameter count.",
    )

    require(
        configuration["frozen_parameters"]
        == EXPECTED_FROZEN_PARAMETERS,
        "Unexpected frozen parameter count.",
    )

    print("[PASS] Model initialization")
    print("[PASS] Parameter configuration")

    model = model.to(device)

    require(
        all(
            parameter.device.type == device.type
            for parameter in model.parameters()
        ),
        "Model device mismatch.",
    )

    print("[PASS] Device placement")

    model.train()

    require(
        model.training
        and model.classifier.training
        and not model.encoder.training,
        "Invalid training-mode configuration.",
    )

    require(
        all(
            not module.training
            for module in model.encoder.modules()
        ),
        "Frozen encoder contains training-mode modules.",
    )

    print("[PASS] Encoder evaluation mode")

    encoder_before = snapshot_state(
        model.encoder
    )

    classifier_before = snapshot_state(
        model.classifier
    )

    images = images.to(device)
    targets = targets.to(device)

    features = model.extract_features(images)

    require(
        features.shape == (BATCH_SIZE, 512),
        f"Invalid feature shape: {features.shape}",
    )

    require(
        torch.isfinite(features).all().item(),
        "Non-finite encoder features.",
    )

    require(
        not features.requires_grad
        and features.grad_fn is None,
        "Encoder feature gradients are enabled.",
    )

    print(
        f"[PASS] Feature extraction: "
        f"{tuple(features.shape)}"
    )

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    optimizer_parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]

    require(
        {id(p) for p in optimizer_parameters}
        == {
            id(p)
            for p in model.classifier.parameters()
        }
        and len(optimizer_parameters)
        == len(
            list(model.classifier.parameters())
        ),
        "Optimizer parameter scope mismatch.",
    )

    require(
        sum(
            parameter.numel()
            for parameter in optimizer_parameters
        )
        == EXPECTED_TRAINABLE_PARAMETERS,
        "Optimizer contains unexpected parameters.",
    )

    print("[PASS] Optimizer parameter isolation")

    criterion = nn.CrossEntropyLoss()

    optimizer.zero_grad(
        set_to_none=True,
    )

    logits = model(images)

    require(
        logits.shape == (BATCH_SIZE, 10),
        f"Invalid logits shape: {logits.shape}",
    )

    require(
        torch.isfinite(logits).all().item(),
        "Non-finite classification logits.",
    )

    print(
        f"[PASS] Forward pass: "
        f"{tuple(logits.shape)}"
    )

    loss = criterion(
        logits,
        targets,
    )

    require(
        torch.isfinite(loss).item(),
        "Non-finite classification loss.",
    )

    initial_loss = float(
        loss.detach().cpu().item()
    )

    print(
        f"[PASS] Cross-entropy loss: "
        f"{initial_loss:.6f}"
    )

    loss.backward()

    print("[PASS] Backward pass")

    require(
        all(
            parameter.grad is None
            for parameter
            in model.encoder.parameters()
        ),
        "Frozen encoder received gradients.",
    )

    print("[PASS] Encoder gradient isolation")

    for name, parameter in (
        model.classifier.named_parameters()
    ):

        require(
            parameter.grad is not None,
            f"Missing classifier gradient: {name}",
        )

        require(
            torch.isfinite(
                parameter.grad
            ).all().item(),
            f"Non-finite classifier gradient: {name}",
        )

    require(
        any(
            torch.count_nonzero(
                parameter.grad
            ).item() > 0
            for parameter
            in model.classifier.parameters()
        ),
        "All classifier gradients are zero.",
    )

    print("[PASS] Finite classifier gradients")

    optimizer.step()

    synchronize_device(device)

    verified_encoder_tensors = (
        verify_state_unchanged(
            model.encoder,
            encoder_before,
        )
    )

    print(
        "[PASS] Encoder state unchanged"
    )

    verified_bn_buffers = (
        verify_batch_norm_buffers(
            model,
            encoder_before,
        )
    )

    print(
        "[PASS] Batch Normalization "
        "buffers unchanged"
    )

    classifier_after = snapshot_state(
        model.classifier
    )

    for name, tensor in classifier_after.items():

        require(
            torch.isfinite(tensor).all().item(),
            f"Non-finite classifier state: {name}",
        )

    updated_classifier_tensors = [
        name
        for name, tensor
        in classifier_after.items()
        if not torch.equal(
            tensor,
            classifier_before[name],
        )
    ]

    require(
        set(updated_classifier_tensors)
        == {"weight", "bias"},
        "Expected both classifier weight "
        "and bias to update.",
    )

    print("[PASS] Classifier weight and bias updated")

    model.eval()

    with torch.no_grad():

        features_after = (
            model.extract_features(images)
        )

        logits_after = model(images)

    require(
        torch.isfinite(logits_after).all().item(),
        "Non-finite logits after optimizer step.",
    )

    maximum_feature_difference = float(
        (
            features.detach()
            - features_after.detach()
        ).abs().max().cpu().item()
    )

    require(
        torch.allclose(
            features,
            features_after,
            rtol=1e-5,
            atol=1e-6,
        ),
        "Frozen encoder features changed.",
    )

    print(
        "[PASS] Feature consistency: "
        f"{maximum_feature_difference:.8f}"
    )

    model.train()

    model.verify_configuration()

    verify_state_unchanged(
        model.encoder,
        encoder_before,
    )

    print("[PASS] Final configuration verification")

    result = {
        "initialization": initialization,
        "device": str(device),
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "total_parameters":
            configuration["total_parameters"],
        "trainable_parameters":
            configuration["trainable_parameters"],
        "frozen_parameters":
            configuration["frozen_parameters"],
        "feature_shape": list(features.shape),
        "logits_shape": list(logits.shape),
        "initial_loss": initial_loss,
        "verified_encoder_state_tensors":
            verified_encoder_tensors,
        "verified_batch_norm_buffers":
            verified_bn_buffers,
        "updated_classifier_tensors":
            updated_classifier_tensors,
        "maximum_feature_difference":
            maximum_feature_difference,
        "encoder_frozen": True,
        "encoder_eval_mode": True,
        "encoder_gradients_absent": True,
        "encoder_state_unchanged": True,
        "batch_norm_buffers_unchanged": True,
        "classifier_updated": True,
        "finite_classifier_gradients": True,
        "optimizer_scope_verified": True,
        "status": "passed",
    }

    return result


def main():

    print("=" * 75)
    print("CMP722 - Linear Probing Smoke Test")
    print("=" * 75)

    set_seed(SEED)

    device = get_device()

    require(
        device.type == "mps",
        "This smoke test requires Apple MPS.",
    )

    require(
        ENCODER_CHECKPOINT.is_file(),
        f"Missing SimCLR checkpoint: "
        f"{ENCODER_CHECKPOINT}",
    )

    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print(f"Batch size: {BATCH_SIZE}")

    train_loader, _ = (
        get_supervised_dataloaders(
            label_fraction=100,
            batch_size=BATCH_SIZE,
            seed=SEED,
            num_workers=0,
        )
    )

    images, targets = next(
        iter(train_loader)
    )

    require(
        images.shape
        == (BATCH_SIZE, 3, 96, 96),
        f"Invalid image shape: {images.shape}",
    )

    require(
        targets.shape == (BATCH_SIZE,),
        f"Invalid target shape: {targets.shape}",
    )

    require(
        torch.isfinite(images).all().item(),
        "Non-finite input images.",
    )

    require(
        targets.dtype == torch.long,
        "Unexpected target dtype.",
    )

    require(
        targets.min().item() >= 0
        and targets.max().item() < 10,
        "Invalid class targets.",
    )

    print("[PASS] STL-10 training batch")
    print("[PASS] Input image verification")
    print("[PASS] Class target verification")

    results = []

    for initialization in INITIALIZATIONS:

        result = run_smoke_test(
            initialization,
            images,
            targets,
            device,
        )

        results.append(result)

        gc.collect()

        torch.mps.empty_cache()

    require(
        len(results) == 3
        and all(
            result["status"] == "passed"
            for result in results
        ),
        "Smoke test did not pass for all encoders.",
    )

    report = {
        "experiment": "linear_probe_smoke_test",
        "device": str(device),
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "data_split": "train",
        "initializations": INITIALIZATIONS,
        "expected_models": 3,
        "verified_models": len(results),
        "optimizer_steps_per_model": 1,
        "trainable_parameters_per_model":
            EXPECTED_TRAINABLE_PARAMETERS,
        "frozen_parameters_per_model":
            EXPECTED_FROZEN_PARAMETERS,
        "simclr_encoder_epoch": 50,
        "simclr_encoder_checkpoint": str(
            ENCODER_CHECKPOINT.relative_to(
                PROJECT_ROOT
            )
        ),
        "test_evaluated": False,
        "validation_evaluated": False,
        "main_experiment": False,
        "model_checkpoints_modified": False,
        "results": results,
        "status": "passed",
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = REPORT_PATH.with_suffix(
        ".json.tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(REPORT_PATH)

    print("\n" + "=" * 75)
    print("Linear probing smoke test completed.")
    print("=" * 75)

    for result in results:

        print(
            f"[PASS] "
            f"{result['initialization'].upper()}"
        )

    print("Verified models: 3/3")
    print(f"Device: {device}")
    print("Trainable parameters: 5,130")
    print("Frozen parameters: 11,176,512")
    print("Encoder state preservation: PASS")
    print("Batch Normalization preservation: PASS")
    print("Classifier optimization: PASS")
    print("Feature consistency: PASS")
    print("Official test evaluated: No")
    print("Main experiment: No")
    print(f"Report: {REPORT_PATH}")
    print("=" * 75)


if __name__ == "__main__":
    main()
