
import pytest
import torch
import torch.nn as nn

from src.models.linear_probe import (
    LinearProbe,
    build_linear_probe,
)

from src.models.resnet import (
    build_resnet18_encoder,
    count_parameters,
)


@pytest.fixture
def model():

    torch.manual_seed(42)

    return build_linear_probe(
        initialization="random",
        num_classes=10,
    )


@pytest.fixture
def images():

    generator = torch.Generator()

    generator.manual_seed(42)

    return torch.randn(
        4,
        3,
        96,
        96,
        generator=generator,
    )


# ---------------------------------------------------------
# 1. Model architecture and parameter verification
# ---------------------------------------------------------


def test_linear_probe_parameter_counts(model):

    counts = count_parameters(model)

    assert counts["total"] == 11_181_642

    assert counts["trainable"] == 5_130

    assert (
        counts["total"] - counts["trainable"]
        == 11_176_512
    )


# ---------------------------------------------------------
# 2. Encoder parameter freezing
# ---------------------------------------------------------


def test_encoder_parameters_are_frozen(model):

    assert all(
        not parameter.requires_grad
        for parameter in model.encoder.parameters()
    )


# ---------------------------------------------------------
# 3. Classifier trainability
# ---------------------------------------------------------


def test_classifier_parameters_are_trainable(model):

    assert all(
        parameter.requires_grad
        for parameter in model.classifier.parameters()
    )

    assert isinstance(
        model.classifier,
        nn.Linear,
    )

    assert model.classifier.in_features == 512

    assert model.classifier.out_features == 10


# ---------------------------------------------------------
# 4. Encoder evaluation mode during training
# ---------------------------------------------------------


def test_encoder_remains_in_eval_mode(model):

    model.train()

    assert model.training is True

    assert model.encoder.training is False

    assert model.classifier.training is True

    assert all(
        not module.training
        for module in model.encoder.modules()
    )


# ---------------------------------------------------------
# 5. Train/eval mode transitions
# ---------------------------------------------------------


def test_train_eval_mode_transitions(model):

    model.eval()

    assert model.training is False

    assert model.encoder.training is False

    assert model.classifier.training is False

    model.train()

    assert model.training is True

    assert model.encoder.training is False

    assert model.classifier.training is True


# ---------------------------------------------------------
# 6. Feature extraction
# ---------------------------------------------------------


def test_feature_extraction(model, images):

    model.train()

    features = model.extract_features(images)

    assert features.shape == (4, 512)

    assert torch.isfinite(features).all()

    assert features.requires_grad is False

    assert features.grad_fn is None


# ---------------------------------------------------------
# 7. Classification forward pass
# ---------------------------------------------------------


def test_forward_output_shape(model, images):

    logits = model(images)

    assert logits.shape == (4, 10)

    assert torch.isfinite(logits).all()

    assert logits.requires_grad is True


# ---------------------------------------------------------
# 8. Gradient isolation
# ---------------------------------------------------------


def test_backward_gradient_isolation(model, images):

    model.train()

    targets = torch.tensor(
        [0, 1, 2, 3],
        dtype=torch.long,
    )

    criterion = nn.CrossEntropyLoss()

    logits = model(images)

    loss = criterion(
        logits,
        targets,
    )

    loss.backward()

    assert torch.isfinite(loss)

    for parameter in model.encoder.parameters():

        assert parameter.grad is None

    for parameter in model.classifier.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

    assert any(
        torch.count_nonzero(
            parameter.grad
        ).item() > 0
        for parameter
        in model.classifier.parameters()
    )


# ---------------------------------------------------------
# 9. Batch Normalization buffer preservation
# ---------------------------------------------------------


def test_batch_normalization_buffers_unchanged(
    model,
    images,
):

    model.train()

    batch_norm_layers = [
        module
        for module in model.encoder.modules()
        if isinstance(
            module,
            nn.BatchNorm2d,
        )
    ]

    assert len(batch_norm_layers) > 0

    before = [
        {
            name: buffer.detach().clone()
            for name, buffer
            in module.named_buffers()
        }
        for module in batch_norm_layers
    ]

    for _ in range(3):

        model.train()

        model(images)

    for module, original_buffers in zip(
        batch_norm_layers,
        before,
    ):

        assert module.training is False

        for name, buffer in (
            module.named_buffers()
        ):

            assert torch.equal(
                buffer,
                original_buffers[name],
            ), (
                f"Batch Normalization "
                f"buffer changed: {name}"
            )


# ---------------------------------------------------------
# 10. Encoder integrity after optimization
# ---------------------------------------------------------


def test_encoder_state_unchanged_after_optimizer_step(
    model,
    images,
):

    model.train()

    encoder_before = {
        name: tensor.detach().clone()
        for name, tensor
        in model.encoder.state_dict().items()
    }

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    criterion = nn.CrossEntropyLoss()

    targets = torch.tensor(
        [0, 1, 2, 3],
        dtype=torch.long,
    )

    for _ in range(3):

        model.train()

        optimizer.zero_grad(
            set_to_none=True,
        )

        logits = model(images)

        loss = criterion(
            logits,
            targets,
        )

        loss.backward()

        optimizer.step()

    for name, tensor in (
        model.encoder.state_dict().items()
    ):

        assert torch.equal(
            tensor,
            encoder_before[name],
        ), (
            f"Frozen encoder state changed: "
            f"{name}"
        )


# ---------------------------------------------------------
# 11. Classifier weight updates
# ---------------------------------------------------------


def test_classifier_updates_after_optimizer_step(
    model,
    images,
):

    model.train()

    classifier_before = {
        name: tensor.detach().clone()
        for name, tensor
        in model.classifier.state_dict().items()
    }

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    criterion = nn.CrossEntropyLoss()

    targets = torch.tensor(
        [0, 1, 2, 3],
        dtype=torch.long,
    )

    optimizer.zero_grad(
        set_to_none=True,
    )

    loss = criterion(
        model(images),
        targets,
    )

    loss.backward()

    optimizer.step()

    assert all(
        not torch.equal(
            tensor,
            classifier_before[name],
        )
        for name, tensor
        in model.classifier.state_dict().items()
    )


# ---------------------------------------------------------
# 12. Configuration verification
# ---------------------------------------------------------


def test_configuration_verification(model):

    configuration = model.verify_configuration()

    assert configuration == {
        "total_parameters": 11_181_642,
        "trainable_parameters": 5_130,
        "frozen_parameters": 11_176_512,
        "feature_dim": 512,
        "num_classes": 10,
        "encoder_frozen": True,
        "encoder_eval_mode": True,
        "classifier_trainable": True,
    }


# ---------------------------------------------------------
# 13. Invalid initialization
# ---------------------------------------------------------


def test_invalid_initialization_is_rejected():

    with pytest.raises(
        ValueError,
        match="Unsupported initialization",
    ):

        build_linear_probe(
            initialization="invalid",
        )


# ---------------------------------------------------------
# 14. Missing SimCLR checkpoint
# ---------------------------------------------------------


def test_missing_simclr_checkpoint_is_rejected():

    with pytest.raises(
        ValueError,
        match="requires an encoder checkpoint",
    ):

        build_linear_probe(
            initialization="simclr",
        )


# ---------------------------------------------------------
# 15. Invalid checkpoint arguments
# ---------------------------------------------------------


def test_checkpoint_arguments_for_random_are_rejected():

    with pytest.raises(
        ValueError,
        match="only valid for SimCLR",
    ):

        build_linear_probe(
            initialization="random",
            encoder_checkpoint_path="invalid.pt",
        )


# ---------------------------------------------------------
# 16. Nonexistent checkpoint
# ---------------------------------------------------------


def test_nonexistent_simclr_checkpoint_is_rejected(
    tmp_path,
):

    checkpoint_path = (
        tmp_path / "missing_encoder.pt"
    )

    with pytest.raises(FileNotFoundError):

        build_linear_probe(
            initialization="simclr",
            encoder_checkpoint_path=checkpoint_path,
            expected_epoch=50,
        )


# ---------------------------------------------------------
# 17. Invalid feature dimension
# ---------------------------------------------------------


def test_invalid_feature_dimension_is_rejected():

    encoder = build_resnet18_encoder(
        pretrained=False,
    )

    with pytest.raises(
        ValueError,
        match="512-dimensional features",
    ):

        LinearProbe(
            encoder=encoder,
            feature_dim=128,
        )


# ---------------------------------------------------------
# 18. Invalid class count
# ---------------------------------------------------------


def test_invalid_class_count_is_rejected():

    encoder = build_resnet18_encoder(
        pretrained=False,
    )

    with pytest.raises(
        ValueError,
        match="at least 2",
    ):

        LinearProbe(
            encoder=encoder,
            num_classes=1,
        )
