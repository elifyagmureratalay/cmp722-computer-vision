
import pytest

from src.evaluation.metrics import (
    calculate_classification_metrics,
    calculate_confusion_matrix,
)


def test_perfect_classification():

    targets = list(range(10))

    predictions = targets.copy()

    metrics = calculate_classification_metrics(
        targets,
        predictions,
    )

    assert metrics["accuracy"] == 1.0

    assert metrics["macro_f1"] == 1.0

    assert metrics["macro_precision"] == 1.0

    assert metrics["macro_recall"] == 1.0


def test_incorrect_classification():

    targets = list(range(10))

    predictions = [
        (value + 1) % 10
        for value in targets
    ]

    metrics = calculate_classification_metrics(
        targets,
        predictions,
    )

    assert metrics["accuracy"] == 0.0

    assert metrics["macro_f1"] == 0.0


def test_confusion_matrix_dimensions():

    targets = list(range(10))

    predictions = targets.copy()

    matrix = calculate_confusion_matrix(
        targets,
        predictions,
    )

    assert len(matrix) == 10

    assert all(
        len(row) == 10
        for row in matrix
    )

    assert sum(
        sum(row)
        for row in matrix
    ) == 10


def test_partial_accuracy():

    targets = [0, 1, 2, 3]

    predictions = [0, 1, 0, 0]

    metrics = calculate_classification_metrics(
        targets,
        predictions,
    )

    assert metrics["accuracy"] == pytest.approx(
        0.5
    )
