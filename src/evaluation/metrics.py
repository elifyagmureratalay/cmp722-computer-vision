
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


NUM_CLASSES = 10


def calculate_classification_metrics(
    y_true,
    y_pred,
    num_classes=NUM_CLASSES,
):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    labels = list(range(num_classes))

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
    }


def calculate_confusion_matrix(
    y_true,
    y_pred,
    num_classes=NUM_CLASSES,
):

    return confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
    ).tolist()


def calculate_per_class_metrics(
    y_true,
    y_pred,
    class_names,
):

    return classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
