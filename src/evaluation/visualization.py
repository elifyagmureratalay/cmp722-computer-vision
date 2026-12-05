
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def plot_training_history(
    history,
    output_dir,
    experiment_name,
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    epochs = [
        row["epoch"]
        for row in history
    ]

    metric_definitions = [
        ("loss", "Cross-Entropy Loss"),
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1-score"),
    ]

    for metric, ylabel in metric_definitions:

        train_values = [
            row[f"train_{metric}"]
            for row in history
        ]

        val_values = [
            row[f"val_{metric}"]
            for row in history
        ]

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.plot(
            epochs,
            train_values,
            marker="o",
            markersize=3,
            label="Training",
        )

        ax.plot(
            epochs,
            val_values,
            marker="s",
            markersize=3,
            label="Validation",
        )

        ax.set_title(
            f"{experiment_name}: {ylabel}"
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)

        if metric != "loss":

            ax.set_ylim(0, 1)

        ax.grid(alpha=0.25)
        ax.legend()

        fig.tight_layout()

        output_path = (
            output_dir
            / f"{metric}_curve.png"
        )

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        plt.close(fig)

        print(f"Saved: {output_path}")
