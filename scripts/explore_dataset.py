
from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import STL10


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

SEED = 42


def save_figure(fig, filename):
    output_path = FIGURES_DIR / filename

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Saved: {output_path.name}")


def plot_class_distribution(train_dataset, test_dataset):
    classes = train_dataset.classes

    train_counts = np.bincount(
        train_dataset.labels,
        minlength=10,
    )

    test_counts = np.bincount(
        test_dataset.labels,
        minlength=10,
    )

    x = np.arange(len(classes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(
        x - width / 2,
        train_counts,
        width,
        label="Training",
        color="#2563EB",
    )

    ax.bar(
        x + width / 2,
        test_counts,
        width,
        label="Test",
        color="#64748B",
    )

    ax.set_title("STL-10 Class Distribution")
    ax.set_xlabel("Object Class")
    ax.set_ylabel("Number of Images")

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30)

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    save_figure(fig, "class_distribution.png")


def plot_labeled_samples(dataset, rng):
    samples_per_class = 5

    fig, axes = plt.subplots(
        nrows=10,
        ncols=samples_per_class,
        figsize=(10, 17),
    )

    labels = np.asarray(dataset.labels)

    for class_id, class_name in enumerate(dataset.classes):

        indices = np.where(labels == class_id)[0]

        selected_indices = rng.choice(
            indices,
            size=samples_per_class,
            replace=False,
        )

        for col, index in enumerate(selected_indices):

            image, _ = dataset[int(index)]

            ax = axes[class_id, col]

            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

            if col == 0:
                ax.set_ylabel(
                    class_name.capitalize(),
                    rotation=0,
                    labelpad=45,
                    fontsize=11,
                )

    fig.suptitle(
        "STL-10 Labeled Training Samples",
        fontsize=16,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.97))

    save_figure(fig, "labeled_samples.png")


def plot_unlabeled_samples(dataset, rng):

    selected_indices = rng.choice(
        len(dataset),
        size=25,
        replace=False,
    )

    fig, axes = plt.subplots(
        5,
        5,
        figsize=(10, 10),
    )

    for ax, index in zip(axes.flat, selected_indices):

        image, _ = dataset[int(index)]

        ax.imshow(image)
        ax.axis("off")

    fig.suptitle(
        "STL-10 Unlabeled Samples",
        fontsize=16,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.96))

    save_figure(fig, "unlabeled_samples.png")


def calculate_pixel_statistics(dataset):

    channel_names = ["Red", "Green", "Blue"]

    channel_colors = [
        "#DC2626",
        "#16A34A",
        "#2563EB",
    ]

    statistics = {}

    fig, ax = plt.subplots(figsize=(10, 5))

    # Torchvision STL10 stores images in NCHW format.
    for channel_id, channel_name in enumerate(channel_names):

        pixels = dataset.data[:, channel_id, :, :]

        mean = float(
            np.mean(pixels, dtype=np.float64) / 255.0
        )

        std = float(
            np.std(pixels, dtype=np.float64) / 255.0
        )

        counts, bins = np.histogram(
            pixels,
            bins=256,
            range=(0, 256),
        )

        statistics[channel_name.lower()] = {
            "mean": mean,
            "std": std,
            "min": int(pixels.min()),
            "max": int(pixels.max()),
        }

        ax.plot(
            bins[:-1],
            counts / counts.sum(),
            label=channel_name,
            color=channel_colors[channel_id],
            linewidth=1.5,
        )

    ax.set_title("RGB Pixel Intensity Distribution")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Relative Frequency")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    save_figure(fig, "pixel_distribution.png")

    return statistics


def main():

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    print("=" * 65)
    print("CMP722 - Exploratory Data Analysis")
    print("=" * 65)

    train_dataset = STL10(
        root=str(DATA_DIR),
        split="train",
        download=False,
    )

    test_dataset = STL10(
        root=str(DATA_DIR),
        split="test",
        download=False,
    )

    print("\nDataset shapes:")

    print(f"Training : {train_dataset.data.shape}")
    print(f"Test     : {test_dataset.data.shape}")

    print("\nGenerating class distribution...")

    plot_class_distribution(
        train_dataset,
        test_dataset,
    )

    del test_dataset

    print("\nGenerating labeled image samples...")

    plot_labeled_samples(
        train_dataset,
        rng,
    )

    print("\nCalculating RGB pixel statistics...")

    pixel_statistics = calculate_pixel_statistics(
        train_dataset
    )

    print("\nNormalized RGB statistics:")

    for channel, stats in pixel_statistics.items():

        print(
            f"{channel.capitalize():6s} | "
            f"Mean: {stats['mean']:.6f} | "
            f"Std: {stats['std']:.6f}"
        )

    classes = list(train_dataset.classes)

    del train_dataset

    print("\nLoading unlabeled dataset...")

    unlabeled_dataset = STL10(
        root=str(DATA_DIR),
        split="unlabeled",
        download=False,
    )

    print(f"Unlabeled: {unlabeled_dataset.data.shape}")

    plot_unlabeled_samples(
        unlabeled_dataset,
        rng,
    )

    del unlabeled_dataset

    summary = {
        "dataset": "STL-10",
        "random_seed": SEED,
        "total_images": 113000,
        "labeled_train": 5000,
        "unlabeled_train": 100000,
        "test": 8000,
        "image_shape": [3, 96, 96],
        "num_classes": 10,
        "classes": classes,
        "balanced_classes": True,
        "pixel_statistics_source": "official_train",
        "pixel_statistics": pixel_statistics,
    }

    output_path = METRICS_DIR / "dataset_eda.json"

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("EDA completed successfully.")
    print(f"Summary saved to: {output_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
