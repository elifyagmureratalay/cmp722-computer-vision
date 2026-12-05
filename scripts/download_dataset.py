
from pathlib import Path
import json
import time

import numpy as np
from torchvision.datasets import STL10


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    expected_sizes = {
        "train": 5000,
        "test": 8000,
        "unlabeled": 100000,
    }

    summary = {
        "dataset": "STL-10",
        "image_size": [96, 96],
        "channels": 3,
        "num_classes": 10,
        "splits": {},
    }

    print("=" * 65)
    print("CMP722 - STL-10 Dataset Preparation")
    print("=" * 65)

    start_time = time.perf_counter()

    for split, expected_size in expected_sizes.items():

        print(f"\nLoading split: {split}")

        dataset = STL10(
            root=str(DATA_DIR),
            split=split,
            download=True,
        )

        actual_size = len(dataset)
        image, label = dataset[0]

        assert actual_size == expected_size, (
            f"Unexpected dataset size for {split}: "
            f"{actual_size}"
        )

        assert image.size == (96, 96)
        assert image.mode == "RGB"

        split_info = {
            "num_samples": actual_size,
            "expected_samples": expected_size,
            "image_size": list(image.size),
            "image_mode": image.mode,
        }

        print(f"Number of samples : {actual_size:,}")
        print(f"Image size        : {image.size}")
        print(f"Image mode        : {image.mode}")
        print(f"Sample label      : {label}")

        if split != "unlabeled":

            labels = np.asarray(dataset.labels)
            unique, counts = np.unique(
                labels,
                return_counts=True,
            )

            assert set(unique.tolist()) == set(range(10))

            class_distribution = {
                str(int(cls)): int(count)
                for cls, count in zip(unique, counts)
            }

            split_info["class_distribution"] = (
                class_distribution
            )

            summary["classes"] = list(dataset.classes)

            print("\nClass distribution:")

            for cls, count in zip(unique, counts):
                print(
                    f"  {dataset.classes[int(cls)]:12s}: "
                    f"{int(count):,}"
                )

        else:
            assert np.all(
                np.asarray(dataset.labels) == -1
            )

            split_info["labels_available"] = False

            print("Labels available  : No")

        summary["splits"][split] = split_info

        del dataset

    elapsed_time = time.perf_counter() - start_time

    summary["preparation_time_seconds"] = round(
        elapsed_time,
        3,
    )

    output_path = METRICS_DIR / "dataset_summary.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("Dataset preparation completed successfully.")
    print(f"Summary saved to: {output_path}")
    print(f"Elapsed time: {elapsed_time:.2f} seconds")
    print("=" * 65)


if __name__ == "__main__":
    main()
