
from pathlib import Path
from itertools import combinations

import hashlib
import json

from torchvision.datasets import STL10
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"


def load_indices(filename):

    with (SPLITS_DIR / filename).open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def hash_selected_images(dataset, indices, name):

    hashes = {
        hashlib.sha256(
            dataset.data[index].tobytes()
        ).hexdigest()

        for index in tqdm(
            indices,
            desc=f"Verifying {name}",
        )
    }

    assert len(hashes) == len(indices), (
        f"Duplicate images detected in {name}"
    )

    return hashes


def main():

    print("=" * 65)
    print("CMP722 - Independent Dataset Split Verification")
    print("=" * 65)

    hash_sets = {}

    train_dataset = STL10(
        root=str(DATA_DIR),
        split="train",
        download=False,
    )

    hash_sets["train"] = hash_selected_images(
        train_dataset,
        load_indices("train_indices.json"),
        "train",
    )

    hash_sets["validation"] = hash_selected_images(
        train_dataset,
        load_indices("val_indices.json"),
        "validation",
    )

    del train_dataset

    test_dataset = STL10(
        root=str(DATA_DIR),
        split="test",
        download=False,
    )

    hash_sets["test"] = hash_selected_images(
        test_dataset,
        load_indices("test_indices.json"),
        "test",
    )

    del test_dataset

    unlabeled_dataset = STL10(
        root=str(DATA_DIR),
        split="unlabeled",
        download=False,
    )

    hash_sets["clean_unlabeled"] = (
        hash_selected_images(
            unlabeled_dataset,
            load_indices("unlabeled_indices.json"),
            "clean_unlabeled",
        )
    )

    del unlabeled_dataset

    print("\nIndependent cross-split verification")
    print("-" * 65)

    report = {
        "method": "SHA-256 exact pixel matching",
        "partition_sizes": {
            name: len(hashes)
            for name, hashes in hash_sets.items()
        },
        "cross_split_overlap": {},
    }

    all_passed = True

    for first, second in combinations(
        hash_sets.keys(),
        2,
    ):

        overlap = len(
            hash_sets[first] & hash_sets[second]
        )

        report["cross_split_overlap"][
            f"{first}_vs_{second}"
        ] = overlap

        status = "PASS" if overlap == 0 else "FAIL"

        print(
            f"{first:17s} vs "
            f"{second:17s} | "
            f"Overlap: {overlap:,} | {status}"
        )

        if overlap != 0:
            all_passed = False

    report["status"] = (
        "passed" if all_passed else "failed"
    )

    output_path = (
        METRICS_DIR / "split_verification.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(report, file, indent=4)

    print(f"\nReport saved to: {output_path}")

    assert all_passed, (
        "Exact-image overlap detected "
        "between final dataset partitions."
    )

    print("\nAll independent verification checks passed.")
    print("=" * 65)


if __name__ == "__main__":
    main()
