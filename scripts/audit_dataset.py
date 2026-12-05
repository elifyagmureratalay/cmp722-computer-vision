
from pathlib import Path
from collections import defaultdict
from itertools import combinations

import hashlib
import json
import time

from torchvision.datasets import STL10
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

SPLITS = ["train", "test", "unlabeled"]


def calculate_image_hash(image):

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


def build_hash_index(split):

    dataset = STL10(
        root=str(DATA_DIR),
        split=split,
        download=False,
    )

    hash_index = defaultdict(list)

    for index, image in enumerate(
        tqdm(
            dataset.data,
            desc=f"Hashing {split}",
            total=len(dataset),
        )
    ):

        image_hash = calculate_image_hash(image)

        hash_index[image_hash].append(index)

    del dataset

    return dict(hash_index)


def analyze_internal_duplicates(hash_index):

    duplicate_groups = [
        indices
        for indices in hash_index.values()
        if len(indices) > 1
    ]

    return {
        "duplicate_groups": len(duplicate_groups),
        "redundant_images": sum(
            len(group) - 1
            for group in duplicate_groups
        ),
        "groups": duplicate_groups,
    }


def analyze_cross_split_overlap(
    first_index,
    second_index,
):

    common_hashes = sorted(
        set(first_index) & set(second_index)
    )

    first_matches = sorted(
        index
        for image_hash in common_hashes
        for index in first_index[image_hash]
    )

    second_matches = sorted(
        index
        for image_hash in common_hashes
        for index in second_index[image_hash]
    )

    return {
        "unique_matching_images": len(common_hashes),
        "first_split_matches": len(first_matches),
        "second_split_matches": len(second_matches),
        "first_split_indices": first_matches,
        "second_split_indices": second_matches,
    }


def main():

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()

    print("=" * 65)
    print("CMP722 - Dataset Leakage Audit")
    print("=" * 65)

    hash_indices = {}

    report = {
        "dataset": "STL-10",
        "method": "SHA-256 exact pixel matching",
        "internal_duplicates": {},
        "cross_split_overlap": {},
    }

    for split in SPLITS:

        print(f"\nProcessing split: {split}")

        hash_indices[split] = build_hash_index(split)

        result = analyze_internal_duplicates(
            hash_indices[split]
        )

        report["internal_duplicates"][split] = result

        print(
            f"Unique images    : "
            f"{len(hash_indices[split]):,}"
        )

        print(
            f"Duplicate groups : "
            f"{result['duplicate_groups']:,}"
        )

        print(
            f"Redundant images : "
            f"{result['redundant_images']:,}"
        )

    print("\nCross-split overlap analysis")
    print("-" * 65)

    for first, second in combinations(SPLITS, 2):

        result = analyze_cross_split_overlap(
            hash_indices[first],
            hash_indices[second],
        )

        pair_name = f"{first}_vs_{second}"

        report["cross_split_overlap"][pair_name] = result

        print(
            f"{first:10s} vs {second:10s} | "
            f"Matching images: "
            f"{result['unique_matching_images']:,}"
        )

    report["elapsed_seconds"] = round(
        time.perf_counter() - start_time,
        3,
    )

    output_path = METRICS_DIR / "dataset_audit.json"

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("Dataset audit completed.")
    print(f"Report saved to: {output_path}")

    print(
        f"Elapsed time: "
        f"{report['elapsed_seconds']:.2f} seconds"
    )

    print("=" * 65)


if __name__ == "__main__":
    main()
