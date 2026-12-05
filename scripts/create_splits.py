
from pathlib import Path
import hashlib
import json

import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import STL10


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

AUDIT_PATH = METRICS_DIR / "dataset_audit.json"

SEED = 42
VALIDATION_RATIO = 0.20
NUM_CLASSES = 10

LABEL_FRACTIONS = {
    "10": 0.10,
    "25": 0.25,
    "50": 0.50,
    "100": 1.00,
}


def save_json(data, path):

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    print(f"Saved: {path.name}")


def load_audit_report():

    if not AUDIT_PATH.exists():
        raise FileNotFoundError(
            "Dataset audit report not found. "
            "Run scripts/audit_dataset.py first."
        )

    with AUDIT_PATH.open("r", encoding="utf-8") as file:
        report = json.load(file)

    return report


def clean_unlabeled_indices(report):

    total_images = 100000

    duplicate_groups = report[
        "internal_duplicates"
    ]["unlabeled"]["groups"]

    # Keep the first member of each duplicate group.
    redundant_indices = {
        index
        for group in duplicate_groups
        for index in group[1:]
    }

    train_overlap = set(
        report["cross_split_overlap"][
            "train_vs_unlabeled"
        ]["second_split_indices"]
    )

    test_overlap = set(
        report["cross_split_overlap"][
            "test_vs_unlabeled"
        ]["second_split_indices"]
    )

    excluded_indices = (
        redundant_indices
        | train_overlap
        | test_overlap
    )

    assert all(
        0 <= index < total_images
        for index in excluded_indices
    )

    clean_indices = sorted(
        set(range(total_images)) - excluded_indices
    )

    stats = {
        "original_unlabeled_images": total_images,
        "internal_redundant_images": len(
            redundant_indices
        ),
        "train_overlap_raw_indices": len(
            train_overlap
        ),
        "test_overlap_raw_indices": len(
            test_overlap
        ),
        "unique_excluded_indices": len(
            excluded_indices
        ),
        "clean_unlabeled_images": len(
            clean_indices
        ),
        "retained_percentage": round(
            len(clean_indices) / total_images * 100,
            4,
        ),
    }

    return clean_indices, stats


def calculate_class_distribution(indices, labels):

    selected_labels = labels[indices]

    counts = np.bincount(
        selected_labels,
        minlength=NUM_CLASSES,
    )

    return {
        str(class_id): int(count)
        for class_id, count in enumerate(counts)
    }


def create_train_validation_split(labels):

    all_indices = np.arange(len(labels))

    train_indices, val_indices = train_test_split(
        all_indices,
        test_size=VALIDATION_RATIO,
        random_state=SEED,
        stratify=labels,
        shuffle=True,
    )

    return (
        sorted(train_indices.tolist()),
        sorted(val_indices.tolist()),
    )


def create_nested_subsets(train_indices, labels):

    rng = np.random.default_rng(SEED)

    train_indices = np.asarray(
        train_indices,
        dtype=np.int64,
    )

    shuffled_by_class = {}

    for class_id in range(NUM_CLASSES):

        class_indices = train_indices[
            labels[train_indices] == class_id
        ]

        shuffled_by_class[class_id] = (
            rng.permutation(class_indices)
        )

    subsets = {}

    for name, fraction in LABEL_FRACTIONS.items():

        selected_indices = []

        for class_id in range(NUM_CLASSES):

            class_indices = shuffled_by_class[
                class_id
            ]

            sample_count = int(
                round(len(class_indices) * fraction)
            )

            selected_indices.extend(
                class_indices[:sample_count].tolist()
            )

        subsets[name] = sorted(selected_indices)

    return subsets


def validate_labeled_splits(
    train_indices,
    val_indices,
    subsets,
    labels,
):

    train_set = set(train_indices)
    val_set = set(val_indices)

    assert len(train_indices) == 4000
    assert len(val_indices) == 1000

    assert len(train_set) == len(train_indices)
    assert len(val_set) == len(val_indices)

    assert not train_set & val_set

    assert train_set | val_set == set(
        range(len(labels))
    )

    expected_sizes = {
        "10": 400,
        "25": 1000,
        "50": 2000,
        "100": 4000,
    }

    for name, indices in subsets.items():

        index_set = set(indices)

        assert len(indices) == expected_sizes[name]
        assert len(indices) == len(index_set)

        assert index_set.issubset(train_set)
        assert not index_set & val_set

        distribution = calculate_class_distribution(
            indices,
            labels,
        )

        expected_per_class = (
            expected_sizes[name] // NUM_CLASSES
        )

        assert all(
            count == expected_per_class
            for count in distribution.values()
        )

    assert (
        set(subsets["10"])
        <= set(subsets["25"])
        <= set(subsets["50"])
        <= set(subsets["100"])
    )

    assert set(subsets["100"]) == train_set

    print("Labeled split validation: PASSED")


def validate_clean_unlabeled(
    clean_indices,
    audit_report,
):

    clean_set = set(clean_indices)

    assert len(clean_indices) == len(clean_set)

    for pair_name in [
        "train_vs_unlabeled",
        "test_vs_unlabeled",
    ]:

        forbidden_indices = set(
            audit_report[
                "cross_split_overlap"
            ][pair_name]["second_split_indices"]
        )

        assert not clean_set & forbidden_indices

    for group in audit_report[
        "internal_duplicates"
    ]["unlabeled"]["groups"]:

        retained_members = clean_set & set(group)

        assert len(retained_members) <= 1

    print("Unlabeled cleaning validation: PASSED")


def main():

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("CMP722 - Clean Dataset Split Generation")
    print("=" * 65)

    audit_report = load_audit_report()

    # This protocol assumes unique labeled train/test images.
    assert audit_report["internal_duplicates"][
        "train"
    ]["redundant_images"] == 0

    assert audit_report["internal_duplicates"][
        "test"
    ]["redundant_images"] == 0

    assert audit_report["cross_split_overlap"][
        "train_vs_test"
    ]["unique_matching_images"] == 0

    print("\nCleaning unlabeled dataset...")

    clean_indices, cleaning_stats = (
        clean_unlabeled_indices(audit_report)
    )

    for key, value in cleaning_stats.items():
        print(f"{key:35s}: {value:,}")

    validate_clean_unlabeled(
        clean_indices,
        audit_report,
    )

    print("\nLoading labeled training dataset...")

    dataset = STL10(
        root=str(DATA_DIR),
        split="train",
        download=False,
    )

    labels = np.asarray(
        dataset.labels,
        dtype=np.int64,
    )

    print("\nCreating stratified train/validation split...")

    train_indices, val_indices = (
        create_train_validation_split(labels)
    )

    print("\nCreating nested labeled subsets...")

    subsets = create_nested_subsets(
        train_indices,
        labels,
    )

    validate_labeled_splits(
        train_indices,
        val_indices,
        subsets,
        labels,
    )

    print("\nFinal dataset partitions")
    print("-" * 65)

    print(f"Labeled train : {len(train_indices):,}")
    print(f"Validation    : {len(val_indices):,}")
    print(f"Official test : {8000:,}")
    print(f"Clean SSL     : {len(clean_indices):,}")

    print("\nNested training subsets")
    print("-" * 65)

    subset_summary = {}

    for name, indices in subsets.items():

        distribution = calculate_class_distribution(
            indices,
            labels,
        )

        subset_summary[name] = {
            "num_images": len(indices),
            "class_distribution": distribution,
        }

        print(
            f"{name:>3s}% | "
            f"Images: {len(indices):>5,} | "
            f"Per class: {len(indices) // NUM_CLASSES}"
        )

    print("\nSaving split files...")

    save_json(
        train_indices,
        SPLITS_DIR / "train_indices.json",
    )

    save_json(
        val_indices,
        SPLITS_DIR / "val_indices.json",
    )

    save_json(
        list(range(8000)),
        SPLITS_DIR / "test_indices.json",
    )

    save_json(
        clean_indices,
        SPLITS_DIR / "unlabeled_indices.json",
    )

    for name, indices in subsets.items():

        save_json(
            indices,
            SPLITS_DIR / f"train_{name}_percent.json",
        )

    manifest = {
        "dataset": "STL-10",
        "protocol": "strict_exact_image_disjoint",
        "split_seed": SEED,
        "validation_ratio": VALIDATION_RATIO,
        "num_classes": NUM_CLASSES,
        "classes": list(dataset.classes),
        "audit_method": audit_report["method"],
        "audit_report_sha256": hashlib.sha256(
            AUDIT_PATH.read_bytes()
        ).hexdigest(),
        "cleaning_policy": {
            "remove_internal_unlabeled_duplicates": True,
            "remove_unlabeled_train_overlap": True,
            "remove_unlabeled_test_overlap": True,
            "preserve_original_test_set": True,
            "modify_raw_dataset": False,
        },
        "unlabeled_cleaning": cleaning_stats,
        "train": {
            "num_images": len(train_indices),
            "class_distribution":
                calculate_class_distribution(
                    train_indices,
                    labels,
                ),
        },
        "validation": {
            "num_images": len(val_indices),
            "class_distribution":
                calculate_class_distribution(
                    val_indices,
                    labels,
                ),
        },
        "test": {
            "num_images": 8000,
            "official_split": True,
        },
        "labeled_subsets": subset_summary,
        "validation_status": "passed",
    }

    save_json(
        manifest,
        SPLITS_DIR / "split_manifest.json",
    )

    print("\n" + "=" * 65)
    print("Dataset split generation completed.")
    print("All split validation checks passed.")
    print("=" * 65)


if __name__ == "__main__":
    main()
