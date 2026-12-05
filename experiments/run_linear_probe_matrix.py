
from pathlib import Path

import argparse
import itertools
import json
import math
import subprocess
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INITIALIZATIONS = [
    "random",
    "imagenet",
    "simclr",
]

LABEL_FRACTIONS = [
    10,
    25,
    50,
    100,
]

SEEDS = [
    42,
    123,
    3407,
]

EPOCHS = 50

EXPECTED_TOTAL_PARAMETERS = 11_181_642
EXPECTED_TRAINABLE_PARAMETERS = 5_130
EXPECTED_FROZEN_PARAMETERS = 11_176_512

EXPECTED_TRAINING_SAMPLES = {
    10: 400,
    25: 1000,
    50: 2000,
    100: 4000,
}

METRIC_NAMES = [
    "loss",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
]

OUTPUT_ROOTS = {
    "metrics": (
        PROJECT_ROOT
        / "results"
        / "metrics"
        / "linear_probe"
    ),
    "checkpoints": (
        PROJECT_ROOT
        / "checkpoints"
        / "linear_probe"
    ),
    "figures": (
        PROJECT_ROOT
        / "results"
        / "figures"
        / "linear_probe"
    ),
    "logs": (
        PROJECT_ROOT
        / "results"
        / "logs"
        / "linear_probe"
    ),
}

SIMCLR_ENCODER_PATH = (
    "checkpoints/"
    "simclr_b256_e50_seed42/"
    "encoder_final.pt"
)


# ---------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Run the complete linear probing "
            "experiment matrix."
        )
    )

    parser.add_argument(
        "--initializations",
        nargs="+",
        choices=INITIALIZATIONS,
        default=INITIALIZATIONS,
    )

    parser.add_argument(
        "--label-fractions",
        nargs="+",
        type=int,
        choices=LABEL_FRACTIONS,
        default=LABEL_FRACTIONS,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        choices=SEEDS,
        default=SEEDS,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    return parser.parse_args()


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def load_json(path):

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def unique_values(values):

    return list(dict.fromkeys(values))


# ---------------------------------------------------------
# Experiment paths
# ---------------------------------------------------------


def get_run_name(
    initialization,
    label_fraction,
    seed,
):

    return (
        f"linear_probe_{initialization}"
        f"_f{label_fraction}"
        f"_seed{seed}"
    )


def get_run_directories(
    initialization,
    label_fraction,
    seed,
):

    run_name = get_run_name(
        initialization,
        label_fraction,
        seed,
    )

    return {
        key: root / run_name
        for key, root in OUTPUT_ROOTS.items()
    }


def get_required_files(directories):

    return [
        directories["metrics"]
        / "config.json",

        directories["metrics"]
        / "summary.json",

        directories["metrics"]
        / "history.csv",

        directories["metrics"]
        / "history.json",

        directories["metrics"]
        / "encoder_integrity_history.json",

        directories["metrics"]
        / "checkpoint_verification.json",

        directories["checkpoints"]
        / "best.pt",

        directories["checkpoints"]
        / "last.pt",

        directories["figures"]
        / "loss_curve.png",

        directories["figures"]
        / "accuracy_curve.png",

        directories["figures"]
        / "macro_f1_curve.png",
    ]


# ---------------------------------------------------------
# Completed experiment verification
# ---------------------------------------------------------


def verify_completed_experiment(
    initialization,
    label_fraction,
    seed,
):

    run_name = get_run_name(
        initialization,
        label_fraction,
        seed,
    )

    directories = get_run_directories(
        initialization,
        label_fraction,
        seed,
    )

    required_files = get_required_files(
        directories
    )

    for path in required_files:

        require(
            path.is_file()
            and path.stat().st_size > 0,
            f"Missing or empty artifact: {path}",
        )

    summary = load_json(
        directories["metrics"]
        / "summary.json"
    )

    config = load_json(
        directories["metrics"]
        / "config.json"
    )

    history = load_json(
        directories["metrics"]
        / "history.json"
    )

    integrity_history = load_json(
        directories["metrics"]
        / "encoder_integrity_history.json"
    )

    verification = load_json(
        directories["metrics"]
        / "checkpoint_verification.json"
    )

    # -----------------------------------------------------
    # Experiment identity
    # -----------------------------------------------------

    require(
        summary["status"] == "completed",
        "Experiment status is not completed.",
    )

    require(
        summary["experiment_name"] == run_name,
        "Experiment name mismatch.",
    )

    require(
        summary["method"]
        == "frozen_encoder_linear_probing",
        "Experiment method mismatch.",
    )

    require(
        summary["pilot"] is False
        and summary["supplementary"] is True,
        "Invalid main experiment metadata.",
    )

    require(
        summary["initialization"]
        == initialization
        and summary["seed"] == seed
        and summary["label_fraction"]
        == label_fraction,
        "Experiment configuration mismatch.",
    )

    require(
        summary["architecture"] == "resnet18"
        and summary["feature_dim"] == 512
        and summary["classifier"] == "linear",
        "Model architecture mismatch.",
    )

    require(
        summary["classifier_initialization_seed"]
        == seed,
        "Classifier initialization seed mismatch.",
    )

    require(
        summary["evaluation_split"]
        == "validation"
        and summary["test_evaluated"] is False,
        "Unexpected evaluation split.",
    )

    # -----------------------------------------------------
    # Dataset and parameter configuration
    # -----------------------------------------------------

    require(
        summary["training_samples"]
        == EXPECTED_TRAINING_SAMPLES[
            label_fraction
        ],
        "Training sample count mismatch.",
    )

    require(
        summary["validation_samples"] == 1000,
        "Validation sample count mismatch.",
    )

    parameters = summary["parameters"]

    require(
        parameters["total"]
        == EXPECTED_TOTAL_PARAMETERS
        and parameters["trainable"]
        == EXPECTED_TRAINABLE_PARAMETERS
        and parameters["frozen"]
        == EXPECTED_FROZEN_PARAMETERS,
        "Parameter count mismatch.",
    )

    require(
        summary["encoder_frozen"] is True
        and summary["batch_norm_frozen"] is True,
        "Frozen encoder configuration mismatch.",
    )

    require(
        set(summary["updated_classifier_tensors"])
        == {"weight", "bias"},
        "Classifier update verification failed.",
    )

    # -----------------------------------------------------
    # Fixed experiment protocol
    # -----------------------------------------------------

    experiment_cfg = config["experiment"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    training_cfg = config["training"]

    require(
        experiment_cfg["name"]
        == "linear_probe"
        and experiment_cfg["method"]
        == "frozen_encoder_linear_probing"
        and experiment_cfg["seed"] == seed
        and experiment_cfg["pilot"] is False
        and experiment_cfg["supplementary"] is True,
        "Saved experiment configuration mismatch.",
    )

    require(
        data_cfg["dataset"] == "STL10"
        and data_cfg["label_fraction"]
        == label_fraction
        and data_cfg["batch_size"] == 64
        and data_cfg["num_workers"] == 0
        and data_cfg["image_size"] == 96
        and data_cfg["num_classes"] == 10
        and data_cfg["evaluation_split"]
        == "validation",
        "Saved data configuration mismatch.",
    )

    require(
        model_cfg["architecture"] == "resnet18"
        and model_cfg["initialization"]
        == initialization
        and model_cfg["feature_dim"] == 512
        and model_cfg["classifier"] == "linear"
        and model_cfg["freeze_encoder"] is True
        and model_cfg["freeze_batch_norm"] is True,
        "Saved model configuration mismatch.",
    )

    require(
        training_cfg["epochs"] == EPOCHS
        and training_cfg["learning_rate"] == 0.001
        and training_cfg["min_learning_rate"]
        == 0.000001
        and training_cfg["weight_decay"] == 0.0001
        and training_cfg["optimizer"] == "adamw"
        and training_cfg["loss"] == "cross_entropy"
        and training_cfg["scheduler"]
        == "cosine_annealing"
        and training_cfg[
            "early_stopping_patience"
        ] == 10
        and training_cfg["selection_metric"]
        == "macro_f1"
        and training_cfg[
            "verify_encoder_every_epoch"
        ] is True,
        "Saved training protocol mismatch.",
    )

    require(
        config["evaluation"]["official_test"]
        is False
        and config["evaluation"][
            "verify_best_checkpoint"
        ] is True,
        "Saved evaluation protocol mismatch.",
    )

    # -----------------------------------------------------
    # Training history and checkpoint selection
    # -----------------------------------------------------

    completed_epochs = summary[
        "epochs_completed"
    ]

    best_epoch = summary["best_epoch"]

    require(
        summary["epochs_requested"] == EPOCHS
        and 1 <= completed_epochs <= EPOCHS
        and 1 <= best_epoch <= completed_epochs,
        "Invalid epoch metadata.",
    )

    require(
        len(history) == completed_epochs,
        "Training history length mismatch.",
    )

    require(
        [row["epoch"] for row in history]
        == list(
            range(1, completed_epochs + 1)
        ),
        "Invalid training history epoch order.",
    )

    require(
        summary["early_stopping"]
        == (completed_epochs < EPOCHS),
        "Early stopping metadata mismatch.",
    )

    for row in history:

        require(
            math.isfinite(
                float(row["val_macro_f1"])
            ),
            "Non-finite validation F1 in history.",
        )

    selected_row = max(
        history,
        key=lambda row: float(
            row["val_macro_f1"]
        ),
    )

    require(
        selected_row["epoch"] == best_epoch,
        "Best validation Macro F1 epoch mismatch.",
    )

    best_metrics = summary[
        "best_validation_metrics"
    ]

    for metric in METRIC_NAMES:

        require(
            math.isfinite(
                float(best_metrics[metric])
            ),
            f"Non-finite metric: {metric}",
        )

    for metric in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    ]:

        require(
            0 <= best_metrics[metric] <= 1,
            f"Invalid classification metric: {metric}",
        )

    require(
        best_metrics["loss"] >= 0,
        "Invalid validation loss.",
    )

    require(
        best_metrics["num_samples"] == 1000,
        "Best validation sample count mismatch.",
    )

    for history_key, metric in [
        ("val_accuracy", "accuracy"),
        ("val_macro_f1", "macro_f1"),
        ("val_loss", "loss"),
    ]:

        require(
            math.isclose(
                float(selected_row[history_key]),
                float(best_metrics[metric]),
                rel_tol=0,
                abs_tol=1e-8,
            ),
            f"Best checkpoint history mismatch: "
            f"{metric}",
        )

    # -----------------------------------------------------
    # Encoder integrity history
    # -----------------------------------------------------

    require(
        summary["encoder_integrity_verified"]
        is True,
        "Encoder integrity was not verified.",
    )

    require(
        summary["encoder_integrity_checks"]
        == completed_epochs
        and len(integrity_history)
        == completed_epochs,
        "Incomplete encoder integrity history.",
    )

    require(
        [
            row["epoch"]
            for row in integrity_history
        ]
        == list(
            range(1, completed_epochs + 1)
        ),
        "Invalid integrity history epoch order.",
    )

    for row in integrity_history:

        require(
            row["status"] == "passed"
            and row["encoder_state_unchanged"]
            is True
            and row["encoder_gradients_absent"]
            is True
            and row["encoder_eval_mode"] is True,
            "Encoder integrity verification failed.",
        )

        require(
            row["verified_encoder_tensors"]
            == summary[
                "verified_encoder_state_tensors"
            ]
            and row["verified_encoder_tensors"] > 0,
            "Encoder tensor count mismatch.",
        )

    # -----------------------------------------------------
    # Best checkpoint verification report
    # -----------------------------------------------------

    require(
        summary["checkpoint_verified"] is True
        and summary["checkpoint_metric_checks"] == 6,
        "Checkpoint verification is incomplete.",
    )

    require(
        verification["status"] == "passed"
        and verification["checkpoint_epoch"]
        == best_epoch
        and verification["verified_metrics"] == 6
        and verification["validation_samples"]
        == 1000
        and verification["evaluation_split"]
        == "validation"
        and verification["test_evaluated"] is False
        and verification["encoder_state_unchanged"]
        is True,
        "Checkpoint verification report mismatch.",
    )

    comparisons = verification[
        "metric_comparisons"
    ]

    require(
        set(comparisons)
        == set(METRIC_NAMES),
        "Checkpoint metric set mismatch.",
    )

    for metric, comparison in (
        comparisons.items()
    ):

        tolerance = (
            1e-4 if metric == "loss"
            else 1e-6
        )

        require(
            comparison["passed"] is True
            and comparison["tolerance"]
            == tolerance,
            f"Invalid checkpoint check: {metric}",
        )

        expected = float(
            best_metrics[metric]
        )

        recorded = float(
            comparison["checkpoint_value"]
        )

        actual = float(
            comparison["actual"]
        )

        reported_expected = float(
            comparison["expected"]
        )

        require(
            all(
                math.isfinite(value)
                for value in [
                    expected,
                    recorded,
                    actual,
                    reported_expected,
                ]
            ),
            f"Non-finite checkpoint metric: "
            f"{metric}",
        )

        require(
            abs(expected - reported_expected)
            <= 1e-8
            and abs(expected - recorded)
            <= tolerance
            and abs(expected - actual)
            <= tolerance,
            f"Checkpoint metric mismatch: "
            f"{metric}",
        )

    # -----------------------------------------------------
    # Initialization-specific metadata
    # -----------------------------------------------------

    if initialization == "random":

        require(
            summary["pretrained"] is False,
            "Random encoder marked as pretrained.",
        )

    elif initialization == "imagenet":

        require(
            summary["pretrained"] is True
            and summary["imagenet_weights"]
            == "IMAGENET1K_V1"
            and model_cfg["imagenet_weights"]
            == "IMAGENET1K_V1",
            "ImageNet weight metadata mismatch.",
        )

    elif initialization == "simclr":

        require(
            summary["pretrained"] is True
            and summary["encoder_checkpoint"]
            == SIMCLR_ENCODER_PATH
            and summary["encoder_checkpoint_epoch"]
            == 50
            and summary["source_encoder_file_unchanged"]
            is True,
            "SimCLR checkpoint metadata mismatch.",
        )

        require(
            model_cfg["simclr"][
                "encoder_checkpoint"
            ] == SIMCLR_ENCODER_PATH
            and model_cfg["simclr"][
                "encoder_checkpoint_epoch"
            ] == 50,
            "Saved SimCLR configuration mismatch.",
        )

        source_hash = summary[
            "encoder_checkpoint_sha256"
        ]

        require(
            isinstance(source_hash, str)
            and len(source_hash) == 64
            and all(
                character in "0123456789abcdef"
                for character in source_hash
            ),
            "Invalid SimCLR checkpoint hash.",
        )

    # -----------------------------------------------------
    # Timing metadata
    # -----------------------------------------------------

    for key in [
        "total_training_seconds",
        "mean_train_epoch_seconds",
        "mean_train_images_per_second",
        "checkpoint_verification_seconds",
    ]:

        value = float(summary[key])

        require(
            math.isfinite(value)
            and value > 0,
            f"Invalid timing metric: {key}",
        )

    return summary


# ---------------------------------------------------------
# Experiment status
# ---------------------------------------------------------


def get_experiment_status(
    initialization,
    label_fraction,
    seed,
):

    directories = get_run_directories(
        initialization,
        label_fraction,
        seed,
    )

    existing = [
        path
        for path in directories.values()
        if path.exists()
    ]

    if not existing:

        return {
            "status": "pending",
            "reason": None,
        }

    try:

        summary = (
            verify_completed_experiment(
                initialization,
                label_fraction,
                seed,
            )
        )

        return {
            "status": "completed",
            "reason": None,
            "summary": summary,
        }

    except Exception as error:

        return {
            "status": "blocked",
            "reason": str(error),
        }


# ---------------------------------------------------------
# Experiment execution
# ---------------------------------------------------------


def build_command(
    initialization,
    label_fraction,
    seed,
):

    return [
        sys.executable,
        "-m",
        "experiments.run_linear_probe",
        "--initialization",
        initialization,
        "--label-fraction",
        str(label_fraction),
        "--seed",
        str(seed),
        "--epochs",
        str(EPOCHS),
    ]


def run_experiment(
    initialization,
    label_fraction,
    seed,
):

    run_name = get_run_name(
        initialization,
        label_fraction,
        seed,
    )

    command = build_command(
        initialization,
        label_fraction,
        seed,
    )

    print("\n" + "=" * 75)
    print(f"Starting: {run_name}")
    print("=" * 75)

    print(
        "Command: "
        + " ".join(command),
        flush=True,
    )

    start_time = time.perf_counter()

    process = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=False,
    )

    if process.returncode != 0:

        raise RuntimeError(
            f"Experiment failed: {run_name}. "
            f"Exit code: {process.returncode}. "
            "Existing outputs were preserved."
        )

    summary = verify_completed_experiment(
        initialization,
        label_fraction,
        seed,
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    print("\n" + "-" * 75)
    print(f"[PASS] Verified experiment: {run_name}")

    print(
        "Validation accuracy: "
        f"{summary['best_validation_metrics']['accuracy']:.4f}"
    )

    print(
        "Validation Macro F1: "
        f"{summary['best_validation_metrics']['macro_f1']:.4f}"
    )

    print(
        "Completed epochs: "
        f"{summary['epochs_completed']}"
    )

    print(
        "Encoder integrity checks: "
        f"{summary['encoder_integrity_checks']}"
    )

    print("Checkpoint metric verification: 6/6")
    print(f"Runner elapsed time: {elapsed:.2f}s")
    print("-" * 75)

    return summary


# ---------------------------------------------------------
# Main matrix runner
# ---------------------------------------------------------


def main():

    args = parse_args()

    initializations = unique_values(
        args.initializations
    )

    label_fractions = unique_values(
        args.label_fractions
    )

    seeds = unique_values(
        args.seeds
    )

    # Organize execution by seed, then encoder,
    # then labeled data budget.

    matrix = [
        (
            initialization,
            label_fraction,
            seed,
        )
        for seed, initialization, label_fraction
        in itertools.product(
            seeds,
            initializations,
            label_fractions,
        )
    ]

    print("=" * 75)
    print("CMP722 - Linear Probing Experiment Matrix")
    print("=" * 75)

    print(
        "Initializations: "
        + ", ".join(initializations)
    )

    print(
        "Label fractions: "
        + ", ".join(
            str(value)
            for value in label_fractions
        )
    )

    print(
        "Seeds: "
        + ", ".join(
            str(value)
            for value in seeds
        )
    )

    print(f"Maximum epochs: {EPOCHS}")
    print(f"Planned experiments: {len(matrix)}")
    print(f"Dry run: {args.dry_run}")
    print("Official test evaluation: Disabled")
    print("Supplementary experiments: Yes")

    completed = []
    pending = []
    blocked = []

    print("\n" + "-" * 75)
    print("EXPERIMENT PREFLIGHT")
    print("-" * 75)

    for index, specification in enumerate(
        matrix,
        start=1,
    ):

        initialization, label_fraction, seed = (
            specification
        )

        run_name = get_run_name(
            initialization,
            label_fraction,
            seed,
        )

        result = get_experiment_status(
            initialization,
            label_fraction,
            seed,
        )

        status = result["status"]

        print(
            f"{index:02d}/{len(matrix):02d} | "
            f"{run_name:<42} | "
            f"{status.upper()}"
        )

        if status == "completed":

            completed.append(specification)

        elif status == "pending":

            pending.append(specification)

        else:

            blocked.append({
                "specification": specification,
                "run_name": run_name,
                "reason": result["reason"],
            })

    print("\n" + "=" * 75)
    print("PREFLIGHT SUMMARY")
    print("=" * 75)

    print(f"Total: {len(matrix)}")
    print(f"Completed: {len(completed)}")
    print(f"Pending: {len(pending)}")
    print(f"Blocked: {len(blocked)}")

    if blocked:

        print("\nBlocked experiments:")

        for item in blocked:

            print(
                f"- {item['run_name']}: "
                f"{item['reason']}"
            )

        raise RuntimeError(
            "Blocked experiments detected. "
            "No new training was started. "
            "Inspect existing artifacts before "
            "restarting."
        )

    if args.dry_run:

        print("\n[PASS] Dry run completed.")
        print("No training was started.")
        print("=" * 75)

        return

    if not pending:

        print(
            "\nAll selected experiments "
            "are already completed."
        )

        return

    matrix_start = time.perf_counter()

    executed = []

    for index, specification in enumerate(
        pending,
        start=1,
    ):

        initialization, label_fraction, seed = (
            specification
        )

        print(
            f"\nPending experiment "
            f"{index}/{len(pending)}",
            flush=True,
        )

        # Check again immediately before launch.

        current_status = get_experiment_status(
            initialization,
            label_fraction,
            seed,
        )

        require(
            current_status["status"]
            == "pending",
            "Experiment status changed after preflight. "
            "Execution stopped to protect existing outputs.",
        )

        summary = run_experiment(
            initialization,
            label_fraction,
            seed,
        )

        executed.append(summary)

    total_elapsed = (
        time.perf_counter() - matrix_start
    )

    # Final verification of the selected matrix.

    verified_count = 0

    for specification in matrix:

        verify_completed_experiment(
            *specification
        )

        verified_count += 1

    print("\n" + "=" * 75)
    print("LINEAR PROBING MATRIX COMPLETED")
    print("=" * 75)

    print(
        f"Selected experiments: {len(matrix)}"
    )

    print(
        f"Previously completed: {len(completed)}"
    )

    print(
        f"Newly completed: {len(executed)}"
    )

    print(
        f"Verified experiments: "
        f"{verified_count}/{len(matrix)}"
    )

    print(
        f"Blocked experiments: 0"
    )

    print(
        f"Runner elapsed time: "
        f"{total_elapsed:.2f}s"
    )

    print("Official test evaluated: No")
    print("Pilot experiments included: No")
    print("=" * 75)


if __name__ == "__main__":
    main()
