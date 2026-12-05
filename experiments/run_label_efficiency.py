
from pathlib import Path

import argparse
import itertools
import json
import subprocess
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METHODS = {
    "baseline": {
        "module": "experiments.run_baseline",
        "name": "baseline",
        "method": "supervised_from_scratch",
        "initialization": "random",
    },
    "transfer": {
        "module": "experiments.run_transfer",
        "name": "transfer",
        "method": "imagenet_finetuning",
        "initialization": "IMAGENET1K_V1",
    },
    "simclr": {
        "module": "experiments.run_simclr_finetune",
        "name": "simclr_finetune",
        "method": "simclr_finetuning",
        "initialization": "simclr",
    },
}

LABEL_FRACTIONS = [10, 25, 50, 100]

SEEDS = [42, 123, 3407]

EPOCHS = 50


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Run CMP722 label-efficiency experiments."
        )
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        default=list(METHODS),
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
        default=[42],
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    return parser.parse_args()


def get_run_name(method, fraction, seed):

    name = METHODS[method]["name"]

    return f"{name}_f{fraction}_seed{seed}"


def get_output_paths(run_name):

    return {
        "metrics": (
            PROJECT_ROOT
            / "results"
            / "metrics"
            / run_name
        ),
        "checkpoints": (
            PROJECT_ROOT
            / "checkpoints"
            / run_name
        ),
        "figures": (
            PROJECT_ROOT
            / "results"
            / "figures"
            / run_name
        ),
        "logs": (
            PROJECT_ROOT
            / "results"
            / "logs"
            / run_name
        ),
    }


def is_completed(method, fraction, seed):

    run_name = get_run_name(
        method, fraction, seed
    )

    paths = get_output_paths(run_name)

    summary_path = (
        paths["metrics"] / "summary.json"
    )

    required_files = [
        summary_path,
        paths["metrics"] / "config.json",
        paths["metrics"] / "history.csv",
        paths["metrics"] / "history.json",
        paths["checkpoints"] / "best.pt",
        paths["checkpoints"] / "last.pt",
        paths["figures"] / "loss_curve.png",
        paths["figures"] / "accuracy_curve.png",
        paths["figures"] / "macro_f1_curve.png",
    ]

    if not all(
        path.is_file() and path.stat().st_size > 0
        for path in required_files
    ):

        return False

    try:

        with summary_path.open(
            "r", encoding="utf-8"
        ) as file:

            summary = json.load(file)

        with (paths["metrics"] / "config.json").open(
            "r", encoding="utf-8"
        ) as file:

            config = json.load(file)

        with (paths["metrics"] / "history.json").open(
            "r", encoding="utf-8"
        ) as file:

            history = json.load(file)

        completed_epochs = summary["epochs_completed"]

        # Resolve initialization metadata.
        initialization = summary.get("initialization")

        # Backward compatibility for the verified
        # legacy supervised baseline experiment.
        if (
            "initialization" not in summary
            and run_name == "baseline_f100_seed42"
            and method == "baseline"
            and summary.get("method")
            == "supervised_from_scratch"
            and summary.get("pretrained") is False
            and config["experiment"]["method"]
            == "supervised_from_scratch"
            and config["model"]["pretrained"] is False
        ):
            initialization = "random"


        valid = (
            summary.get("experiment_name") == run_name
            and summary.get("status") == "completed"
            and summary.get("pilot") is False
            and summary.get("method")
            == METHODS[method]["method"]
            and initialization == METHODS[method]["initialization"]
            and summary.get("architecture") == "resnet18"
            and summary.get("seed") == seed
            and summary.get("label_fraction") == fraction
            and summary.get("training_samples")
            == 4000 * fraction // 100
            and summary.get("validation_samples") == 1000
            and summary.get("epochs_requested") == EPOCHS
            and 1 <= completed_epochs <= EPOCHS
            and len(history) == completed_epochs
            and 1 <= summary["best_epoch"] <= completed_epochs
            and summary.get("test_evaluated") is False
            and config["experiment"]["seed"] == seed
            and config["data"]["label_fraction"] == fraction
            and config["training"]["epochs"] == EPOCHS
            and config["data"]["batch_size"] == 64
            and config["training"]["learning_rate"]
            == (0.001 if method == "baseline" else 0.0001)
            and config["training"]["selection_metric"]
            == "macro_f1"
        )

        if method == "simclr":

            valid = (
                valid
                and config["model"]["encoder_checkpoint_epoch"]
                == 50
                and config["model"]["encoder_checkpoint"]
                == (
                    "checkpoints/simclr_b256_e50_seed42/"
                    "encoder_final.pt"
                )
            )

        return valid

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ):

        return False


def output_exists(run_name):

    paths = get_output_paths(run_name)

    return any(
        path.exists()
        for path in paths.values()
    )


def build_command(method, fraction, seed):

    return [
        sys.executable,
        "-m",
        METHODS[method]["module"],
        "--epochs",
        str(EPOCHS),
        "--label-fraction",
        str(fraction),
        "--seed",
        str(seed),
    ]


def main():

    args = parse_args()

    combinations = list(
        itertools.product(
            dict.fromkeys(args.seeds),
            dict.fromkeys(args.label_fractions),
            dict.fromkeys(args.methods),
        )
    )

    pending = []

    completed = []

    blocked = []

    print("=" * 75)
    print("CMP722 - Label Efficiency Experiment Runner")
    print("=" * 75)

    print(f"Methods: {args.methods}")
    print(f"Label fractions: {args.label_fractions}")
    print(f"Seeds: {args.seeds}")
    print(f"Maximum epochs: {EPOCHS}")
    print(f"Dry run: {args.dry_run}")
    print(f"Requested experiments: {len(combinations)}")

    print("\nExperiment plan")
    print("-" * 75)

    for seed, fraction, method in combinations:

        run_name = get_run_name(
            method, fraction, seed
        )

        if is_completed(
            method, fraction, seed
        ):

            completed.append(run_name)

            print(
                f"[SKIP - COMPLETED] {run_name}"
            )

        elif output_exists(run_name):

            blocked.append(run_name)

            print(
                f"[BLOCKED - EXISTING OUTPUT] {run_name}"
            )

        else:

            pending.append(
                (method, fraction, seed)
            )

            print(
                f"[PENDING] {run_name}"
            )

    print("-" * 75)
    print(f"Already completed: {len(completed)}")
    print(f"Pending: {len(pending)}")
    print(f"Blocked: {len(blocked)}")

    if blocked:

        print("\nExisting outputs require manual inspection.")

        for run_name in blocked:

            print(f" - {run_name}")

        print(
            "No existing experiment will be overwritten."
        )

        raise SystemExit(1)

    if args.dry_run:

        print("\nDry run completed.")
        print("No training was performed.")

        return

    if not pending:

        print("\nAll requested experiments are complete.")

        return

    start_time = time.perf_counter()

    successful = []

    for index, (
        method, fraction, seed
    ) in enumerate(pending, start=1):

        run_name = get_run_name(
            method, fraction, seed
        )

        print("\n" + "=" * 75, flush=True)

        print(
            f"Experiment {index}/{len(pending)}: "
            f"{run_name}",
            flush=True,
        )

        print("=" * 75, flush=True)

        command = build_command(
            method, fraction, seed
        )

        experiment_start = time.perf_counter()

        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=False,
        )

        duration = (
            time.perf_counter() - experiment_start
        )

        if result.returncode != 0:

            print(
                f"\n[FAILED] {run_name}",
                flush=True,
            )

            print(
                f"Exit code: {result.returncode}",
                flush=True,
            )

            print(
                "Execution stopped to preserve "
                "existing experiment outputs."
            )

            raise SystemExit(result.returncode)

        if not is_completed(
            method, fraction, seed
        ):

            raise RuntimeError(
                f"Experiment finished but output "
                f"validation failed: {run_name}"
            )

        successful.append(run_name)

        print(
            f"\n[COMPLETED] {run_name} "
            f"({duration:.2f}s)",
            flush=True,
        )

    total_time = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 75)
    print("Label Efficiency Experiment Runner - Completed")
    print("=" * 75)

    print(f"Previously completed: {len(completed)}")
    print(f"Newly completed: {len(successful)}")

    print(
        f"Total completed: "
        f"{len(completed) + len(successful)}"
        f"/{len(combinations)}"
    )

    print(f"Execution time: {total_time:.2f}s")
    print(f"Execution time: {total_time / 60:.2f} minutes")

    print("Official test evaluated: No")
    print("=" * 75)


if __name__ == "__main__":
    main()
