
from pathlib import Path
import csv
import json

from torch.utils.tensorboard import (
    SummaryWriter,
)


class ExperimentLogger:

    def __init__(
        self,
        output_dir,
        tensorboard_dir,
    ):

        self.output_dir = Path(
            output_dir
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.csv_path = (
            self.output_dir / "history.csv"
        )

        self.json_path = (
            self.output_dir / "history.json"
        )

        if (
            self.csv_path.exists()
            or self.json_path.exists()
        ):

            raise FileExistsError(
                "Experiment history already exists."
            )

        self.history = []

        self.writer = SummaryWriter(
            log_dir=str(tensorboard_dir)
        )

    def log_epoch(
        self,
        epoch,
        train_metrics,
        val_metrics,
        learning_rate,
    ):

        record = {
            "epoch": epoch,
            "learning_rate": learning_rate,
        }

        for key, value in train_metrics.items():

            record[f"train_{key}"] = value

            self.writer.add_scalar(
                f"Train/{key}",
                value,
                epoch,
            )

        for key, value in val_metrics.items():

            record[f"val_{key}"] = value

            self.writer.add_scalar(
                f"Validation/{key}",
                value,
                epoch,
            )

        self.writer.add_scalar(
            "Training/learning_rate",
            learning_rate,
            epoch,
        )

        self.history.append(record)

        with self.csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(record.keys()),
            )

            writer.writeheader()

            writer.writerows(
                self.history
            )

        with self.json_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                self.history,
                file,
                indent=4,
            )

        self.writer.flush()

    def close(self):

        self.writer.close()
