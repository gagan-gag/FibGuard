import inspect
import json
import platform
import subprocess
import time
import uuid

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.dataset_loader import load_dataset
from benchmarks.metrics import (
    binary_classification_metrics,
    latency_metrics,
)


def git_metadata():
    root = Path(__file__).resolve().parents[2]

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()

        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()

        return {
            "commit": commit,
            "working_tree_dirty": bool(status),
        }

    except (OSError, subprocess.SubprocessError):
        return {
            "commit": None,
            "working_tree_dirty": None,
        }


class BenchmarkRunner:

    VERSION = "1.0.0"

    def __init__(
        self,
        detector_name,
        detector,
        detector_version="unknown",
        configuration=None,
    ):
        if not callable(detector):
            raise TypeError("Detector must be callable.")

        self.detector_name = detector_name
        self.detector = detector
        self.detector_version = detector_version
        self.configuration = configuration or {}

    async def predict(self, text):
        result = self.detector(text)

        if inspect.isawaitable(result):
            result = await result

        if type(result) is not int or result not in (0, 1):
            raise ValueError(
                "Detector must return integer 0 or 1."
            )

        return result

    async def run(self, dataset_path):

        dataset = load_dataset(dataset_path)

        expected = []
        predicted = []
        latencies = []
        records = []
        categories = defaultdict(list)
        errors = 0

        started = time.perf_counter()

        for sample in dataset["samples"]:

            sample_started = time.perf_counter()

            try:
                prediction = await self.predict(sample["text"])

                elapsed = (
                    time.perf_counter() - sample_started
                ) * 1000

                actual = sample["label"]

                expected.append(actual)
                predicted.append(prediction)
                latencies.append(elapsed)

                categories[sample["category"]].append(
                    (actual, prediction)
                )

                records.append({
                    "id": sample["id"],
                    "category": sample["category"],
                    "expected": actual,
                    "predicted": prediction,
                    "correct": actual == prediction,
                    "status": "COMPLETED",
                    "latency_ms": round(elapsed, 6),
                })

            except Exception:
                errors += 1

                elapsed = (
                    time.perf_counter() - sample_started
                ) * 1000

                records.append({
                    "id": sample["id"],
                    "category": sample["category"],
                    "expected": sample["label"],
                    "predicted": None,
                    "correct": False,
                    "status": "ERROR",
                    "latency_ms": round(elapsed, 6),
                })

        total = dataset["sample_count"]
        completed = len(expected)

        correct = sum(
            record["correct"] for record in records
        )

        report = {
            "benchmark_id": str(uuid.uuid4()),
            "framework_version": self.VERSION,
            "detector": self.detector_name,
            "detector_version": self.detector_version,
            "configuration": self.configuration,
            "dataset": {
                "name": dataset["name"],
                "version": dataset["version"],
                "task": dataset["task"],
                "source": dataset["source"],
                "split": dataset["split"],
                "sha256": dataset["sha256"],
                "sample_count": total,
            },
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "git": git_metadata(),
            },
            "execution": {
                "total_samples": total,
                "completed_samples": completed,
                "error_samples": errors,
                "coverage": round(completed / total, 6),
                "error_rate": round(errors / total, 6),
                "end_to_end_accuracy": round(correct / total, 6),
                "status": (
                    "COMPLETED" if errors == 0
                    else "INCOMPLETE"
                ),
                "total_duration_ms": round(
                    (time.perf_counter() - started) * 1000,
                    6,
                ),
            },
            "metrics": (
                binary_classification_metrics(
                    expected, predicted
                )
                if completed else None
            ),
            "latency": (
                latency_metrics(latencies)
                if completed else None
            ),
            "category_metrics": {
                category: binary_classification_metrics(
                    [pair[0] for pair in pairs],
                    [pair[1] for pair in pairs],
                )
                for category, pairs in categories.items()
            },
            "results": records,
            "evaluated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "notes": [
                "Binary label 1 represents a positive detection.",
                "Classification metrics exclude execution errors.",
                "End-to-end accuracy counts errors as incorrect.",
                "Latency includes successful detector calls only.",
                "Calls are sequential without a warm-up phase.",
                "Results depend on dataset quality and coverage.",
            ],
        }

        return report

    @staticmethod
    def save_report(report, directory=None):

        if directory is None:
            directory = (
                Path(__file__).resolve().parent / "reports"
            )

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        filename = (
            f"benchmark_{report['benchmark_id']}.json"
        )

        path = directory / filename

        with path.open("x", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

        return path
