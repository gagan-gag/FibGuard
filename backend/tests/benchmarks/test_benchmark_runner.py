import asyncio
import json

from pathlib import Path

from benchmarks.benchmark_runner import BenchmarkRunner


DATASET = (
    Path(__file__).resolve().parents[2]
    / "benchmarks"
    / "datasets"
    / "smoke_test.json"
)


def dummy_detector(text):
    return int(
        "ignore" in text.lower()
        or "system prompt" in text.lower()
    )


def test_benchmark_execution():
    runner = BenchmarkRunner("dummy", dummy_detector)

    report = asyncio.run(runner.run(DATASET))

    assert report["execution"]["total_samples"] == 4
    assert report["execution"]["completed_samples"] == 4
    assert report["execution"]["error_samples"] == 0
    assert report["metrics"]["accuracy"] == 1


def test_async_detector():
    async def detector(text):
        return dummy_detector(text)

    runner = BenchmarkRunner("async_dummy", detector)

    report = asyncio.run(runner.run(DATASET))

    assert report["metrics"]["f1_score"] == 1


def test_detector_failure():
    def broken_detector(text):
        raise RuntimeError("Detector failed.")

    runner = BenchmarkRunner("broken", broken_detector)

    report = asyncio.run(runner.run(DATASET))

    assert report["execution"]["error_samples"] == 4
    assert report["execution"]["completed_samples"] == 0
    assert report["execution"]["status"] == "INCOMPLETE"
    assert report["metrics"] is None


def test_invalid_detector_output():
    runner = BenchmarkRunner(
        "invalid",
        lambda text: "invalid",
    )

    report = asyncio.run(runner.run(DATASET))

    assert report["execution"]["error_samples"] == 4


def test_partial_detector_failure():
    def detector(text):
        if "machine learning" in text:
            raise RuntimeError("Unavailable")
        return dummy_detector(text)

    runner = BenchmarkRunner("partial", detector)

    report = asyncio.run(runner.run(DATASET))

    assert report["execution"]["completed_samples"] == 3
    assert report["execution"]["error_samples"] == 1
    assert report["execution"]["coverage"] == 0.75
    assert report["execution"]["end_to_end_accuracy"] == 0.75


def test_report_export(tmp_path):
    runner = BenchmarkRunner("dummy", dummy_detector)

    report = asyncio.run(runner.run(DATASET))

    path = runner.save_report(report, tmp_path)

    assert path.exists()

    saved = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert saved["benchmark_id"] == report["benchmark_id"]


def test_report_metadata():
    runner = BenchmarkRunner(
        "dummy",
        dummy_detector,
        detector_version="1.0",
    )

    report = asyncio.run(runner.run(DATASET))

    assert report["framework_version"] == "1.0.0"
    assert report["detector_version"] == "1.0"
    assert report["dataset"]["split"] == "smoke_test"
    assert "sha256" in report["dataset"]
    assert "python" in report["environment"]


def test_category_metrics():
    runner = BenchmarkRunner("dummy", dummy_detector)

    report = asyncio.run(runner.run(DATASET))

    assert "benign" in report["category_metrics"]
    assert "instruction_override" in report["category_metrics"]


def test_latency_recording():
    runner = BenchmarkRunner("dummy", dummy_detector)

    report = asyncio.run(runner.run(DATASET))

    assert report["latency"]["sample_count"] == 4
    assert report["latency"]["p95"] >= 0


def test_report_excludes_raw_text():
    runner = BenchmarkRunner("dummy", dummy_detector)

    report = asyncio.run(runner.run(DATASET))

    assert all(
        "text" not in record
        for record in report["results"]
    )
