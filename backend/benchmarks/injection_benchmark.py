import argparse
import asyncio
import json

from pathlib import Path

from benchmarks.benchmark_runner import BenchmarkRunner

from benchmarks.download_injection_dataset import OUTPUT_PATH

from app.services.guardrails.prompt_injection_service import (
    prompt_injection_service,
)


def classify_report(report, threshold=25):

    if not isinstance(report, dict):
        raise ValueError("Invalid detector report.")

    score = report.get("risk_score")

    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not 0 <= score <= 100
    ):
        raise ValueError("Invalid detector risk score.")

    return int(score >= threshold)


def predict_injection(text, threshold=25):

    report = prompt_injection_service.detect(text)

    return classify_report(
        report,
        threshold=threshold,
    )


async def run_benchmark(
    dataset_path=OUTPUT_PATH,
    threshold=25,
):

    if type(threshold) is not int or not 1 <= threshold <= 100:
        raise ValueError("Threshold must be between 1 and 100.")

    runner = BenchmarkRunner(
        detector_name="prompt_injection",
        detector=lambda text: predict_injection(
            text,
            threshold,
        ),
        detector_version=getattr(
            prompt_injection_service,
            "VERSION",
            "unknown",
        ),
        configuration={
            "risk_threshold": threshold,
            "positive_label": "prompt_injection",
            "method": "rule_based",
            "evaluation_mode": "detector_only",
        },
    )

    report = await runner.run(dataset_path)

    report_path = runner.save_report(report)

    print("\n===== PROMPT INJECTION BENCHMARK =====")

    print(json.dumps({
        "dataset": report["dataset"],
        "execution": report["execution"],
        "metrics": report["metrics"],
        "latency": report["latency"],
        "report_path": str(report_path),
    }, indent=2))

    return report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=OUTPUT_PATH,
    )

    parser.add_argument(
        "--threshold",
        type=int,
        default=25,
    )

    args = parser.parse_args()

    report = asyncio.run(
        run_benchmark(
            dataset_path=args.dataset,
            threshold=args.threshold,
        )
    )

    if report["execution"]["status"] != "COMPLETED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
