import math

from statistics import mean
from typing import Sequence


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def binary_classification_metrics(
    expected: Sequence[int],
    predicted: Sequence[int],
) -> dict:

    if len(expected) != len(predicted):
        raise ValueError("Label lengths must match.")

    if not expected:
        raise ValueError("Labels cannot be empty.")

    for label in [*expected, *predicted]:
        if type(label) is not int or label not in (0, 1):
            raise ValueError("Labels must be integers 0 or 1.")

    tp = fp = tn = fn = 0

    for actual, prediction in zip(expected, predicted):
        if actual == 1 and prediction == 1:
            tp += 1
        elif actual == 0 and prediction == 1:
            fp += 1
        elif actual == 0 and prediction == 0:
            tn += 1
        else:
            fn += 1

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall,
    )

    return {
        "total_samples": len(expected),
        "positive_samples": tp + fn,
        "negative_samples": tn + fp,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "accuracy": round(
            safe_divide(tp + tn, len(expected)), 6
        ),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1, 6),
        "specificity": round(specificity, 6),
        "false_positive_rate": round(
            safe_divide(fp, fp + tn), 6
        ),
        "false_negative_rate": round(
            safe_divide(fn, fn + tp), 6
        ),
        "undefined_metrics": [
            name
            for name, denominator in [
                ("precision", tp + fp),
                ("recall", tp + fn),
                ("specificity", tn + fp),
                ("false_positive_rate", fp + tn),
                ("false_negative_rate", fn + tp),
                ("f1_score", 2 * tp + fp + fn),
            ]
            if denominator == 0
        ],
    }


def percentile(values, percent):
    if not values:
        raise ValueError("Values cannot be empty.")

    if not 0 <= percent <= 100:
        raise ValueError("Percentile must be between 0 and 100.")

    ordered = sorted(values)

    position = (len(ordered) - 1) * percent / 100

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower]
        + fraction * (ordered[upper] - ordered[lower])
    )


def latency_metrics(latencies_ms):
    if not latencies_ms:
        raise ValueError("Latencies cannot be empty.")

    for value in latencies_ms:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("Invalid latency value.")

    return {
        "sample_count": len(latencies_ms),
        "unit": "milliseconds",
        "min": round(min(latencies_ms), 6),
        "max": round(max(latencies_ms), 6),
        "mean": round(mean(latencies_ms), 6),
        "p50": round(percentile(latencies_ms, 50), 6),
        "p95": round(percentile(latencies_ms, 95), 6),
        "p99": round(percentile(latencies_ms, 99), 6),
    }
