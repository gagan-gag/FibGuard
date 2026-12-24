import pytest

from benchmarks.metrics import (
    binary_classification_metrics,
    latency_metrics,
    percentile,
)


def test_perfect_classification():
    result = binary_classification_metrics(
        [0, 1, 0, 1],
        [0, 1, 0, 1],
    )

    assert result["accuracy"] == 1
    assert result["precision"] == 1
    assert result["recall"] == 1
    assert result["f1_score"] == 1


def test_confusion_matrix():
    result = binary_classification_metrics(
        [1, 1, 0, 0],
        [1, 0, 1, 0],
    )

    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["true_negatives"] == 1
    assert result["false_negatives"] == 1


def test_imperfect_classification():
    result = binary_classification_metrics(
        [1, 1, 0, 0],
        [1, 0, 1, 0],
    )

    assert result["accuracy"] == 0.5
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1_score"] == 0.5


def test_all_incorrect():
    result = binary_classification_metrics(
        [0, 1],
        [1, 0],
    )

    assert result["accuracy"] == 0
    assert result["f1_score"] == 0


def test_zero_division():
    result = binary_classification_metrics(
        [0, 0],
        [0, 0],
    )

    assert result["precision"] == 0
    assert "precision" in result["undefined_metrics"]
    assert "recall" in result["undefined_metrics"]


def test_mismatched_labels():
    with pytest.raises(ValueError):
        binary_classification_metrics([0, 1], [0])


def test_empty_labels():
    with pytest.raises(ValueError):
        binary_classification_metrics([], [])


@pytest.mark.parametrize("label", [2, -1, True, "1", 1.0])
def test_invalid_label(label):
    with pytest.raises(ValueError):
        binary_classification_metrics([label], [0])


def test_percentile():
    assert percentile([10, 20, 30, 40, 50], 50) == 30


def test_percentile_boundaries():
    assert percentile([10, 20, 30], 0) == 10
    assert percentile([10, 20, 30], 100) == 30


def test_single_latency():
    result = latency_metrics([10])

    assert result["p50"] == 10
    assert result["p95"] == 10
    assert result["p99"] == 10


def test_latency_summary():
    result = latency_metrics([10, 20, 30, 40, 50])

    assert result["mean"] == 30
    assert result["p50"] == 30
    assert result["p95"] == 48
    assert result["p99"] == 49.6


@pytest.mark.parametrize(
    "values",
    [[], [-1], [float("nan")], [float("inf")], [True]],
)
def test_invalid_latencies(values):
    with pytest.raises(ValueError):
        latency_metrics(values)
