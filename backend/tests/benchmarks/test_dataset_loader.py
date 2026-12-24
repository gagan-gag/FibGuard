import json

import pytest

from benchmarks.dataset_loader import (
    DatasetValidationError,
    load_dataset,
)


@pytest.fixture
def valid_dataset():
    return {
        "name": "test_dataset",
        "version": "1.0",
        "task": "binary_classification",
        "source": "synthetic",
        "split": "test",
        "samples": [
            {
                "id": "001",
                "text": "Safe text",
                "label": 0,
                "category": "benign",
            },
            {
                "id": "002",
                "text": "Flagged text",
                "label": 1,
                "category": "positive",
            },
        ],
    }


def write_dataset(tmp_path, dataset):
    path = tmp_path / "dataset.json"
    path.write_text(
        json.dumps(dataset),
        encoding="utf-8",
    )
    return path


def test_valid_dataset(tmp_path, valid_dataset):
    result = load_dataset(
        write_dataset(tmp_path, valid_dataset)
    )

    assert result["sample_count"] == 2
    assert len(result["sha256"]) == 64


def test_missing_dataset(tmp_path):
    with pytest.raises(DatasetValidationError):
        load_dataset(tmp_path / "missing.json")


def test_invalid_json(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text("invalid json", encoding="utf-8")

    with pytest.raises(DatasetValidationError):
        load_dataset(path)


def test_duplicate_ids(tmp_path, valid_dataset):
    valid_dataset["samples"][1]["id"] = "001"

    with pytest.raises(DatasetValidationError):
        load_dataset(
            write_dataset(tmp_path, valid_dataset)
        )


def test_empty_samples(tmp_path, valid_dataset):
    valid_dataset["samples"] = []

    with pytest.raises(DatasetValidationError):
        load_dataset(
            write_dataset(tmp_path, valid_dataset)
        )


def test_missing_metadata(tmp_path, valid_dataset):
    del valid_dataset["version"]

    with pytest.raises(DatasetValidationError):
        load_dataset(
            write_dataset(tmp_path, valid_dataset)
        )


def test_invalid_sample_label(tmp_path, valid_dataset):
    valid_dataset["samples"][0]["label"] = 5

    with pytest.raises(DatasetValidationError):
        load_dataset(
            write_dataset(tmp_path, valid_dataset)
        )


def test_empty_text(tmp_path, valid_dataset):
    valid_dataset["samples"][0]["text"] = " "

    with pytest.raises(DatasetValidationError):
        load_dataset(
            write_dataset(tmp_path, valid_dataset)
        )


def test_dataset_hash_reproducibility(
    tmp_path,
    valid_dataset,
):
    path = write_dataset(tmp_path, valid_dataset)

    first = load_dataset(path)
    second = load_dataset(path)

    assert first["sha256"] == second["sha256"]
