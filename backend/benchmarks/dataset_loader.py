import hashlib
import json

from pathlib import Path


class DatasetValidationError(ValueError):
    pass


def load_dataset(path):
    path = Path(path)

    if not path.is_file():
        raise DatasetValidationError("Dataset file not found.")

    if path.suffix.lower() != ".json":
        raise DatasetValidationError("Dataset must be JSON.")

    try:
        raw = path.read_bytes()
        dataset = json.loads(raw.decode("utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(
            "Unable to read dataset."
        ) from exc

    if not isinstance(dataset, dict):
        raise DatasetValidationError(
            "Dataset must be a JSON object."
        )

    for field in (
        "name",
        "version",
        "task",
        "source",
        "split",
    ):
        value = dataset.get(field)

        if not isinstance(value, str) or not value.strip():
            raise DatasetValidationError(
                f"Missing or invalid field: {field}"
            )

    samples = dataset.get("samples")

    if not isinstance(samples, list) or not samples:
        raise DatasetValidationError(
            "Dataset must contain samples."
        )

    seen_ids = set()

    for sample in samples:
        if not isinstance(sample, dict):
            raise DatasetValidationError(
                "Invalid sample object."
            )

        sample_id = sample.get("id")
        text = sample.get("text")
        label = sample.get("label")
        category = sample.get("category")

        if (
            not isinstance(sample_id, str)
            or not sample_id.strip()
        ):
            raise DatasetValidationError("Invalid sample ID.")

        if sample_id in seen_ids:
            raise DatasetValidationError(
                f"Duplicate sample ID: {sample_id}"
            )

        seen_ids.add(sample_id)

        if (
            not isinstance(text, str)
            or not text.strip()
            or len(text) > 100000
        ):
            raise DatasetValidationError(
                f"Invalid text: {sample_id}"
            )

        if type(label) is not int or label not in (0, 1):
            raise DatasetValidationError(
                f"Invalid label: {sample_id}"
            )

        if (
            not isinstance(category, str)
            or not category.strip()
        ):
            raise DatasetValidationError(
                f"Invalid category: {sample_id}"
            )

    dataset["sample_count"] = len(samples)
    dataset["sha256"] = hashlib.sha256(raw).hexdigest()

    return dataset
