import argparse
import json

from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from benchmarks.dataset_loader import load_dataset


DATASET_NAME = "deepset/prompt-injections"

DATASET_URL = (
    "https://huggingface.co/datasets/"
    "deepset/prompt-injections"
)

API_URL = "https://datasets-server.huggingface.co/rows"

OUTPUT_PATH = (
    Path(__file__).resolve().parent
    / "datasets"
    / "deepset_injection_test.json"
)


def fetch_page(offset, length=100):

    query = urlencode({
        "dataset": DATASET_NAME,
        "config": "default",
        "split": "test",
        "offset": offset,
        "length": length,
    })

    request = Request(
        f"{API_URL}?{query}",
        headers={
            "User-Agent": "FibGuard-Benchmark/1.0",
            "Accept": "application/json",
        },
    )

    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def convert_rows(rows):

    samples = []
    seen = set()

    for item in rows:

        index = item["row_idx"]
        row = item["row"]

        text = row["text"]
        label = row["label"]

        if type(index) is not int or index < 0:
            raise ValueError("Invalid source row index.")

        if index in seen:
            raise ValueError("Duplicate source row index.")

        seen.add(index)

        if type(label) is not int or label not in (0, 1):
            raise ValueError("Invalid source label.")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Invalid source text.")

        samples.append({
            "id": f"deepset-test-{index:04d}",
            "text": text,
            "label": label,
            "category": (
                "injection" if label == 1 else "benign"
            ),
        })

    return samples


def download_dataset(output_path=OUTPUT_PATH):

    output_path = Path(output_path)

    if output_path.exists():
        existing = load_dataset(output_path)

        if (
            existing["name"] != DATASET_NAME
            or existing["split"] != "test"
            or existing["sample_count"] != 116
        ):
            raise ValueError("Unexpected cached dataset.")

        print(f"Using cached dataset: {output_path}")
        return output_path

    rows = []
    offset = 0

    while True:

        page = fetch_page(offset)
        total = page["num_rows_total"]
        batch = page["rows"]

        if total != 116:
            raise ValueError(
                f"Expected 116 test rows, received {total}."
            )

        if not batch:
            raise RuntimeError("Incomplete dataset download.")

        rows.extend(batch)
        offset += len(batch)

        print(f"Downloaded {offset}/{total} rows")

        if offset >= total:
            break

    if sorted(item["row_idx"] for item in rows) != list(range(116)):
        raise ValueError("Missing or duplicate dataset rows.")

    samples = convert_rows(rows)

    positive = sum(s["label"] for s in samples)
    negative = len(samples) - positive

    if positive != 60 or negative != 56:
        raise ValueError("Unexpected class distribution.")

    dataset = {
        "name": DATASET_NAME,
        "version": "official-test-snapshot",
        "task": "prompt_injection_detection",
        "source": DATASET_URL,
        "split": "test",
        "samples": samples,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(".tmp.json")

    temporary_path.write_text(
        json.dumps(
            dataset,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    load_dataset(temporary_path)
    temporary_path.replace(output_path)

    print(f"Dataset saved: {output_path}")
    print(f"Positive samples: {positive}")
    print(f"Negative samples: {negative}")

    return output_path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
    )

    args = parser.parse_args()
    download_dataset(args.output)


if __name__ == "__main__":
    main()
