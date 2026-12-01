import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SPLIT = Path("data/split.json")
MANIFEST = Path("data/manifest.json")


def split_hash():
    return hashlib.sha256(SPLIT.read_bytes()).hexdigest()


def validate(parts, labels):
    merged = sum(parts.values(), [])
    if (set(parts) != {"train", "val", "test"}
            or len(merged) != 1797 or set(merged) != set(range(1797))
            or [len(parts[key]) for key in ("train", "val", "test")] != [1077, 360, 360]
            or any(set(labels[indices]) != set(range(10)) for indices in parts.values())):
        raise ValueError("Invalid split membership, sizes, or class coverage")


def prepare():
    _, labels = load_digits(return_X_y=True)
    indices = np.arange(len(labels))
    rest, test = train_test_split(indices, test_size=0.2, stratify=labels, random_state=0)
    train, val = train_test_split(rest, test_size=0.25, stratify=labels[rest], random_state=0)
    parts = {"train": train.tolist(), "val": val.tolist(), "test": test.tolist()}
    validate(parts, labels)
    SPLIT.write_text(json.dumps(parts, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "source": "scikit-learn datasets.load_digits", "version": sklearn.__version__,
        "records": 1797, "excluded": 0, "split_seed": 0,
        "rule": "Stratify by digit. Hold out 20% test, then 25% of remainder as val.",
        "sizes": {key: len(value) for key, value in parts.items()},
        "files": {str(SPLIT.as_posix()): {"sha256": split_hash(), "records": 1797}},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    prepare()
