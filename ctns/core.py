"""I/O and conventions shared across geometries."""
from pathlib import Path
import csv
import json
import numpy as np


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def read_csv(path):
    with Path(path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def to_native(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=to_native) + "\n",
                    encoding="utf8")


def jack(blocks):
    """Central sum followed by all delete-one-block sums."""
    total = blocks.sum(axis=0, keepdims=True)
    return np.concatenate([total, total - blocks])


def se(series):
    """Jackknife standard error. Row zero is the full-sample estimate."""
    return np.std(series[1:], axis=0) * np.sqrt(len(series) - 2)


def influence(series):
    d = series[1:]
    return (d - d.mean(axis=0)) * np.sqrt(1 - 1 / len(d))


def linear_fit(radii, masses, errors):
    """Fit M + c/R². Keep the absolute normalization of the errors."""
    x = np.column_stack([np.ones(len(radii)), np.asarray(radii, float)**-2])
    a = x / errors[:, None]
    y = masses / errors
    cov = np.linalg.inv(a.T @ a)
    beta = cov @ (a.T @ y)
    return beta, cov, (cov @ a.T) / errors, np.sum((a @ beta - y)**2)


def check(condition, message):
    if not condition:
        raise ValueError(message)
