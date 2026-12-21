"""Small, inspectable binary classifiers. Only numeric arrays cross the wire."""

import csv
import json
from pathlib import Path

import numpy as np

MAX_ROWS = 100_000
MAX_COLS = 64
WIDTH = 16
ROUNDS = 8
STEPS = 50


def demo():
    rng = np.random.default_rng(82)
    x = rng.normal(size=(4096, 4))
    y = (x[:, 0] * x[:, 1] + 0.45 * x[:, 2] - 0.2 * x[:, 3] > 0).astype(float)
    return np.column_stack((x, y))


def matrix(path, labels=True):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 32 * 1024**2:
        raise ValueError("Use a CSV of at most 32 MiB.")
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if (
                not 1 + int(labels) <= len(row) <= MAX_COLS + int(labels)
                or len(rows) >= MAX_ROWS
            ):
                raise ValueError("Use 1 to 64 features and up to 100,000 rows.")
            if rows and len(row) != len(rows[0]):
                raise ValueError("Every row must have the same number of fields.")
            try:
                rows.append([float(v) for v in row])
            except ValueError:
                raise ValueError("Use numeric CSV data without a header.") from None
    a = np.asarray(rows, dtype=np.float64)
    if not len(a) or not np.isfinite(a).all() or np.abs(a).max() > 1e12:
        raise ValueError("Check dataset size and numeric values.")
    return a


def split(a):
    y = a[:, -1]
    if not np.isin(y, [0, 1]).all() or min((y == i).sum() for i in (0, 1)) < 5:
        raise ValueError("Last column must contain binary labels, at least 5 of each.")
    rng = np.random.default_rng(37)
    hold, fit = [], []
    for cls in (0, 1):
        ix = rng.permutation(np.flatnonzero(y == cls))
        k = len(ix) // 5
        hold.extend(ix[:k])
        fit.extend(ix[k:])
    train, test = a[rng.permutation(fit)].copy(), a[hold].copy()
    center = train[:, :-1].mean(0)
    scale = train[:, :-1].std(0)
    scale[scale < 1e-9] = 1
    for block in (train, test):
        block[:, :-1] = np.clip((block[:, :-1] - center) / scale, -12, 12)
    return train.astype("<f4"), test, center.tolist(), scale.tolist()


def init(cols, seed):
    rng = np.random.default_rng(seed)
    return [
        rng.normal(0, 1 / np.sqrt(cols), (cols, WIDTH)).tolist(),
        [0.0] * WIDTH,
        rng.normal(0, 0.25, WIDTH).tolist(),
        [0.0],
    ]


def validate(weights, cols):
    shapes = [(cols, WIDTH), (WIDTH,), (WIDTH,), (1,)]
    if not isinstance(weights, list) or len(weights) != len(shapes):
        raise ValueError("Invalid model.")
    arrays = []
    for w, shape in zip(weights, shapes):
        a = np.asarray(w, dtype=np.float64)
        if a.shape != shape or not np.isfinite(a).all() or np.abs(a).max() > 5000:
            raise ValueError("Invalid model weights.")
        arrays.append(a)
    return arrays


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def predict(x, weights):
    w, b, v, c = validate(weights, x.shape[1])
    return sigmoid(np.tanh(x @ w + b) @ v + c)


def score(test, weights):
    p = predict(test[:, :-1], weights)
    y = test[:, -1]
    loss = -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1)).mean()
    return {"accuracy": float(((p >= 0.5) == y).mean()), "loss": float(loss)}


def fit(task, data, device):
    cols, seed, steps = task["cols"], task["seed"], task["steps"]
    if (
        type(cols) is not int
        or not 1 <= cols <= MAX_COLS
        or type(seed) is not int
        or not 0 <= seed < 2**31
        or type(steps) is not int
        or steps not in (STEPS, STEPS * ROUNDS)
        or not 0 < len(data) <= MAX_ROWS * (cols + 1) * 4
    ):
        raise ValueError("Invalid training request.")
    a = np.frombuffer(data, dtype="<f4").reshape(-1, cols + 1).copy()
    if (
        not np.isfinite(a).all()
        or np.abs(a).max() > 12
        or not np.isin(a[:, -1], [0, 1]).all()
    ):
        raise ValueError("Invalid training data.")
    params = [t.astype("f") for t in validate(task["weights"], cols)]
    indices = np.random.default_rng(seed).integers(
        len(a), size=(steps, min(256, len(a))), dtype=np.int32
    )
    rate = 0.16
    if device == "cpu":
        w, b, v, c = params
        for ix in indices:
            x, y = a[ix, :-1], a[ix, -1]
            h = np.tanh(x @ w + b)
            d = (sigmoid(h @ v + c) - y) / len(ix)
            g = (d[:, None] * v) * (1 - h * h)
            w -= rate * (x.T @ g)
            b -= rate * g.sum(0)
            v -= rate * (h.T @ d)
            c -= rate * d.sum()
        result = [p.tolist() for p in params]
    else:
        import torch

        # Identical mini-batches and update rule on CUDA and Metal.
        with torch.no_grad():
            z = torch.as_tensor(a, device=device)
            batches = torch.as_tensor(indices, device=device, dtype=torch.long)
            w, b, v, c = [torch.as_tensor(p, device=device) for p in params]
            for ix in batches:
                x, y = z[ix, :-1], z[ix, -1]
                h = torch.tanh(x @ w + b)
                d = (torch.sigmoid(h @ v + c) - y) / len(ix)
                g = (d[:, None] * v) * (1 - h * h)
                w -= rate * (x.T @ g)
                b -= rate * g.sum(0)
                v -= rate * (h.T @ d)
                c -= rate * d.sum()
            result = [p.cpu().tolist() for p in (w, b, v, c)]
    validate(result, cols)
    return result


def average(blocks, answers):
    count = sum(map(len, blocks))
    arrays = [validate(item["weights"], blocks[0].shape[1] - 1) for item in answers]
    return [
        (sum(a * len(b) for a, b in zip(group, blocks)) / count).tolist()
        for group in zip(*arrays)
    ]


def infer(path, data):
    if Path(path).stat().st_size > 1024**2:
        raise ValueError("Oversize model.")
    model = json.loads(Path(path).read_bytes())
    x = matrix(data, labels=False)
    center, scale = (np.asarray(model[k], dtype=float) for k in ("center", "scale"))
    if (
        model.get("format") != "cc-binary-1"
        or x.shape[1:] != center.shape
        or scale.shape != center.shape
        or not np.isfinite(center).all()
        or not np.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Check model and feature count.")
    return predict(np.clip((x - center) / scale, -12, 12), model["weights"])
