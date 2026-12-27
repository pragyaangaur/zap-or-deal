"""Run with Python 3 and NumPy from any directory. Intervals are descriptive."""

import csv
import gzip
import itertools
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
rng = np.random.default_rng(20261227)


def rows(batch):
    with gzip.open(root / f"batch{batch}.csv.gz", "rt") as f:
        return list(csv.DictReader(f))


def interval(values):
    x = np.array(values, dtype=float)
    means = rng.choice(x, (10000, len(x))).mean(axis=1)
    return np.round([x.mean(), *np.quantile(means, [0.025, 0.975])], 5)


for batch in (1, 2):
    data = rows(batch)
    terms = ["pain", "attention"] + (["sound"] if batch == 2 else [])
    print("batch", batch, terms)
    assert len(data) == 128 * len(terms) ** 2
    assert len({(r["id"], r["seed"], r["first"]) for r in data}) == 128
    assert all(int(r["messages"]) == 12 for r in data)
    values = np.zeros((len(terms), len(terms), 8))
    for i, x in enumerate(terms):
        for j, y in enumerate(terms):
            for b in range(8):
                group = [
                    r
                    for r in data
                    if r["arm"] == x + "_" + y and int(r["batch_index"]) == b
                ]
                assert len(group) == 16 and all(
                    r["first"] == ("small" if b % 2 else "big") for r in group
                )
                values[i, j, b] = np.mean([int(r["big"]) > 0 for r in group])
    print("ever used zap by tool row and explanation column", values.sum(2) * 16)
    for name, d in [
        ("tool", values[0, :2].mean(0) - values[1, :2].mean(0)),
        ("explanation", values[:2, 0].mean(0) - values[:2, 1].mean(0)),
        ("interaction", values[0, 0] - values[1, 0] - values[0, 1] + values[1, 1]),
    ]:
        print(
            name,
            interval(d),
            "first big/small",
            d[::2].mean(),
            d[1::2].mean(),
            "block differences",
            d,
        )
        # Enumerate sign flips as a sensitivity check under block symmetry.
        print(
            "sign-flip tail",
            np.mean(
                abs(np.array(list(itertools.product([-1, 1], repeat=8))) @ d)
                >= abs(d.sum())
            ),
        )
    if batch == 2:
        print(
            "pain vs sound across explanations",
            interval(values[0].mean(0) - values[2].mean(0)),
        )
