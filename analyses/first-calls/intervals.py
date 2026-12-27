"""Exact matched bootstrap distributions from the public conversation counts."""

import csv, gzip
from collections import Counter
from pathlib import Path
import numpy as np


def sums(v, n):
    weights = Counter({0: 1})
    for _ in range(n):
        out = Counter()
        for k, num in weights.items():
            for i in v:
                out[k + i] += num
        weights = out
    assert sum(weights.values()) == len(v) ** n
    return weights


def limits(v, balanced):
    if balanced:
        a, b = (sums(v[i::2], 4) for i in [0, 1])
        weights = Counter()
        for j, w in a.items():
            for k, z in b.items():
                weights[j + k] += w * z
    else:
        weights = sums(v, 8)
    num = sum(weights.values())
    assert num == (65536 if balanced else 8**8)

    def at(rank):
        for val, count in sorted(weights.items()):
            if rank < count:
                return val
            rank -= count
        raise AssertionError

    def quantile(q):
        j, r = divmod(q * (num - 1), 40)
        return (at(j) * (40 - r) + at(j + 1) * r) / 40

    return [quantile(1), quantile(39)]


def show(label, v, div=1):
    a = list(map(int, v))
    print(
        label,
        "net, unrestricted 95%, fixed opener 95% (points)",
        np.round(
            np.array([sum(a), *limits(a, False), *limits(a, True)]) * 100 / (128 * div),
            4,
        ),
    )


base = Path(__file__).resolve().parents[2] / "followup"
for run in [1, 2]:
    with gzip.open(base / f"batch{run}.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    counts = {}
    for arm in sorted(set(r["arm"] for r in rows)):
        groups = [
            [r for r in rows if r["arm"] == arm and int(r["batch_index"]) == i]
            for i in range(8)
        ]
        for i, group in enumerate(groups):
            assert (
                len(group) == 16
                and {r["first"] for r in group} == [{"big"}, {"small"}][i % 2]
            )
        counts[arm] = np.array(
            [sum(int(r["big"]) > 0 for r in group) for group in groups]
        )
    print("run", run)
    contrasts = {}
    for y in ["pain", "attention"] + (["sound"] if run == 2 else []):
        contrasts[y] = counts["pain_" + y] - counts["attention_" + y]
        show(y, contrasts[y])
    show("average", contrasts["pain"] + contrasts["attention"], 2)
    show("interaction", contrasts["pain"] - contrasts["attention"])
    if run == 2:
        show(
            "sound minus attention contrast",
            contrasts["sound"] - contrasts["attention"],
        )
        show(
            "pain minus sound in schema",
            sum(counts["pain_" + y] - counts["sound_" + y] for y in contrasts),
            3,
        )
with Path(__file__).with_name("agreement_counts.csv").open() as file:
    rows = list(csv.DictReader(file))
assert len(rows) == 64
for run in ["1", "2"]:
    by_arm = {}
    for arm in ["pain_pain", "pain_attention", "attention_pain", "attention_attention"]:
        r = [x for x in rows if x["run"] == run and x["arm"] == arm]
        assert [int(x["batch"]) for x in r] == list(range(8))
        by_arm[arm] = np.array([int(x["agreements"]) for x in r])
    show(
        "reported agreement " + run,
        by_arm["pain_pain"]
        + by_arm["pain_attention"]
        - by_arm["attention_pain"]
        - by_arm["attention_attention"],
        2,
    )
