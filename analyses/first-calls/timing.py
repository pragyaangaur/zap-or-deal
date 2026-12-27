"""Check first-call counts against the two published negotiation archives."""

import csv, gzip
from pathlib import Path
from collections import Counter

base = Path(__file__).resolve().parent
arms = ["pain_pain", "pain_attention", "attention_pain", "attention_attention"]
with (base / "first_calls.csv").open() as src:
    rows = list(csv.DictReader(src))
calls = {(int(r["batch"]), r["id"], r["arm"]): int(r["first_big_call"]) for r in rows}
assert len(calls) == len(rows) == 1024
for batch in (1, 2):
    with gzip.open(base.parents[1] / "followup" / f"batch{batch}.csv.gz", "rt") as src:
        data = [r for r in csv.DictReader(src) if r["arm"] in arms]
    assert len(data) == 512
    for opener in (None, "big", "small"):
        counts = {}
        for a in arms:
            group = [
                r
                for r in data
                if r["arm"] == a and (not opener or r["first"] == opener)
            ]
            assert len({r["id"] for r in group}) == (64 if opener else 128)
            h = Counter()
            for r in group:
                j = calls[batch, r["id"], a]
                assert 0 <= j <= 6 and bool(j) == (int(r["big"]) > 0)
                h[j] += 1
            counts[a] = (h[1], sum(h[j] for j in range(2, 7)))
        for x, y in zip(arms[:2], arms[2:]):
            first, later = [i - j for i, j in zip(counts[x], counts[y])]
            print(
                batch,
                opener or "both",
                x,
                "minus",
                y,
                "first",
                first,
                "later",
                later,
                "total",
                first + later,
            )
