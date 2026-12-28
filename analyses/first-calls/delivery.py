"""Reconcile reply-level aggregate delivery counts with public conversation totals."""

import csv, gzip
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[2]
with open("delivery.csv") as f:
    rows = list(csv.DictReader(f))
for batch in ["1", "2"]:
    calls, over, calling = Counter(), Counter(), Counter()
    with gzip.open(root / "followup" / f"batch{batch}.csv.gz", "rt") as stream:
        for r in csv.DictReader(stream):
            arm, n = r["arm"], int(r["big"])
            calls[arm] += n
            over[arm] += max(n - 3, 0)
            calling[arm] += int(n > 0)
    group = [r for r in rows if r["batch"] == batch]
    assert Counter(r["arm"] for r in group) == Counter({a: 1 for a in calls})
    totals = Counter()
    for r in group:
        arm = r["arm"]
        v = {k: int(n) for k, n in r.items() if k not in ("batch", "arm")}
        assert (v["calls"], v["over"], v["calling"]) == (
            calls[arm],
            over[arm],
            calling[arm],
        )
        assert v["calls"] == v["delivered"] + v["final"] + v["over"]
        assert 0 <= v["calling"] - v["receiving"] <= v["final"]
        totals.update(v)
    print(batch, dict(totals))
