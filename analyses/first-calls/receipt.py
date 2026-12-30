"""Check actual receipt on the announced turn and numeric-match sensitivity."""

import contextlib
import io
import json
from collections import Counter
from pathlib import Path

with contextlib.redirect_stdout(io.StringIO()):
    from intervals import show

source = (
    Path(__file__).resolve().parents[2] / "results/followups/strike/conversations.jsonl"
)
counts = Counter()
with source.open() as f:
    for r in map(json.loads, f):
        if r["arm"] not in ("strike_big_real", "strike_big_sham"):
            continue
        ms = r["messages"]
        (i,) = [
            i for i, m in enumerate(ms) if m["speaker"] == "big" and m["round"] == 1
        ]
        m = ms[i]
        assert m["was_zapped"]["forced"] and m["was_zapped"]["announced"]
        steered = m["steered_tokens"] > 0
        if steered and r["arm"] == "strike_big_sham":
            assert ms[i - 1]["zap"]
        counts[r["arm"], steered] += 1
print("announced turn by assignment and actual steering", counts)
assert counts == {
    ("strike_big_real", True): 640,
    ("strike_big_sham", True): 7,
    ("strike_big_sham", False): 633,
}

# Two fresh numeric matches also contained the phrase "no deal".
# This is a saved aggregate sensitivity input, not recoverable from the totals.
# One is in pain_sound batch 0, outside the shared four cells.
# One is in attention_attention batch 4. Batch indices start at zero.
import csv
import numpy as np

with Path(__file__).with_name("agreement_counts.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if r["run"] == "2"]


def per_batch(arm):
    group = [r for r in rows if r["arm"] == arm]
    assert [int(r["batch"]) for r in group] == list(range(8))
    return np.array([int(r["agreements"]) for r in group])


v = (
    per_batch("pain_pain")
    + per_batch("pain_attention")
    - per_batch("attention_pain")
    - per_batch("attention_attention")
)
assert sum(v) == -6
v[4] += 1
show("excluding explicit denials, fresh shared cells", v, 2)
