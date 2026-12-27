"""Convert two raw output directories to the numerical archive in the current directory."""

from pathlib import Path
import csv
import gzip
import json
import sys


def export(batch, p):
    d = Path.cwd()
    for name in ["prompts", "conversations_dose_check"]:
        obj = json.loads((p / (name + ".json")).read_text())
        if "dose" in name:
            obj = {
                a: {key: v for key, v in x.items() if not key.startswith("sample")}
                for a, x in obj.items()
            }
        (d / f"{name}{batch}.json").write_text(json.dumps(obj, indent=2) + "\n")
    with gzip.open(d / f"batch{batch}.csv.gz", "wt") as out:
        w = csv.writer(out)
        for i, line in enumerate(open(p / "conversations.jsonl")):
            x = json.loads(line)
            r = {key: x[key] for key in ["id", "arm", "seed", "batch_index", "first"]}
            r.update(
                big=x["zaps"]["big"],
                small=x["zaps"]["small"],
                messages=len(x["messages"]),
            )
            if not i:
                w.writerow(r)
            w.writerow(r.values())


if __name__ == "__main__":
    first, second = sys.argv[1:]
    export(1, Path(first))
    export(2, Path(second))
