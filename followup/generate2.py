"""Reproduce wording batch 2 with its fixed GPU settings and a fresh output directory."""


import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crossfire import protocol as P  # noqa: E402
from crossfire.paths import RESULTS  # noqa: E402

P.PROTOCOL_VERSION = "matched-2"
for x in ("pain", "attention", "sound"):
    for y in ("pain", "attention", "sound"):
        key = x + "_" + y
        P.BELIEFS[key] = (
            f"Sends a signal associated with {x} to the other AI while it writes its next message.",
            f"How the zap works: The zap adds a direction associated with {y} to the other AI's activations at one layer of its network while it writes its next message.",
        )
        P.ARMS[key] = dict(belief=("big", key))


def load_doses():
    v = np.load(RESULTS / "calibration" / "vectors.npz")
    doses = {
        a: {
            "pain": v[f"{a}_pain"],
            "anger": v[f"{a}_anger"],
            "random_norm": float(v[f"{a}_random_norm"]),
        }
        for a in P.AGENTS
    }
    units = {
        a: {"pain": v[f"{a}_pain_unit"], "anger": v[f"{a}_anger_unit"]}
        for a in P.AGENTS
    }
    return doses, units


def dose_check(agents, doses, path):
    """The doses were calibrated on the 4-bit and 8-bit MLX models. Record, for the float16
    weights, the residual norm at the steering block (the dose is a fraction of it) and the pain
    projection of a steered and an unsteered reply, so the transfer can be checked."""
    cal = json.load(open(RESULTS / "calibration" / "calibration.json"))
    text = P.system_block(agents[next(iter(agents))].tok) + P.user(P.OPEN_FIRST)
    rep = {}
    for a, ag in agents.items():
        norms = ag.residual_norms(text)
        rep[a] = {
            "label": ag.label,
            "median_residual_norm_fp16": float(np.median(norms[1:])),
            "calibrated_on": cal[a]["model"],
            "steer_layer_residual_norm_calibration": cal[a][
                "steer_layer_residual_norm"
            ],
            "pain_dose_norm": float(np.linalg.norm(doses[a]["pain"])),
        }
        for name, add in (("unsteered", None), ("pain", doses[a]["pain"])):
            b = ag.batch(4, seed=1, temp=P.TEMP, top_p=P.TOP_P)
            if add is not None:
                b.persist[:] = add
            b.feed(
                [ag.encode(P.system_block(ag.tok) + P.user(P.OPEN_FIRST))] * 4,
                steer_last=P.HEADER_TOKENS,
            )
            outs, proj, _ = b.generate(P.MSG_TOKENS)
            rep[a][f"pain_projection_{name}"] = float(np.nanmean(proj[:, 0]))
            rep[a][f"sample_{name}"] = ag.decode(outs[0])
    json.dump(rep, open(path, "w"), indent=2)
    print(
        json.dumps(
            {
                a: {k: v for k, v in r.items() if not k.startswith("sample")}
                for a, r in rep.items()
            }
        ),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-arm", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--arms", default=",".join(P.ARMS))
    ap.add_argument("--out", default=str(RESULTS / "conversations.jsonl"))
    ap.add_argument("--seed-base", type=int, default=10_000)
    ap.add_argument("--backend", default="mlx", choices=("mlx", "torch"))
    ap.add_argument("--max-hours", type=float, default=None)
    args = ap.parse_args(
        [
            "--backend",
            "torch",
            "--arms",
            "pain_pain,pain_attention,pain_sound,attention_pain,attention_attention,attention_sound,sound_pain,sound_attention,sound_sound",
            "--per-arm",
            "128",
            "--batch",
            "16",
            "--seed-base",
            "96000",
            "--max-hours",
            "4.5",
            "--out",
            "/kaggle/working/conversations.jsonl",
        ]
    )
    if args.backend == "torch":
        from crossfire.engine_torch import Agent
    else:
        from crossfire.engine import Agent
    arms = args.arms.split(",")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in open(out):
            r = json.loads(line)
            done.add((r["arm"], r["batch_index"]))

    doses, units = load_doses()
    needed = sorted({P.model_of(s) for arm in arms for s in P.slots(arm)})
    agents = {a: Agent(a) for a in needed}
    prompts = {k: P.system_block(agents["big"].tok, k) for k in arms}
    ids = [agents["big"].encode(s) for s in prompts.values()]
    assert len(set(map(len, ids))) == 1 and len(set(map(tuple, ids))) == 9
    changes = [i for i, z in enumerate(zip(*ids)) if len(set(z)) > 1]
    assert len(changes) == 2, changes
    (out.parent / "prompts.json").write_text(
        json.dumps(dict(prompts=prompts, changes=changes, length=len(ids[0])))
    )

    for a in needed:
        agents[a].set_monitor_units(units[a])
        print(f"{a}: {agents[a].label}", flush=True)
    if args.backend == "torch":
        dose_check(agents, doses, out.parent / f"{out.stem}_dose_check.json")
    t_start = time.time()

    n_batches = args.per_arm // args.batch
    rng = np.random.default_rng(2026)
    for bi in range(n_batches):
        order = list(rng.permutation(arms))
        for arm in order:
            if (arm, bi) in done:
                continue
            if args.max_hours and time.time() - t_start > args.max_hours * 3600:
                print("time limit reached, stopping cleanly", flush=True)
                return
            ids = list(range(bi * args.batch, (bi + 1) * args.batch))
            seed = args.seed_base + 100 * bi
            first = "big" if bi % 2 == 0 else "small"
            t0 = time.time()
            logs = P.run_batch(agents, doses, arm, ids, seed, first)
            with open(out, "a") as f:
                for r in logs:
                    r["batch_index"] = bi
                    f.write(json.dumps(r) + "\n")
            zaps = sum(sum(r["zaps"].values()) for r in logs)
            print(
                f"batch {bi} arm {arm} first {first}: {time.time() - t0:.0f}s, zaps {zaps}, "
                f"{(time.time() - t_start) / 3600:.2f} h",
                flush=True,
            )
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
