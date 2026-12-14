"""Recompute the public results using only the Python standard library."""

import json
import math
import random
from pathlib import Path
from statistics import fmean, median

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def rows(name):
    with (RESULTS / (name + ".jsonl")).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def paired_ci(differences):
    rng = random.Random(3523)
    n = len(differences)
    estimates = sorted(fmean(rng.choices(differences, k=n)) for _ in range(3500))
    return [estimates[int((len(estimates) - 1) * q)] for q in (0.025, 0.975)]


def evaluate(name, expected):
    panel = rows(name)
    require([r["id"] for r in panel] == list(range(1319)), f"Invalid {name} coverage")
    for arm, (correct, mean) in expected.items():
        data = [r[arm] for r in panel]
        require(all(y[0] in (0, 1) and type(y[1]) is int and y[1] >= 0 for y in data), arm)
        hits = sum(r[0] for r in data)
        tokens = fmean(r[1] for r in data)
        require(hits == correct and math.isclose(tokens, mean, abs_tol=0.005), arm)
        print(
            f"{name:10} {arm:14} {hits:4}/{len(panel)}   {100 * hits / len(panel):.2f}%   {tokens:.2f} tokens"
        )
    return panel


def compare(rows, base, candidate):
    pairs = [(r[base], r[candidate]) for r in rows]
    delta = [100 * (y[0] - x[0]) for x, y in pairs]
    lo, hi = paired_ci(delta)
    savings = 100 * (1 - sum(y[1] for x, y in pairs) / sum(x[1] for x, y in pairs))
    joint = [(x[1], y[1]) for x, y in pairs if x[0] and y[0]]
    joint_savings = 100 * (1 - sum(y for x, y in joint) / sum(x for x, y in joint))
    print(
        f"{base} -> {candidate}: recovered {delta.count(100)}, lost {delta.count(-100)}, "
        f"delta {fmean(delta):+.2f} pp (95% CI {lo:+.2f}, {hi:+.2f}), "
        f"tokens saved {savings:+.2f}% (both correct {joint_savings:+.2f}%, n={len(joint)})"
    )


def select(candidates):
    require(
        len({r["step"] for r in candidates}) == len(candidates)
        and len({r["n"] for r in candidates}) == 1,
        "Invalid checkpoint panel",
    )
    best = max(r["correct"] for r in candidates)
    eligible = [r for r in candidates if 100 * (best - r["correct"]) <= r["n"]]
    return min(eligible, key=lambda r: (r["emitted_tokens_sum"], -r["correct"], r["step"]))


def verify_updates():
    logs = rows("updates")
    for arm in ("compact_sft", "compact_sft_opd"):
        steps = [r for r in logs if r["arm"] == arm]
        require([r["step"] for r in steps] == list(range(1, 17)), arm)
        require(sum(r["ce_tokens"] for r in steps) == 8319, arm)
        totals = tuple(
            sum(r[k] for r in steps)
            for k in ("rollout_count", "opd_datums", "opd_reasoning_tokens")
        )
        require(totals == ((0, 0, 0) if arm == "compact_sft" else (48, 33, 7507)), arm)
        print(
            f"{arm}: {sum(r['seconds'] for r in steps):.1f}s over updates, rollout/accepted/tokens {totals}"
        )


def verify_serving():
    requests = rows("serving")
    require(len(requests) == 80, "Missing serving pairs")
    seconds = read("fixed_seconds.json")
    for c in (1, 8):
        subset = [r for r in requests if r["concurrency"] == c]
        fixed = [r for r in subset if r["round"] == 0]
        natural = [r for r in subset if r["round"] in (1, 2)]
        require(
            len(fixed) == 8
            and len(natural) == 32
            and len({(r["item"], r["round"]) for r in subset}) == 40,
            "Invalid request inventory",
        )
        require(
            {r["item"] for r in natural if r["round"] == 1}
            == {r["item"] for r in natural if r["round"] == 2},
            "Different repeated questions",
        )
        require(
            all(r["same_answer"] and all(r["correct"]) for r in natural), "Serving answer mismatch"
        )
        require(
            all(r["graph"][1] == r["eager"][1] == 128 for r in fixed), "Fixed-length budget changed"
        )
        eager, graph = (median(r[k][0] for r in natural) for k in ("eager", "graph"))
        elapsed = seconds[f"c{c}"]
        print(
            f"c={c}: p50 {eager:.3f}s -> {graph:.3f}s, reduction {100 * (1 - graph / eager):.2f}%, "
            f"fixed throughput {elapsed['eager'] / elapsed['graph']:.3f}x"
        )


def main():
    selected = select(read("checkpoints.json"))
    require(selected["step"] == 600, "Checkpoint choice changed")
    print("Selected step", selected["step"])
    ts = evaluate(
        "tokenskip", {"base": (1104, 317.03), "author": (1099, 262.91), "step600": (1105, 261.00)}
    )
    compare(ts, "base", "step600")
    evaluate(
        "tuft",
        {
            "base": (1017, 242.84),
            "teacher": (954, 99.01),
            "seed0_step4": (978, 142.54),
            "seed1_step4": (982, 124.48),
        },
    )
    fusion = evaluate(
        "fusion", {"step600": (1082, 271.83), "sft": (978, 137.21), "sft_opd": (985, 139.49)}
    )
    compare(fusion, "sft", "sft_opd")
    compare(fusion, "step600", "sft_opd")
    verify_updates()
    verify_serving()


if __name__ == "__main__":
    main()
