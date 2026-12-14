"""Select a LoRA snapshot from a complete, paired validation panel."""

import argparse
import json
from pathlib import Path

from verify import select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    args = parser.parse_args()
    panel = json.loads(
        (args.batch / "inputs/recheck_plan/validation_panel_192.json").read_text(encoding="utf-8")
    )
    expected = [r["question_id"] for r in panel["items"]]
    if len(expected) != 192 or len(set(expected)) != 192:
        raise ValueError("Invalid validation panel")
    candidates = []
    for step in (300, 600, 900, 1200, 1500, 1800, 2100, 2241):
        path = args.batch / f"panel/step-{step:04d}/predictions.jsonl"
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if [r["id"] for r in rows] != expected:
            raise ValueError(f"Panel IDs differ at step {step}")
        candidates.append(
            {
                "step": step,
                "correct": sum(r["accuracy"] for r in rows),
                "n": len(rows),
                "emitted_tokens_sum": sum(r["generated_tokens_including_eos"] for r in rows),
            }
        )
    print(json.dumps({"selected": select(candidates), "candidates": candidates}, indent=2))


if __name__ == "__main__":
    main()
