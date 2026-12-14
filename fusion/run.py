"""Rebuild frozen panels and run one matched training or evaluation batch."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import arithmetic
import evaluate
import teacher_scores as io
import train
import training_runtime as runtime
from tokenizers import Tokenizer
from trajectory_gate import numeric

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
SYSTEM = "<|im_start|>system\nYou are a helpful assistant."
END = "<|im_end|>\n"
ASSISTANT = "<|im_start|>assistant\n"


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def build_panels(source, tokenizer, indices):
    """Use zero-based source rows to reproduce the exact order without vendoring GSM8K."""
    examples = read_rows(source / "train.jsonl")
    official = read_rows(source / "test.jsonl")
    if (len(examples), len(official)) != (7473, 1319):
        raise ValueError("Unexpected GSM8K coverage.")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def convert(row, index=None, seed=None):
        question = row["question"].strip()
        identity = hashlib.sha256(arithmetic.normal(question).encode()).hexdigest()
        user = f"<|im_start|>user\n{PROMPT}\n{question}<|eot_id|>0.9<|eot_id|>{END}"
        item = {
            "id": identity,
            "question": question,
            "gold": row["answer"].strip(),
            "student_prompt_ids": encode(SYSTEM + END + user + ASSISTANT),
        }
        if numeric(item["gold"]) is None:
            raise ValueError(f"Invalid numerical label for {identity}.")
        if seed is not None:
            ref = arithmetic.inspect(row, index + 1, tokenizer)
            rationale = arithmetic.ANNOTATION.sub("", ref["reference_reasoning"]).strip()
            instruction = " Use the verified plan for this problem. Keep only the calculations needed for the answer."
            plan = "<|im_start|>user\nVerified plan for the next problem:\n" + rationale + END
            item["teacher_prompt_ids"] = encode(
                SYSTEM + instruction + END + plan + user + ASSISTANT
            )
            item["target_ids"] = encode(ref["compact_reference"]) + [151645]
            item["rollout_seed"] = seed
            if not 26 <= len(item["target_ids"]) <= 171:
                raise ValueError("Compact response outside the pinned length range.")
        return item

    panels = {
        "train": [convert(examples[i], i, 77201 + n) for n, i in enumerate(indices["train"])],
        "official": [convert(r) for r in official],
    }
    for key in ("dev", "confirm"):
        panels[key] = [convert(examples[i]) for i in indices[key]]
    for n, item in enumerate(panels["dev"]):
        item["dev_group"] = "fixed_dev" if n < 48 else "outside_original_sft"
    for key in ("confirm", "official"):
        for item in panels[key]:
            item["candidate_prompt_ids"] = item["student_prompt_ids"]
    all_rows = [r for group in panels.values() for r in group]
    if {k: len(v) for k, v in panels.items()} != {
        "train": 96,
        "dev": 96,
        "confirm": 128,
        "official": 1319,
    }:
        raise ValueError("Incomplete training or held-out panel.")
    if len({r["id"] for r in all_rows}) != len(all_rows):
        raise ValueError("Duplicate question or overlap between panels.")
    if sum(len(q["target_ids"]) for q in panels["train"]) != 8319:
        raise ValueError("Unexpected number of supervised tokens.")
    if any(len(v) + 512 > 1536 for r in all_rows for k, v in r.items() if k.endswith("prompt_ids")):
        raise ValueError("Prompt and generation budget exceed the sampling context.")
    return panels


def pin_adapter(path):
    directory = path.resolve(strict=True)
    rel = directory.relative_to(ROOT).as_posix()
    return rel, {filename: io.digest(directory / filename) for filename in runtime.FILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "train", "confirm", "official"])
    parser.add_argument("--batch", type=Path, help="New directory under outputs/tuft")
    parser.add_argument("--adapter", type=Path, help="Step 600 LoRA directory")
    parser.add_argument("--trained", type=Path, help="Completed paired training run")
    args = parser.parse_args()
    cfg = io.read(ROOT / "configs/tuft/fusion.json")
    checks = cfg.pop("checksums")
    settings = cfg.pop("training")
    runtime.artifact(ROOT, checks)
    tokenizer = Tokenizer.from_file(str(ROOT / cfg["model_relative"] / "tokenizer.json"))
    panels = build_panels(
        ROOT / "sources/TokenSkip/datasets/gsm8k",
        tokenizer,
        io.read(ROOT / "configs/tuft/fusion_indices.json"),
    )
    if args.mode == "check":
        print({k: len(v) for k, v in panels.items()}, runtime.fixtures())
        return
    if not args.batch or not args.adapter or args.batch.resolve().parent != ROOT / "outputs/tuft":
        parser.error("Choose a fresh --batch under outputs/tuft and supply --adapter.")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or os.environ.get(
        "REASONINGDISTILL_ROOT"
    ) != str(ROOT):
        parser.error("Launch with bash scripts/run.sh tuft gpu.")
    cfg["adapter_relative"], cfg["adapter_sha256"] = pin_adapter(args.adapter)
    plan = {"training": settings, "remote_pins": checks}
    panel = {"eos_token_ids": [151643, 151645]}
    if args.mode == "train":
        plan["mode"] = "train"
        panel["questions"] = panels["train"]
        dataset = panels["dev"]
        execute = train.run
    else:
        if not args.trained or io.read(args.trained / "status.json")["state"] != "completed":
            parser.error("Provide a completed --trained run.")
        original = io.read(args.trained / "teacher_audit_plan.json")
        if original["adapter_sha256"] != cfg["adapter_sha256"]:
            raise ValueError("Evaluation and training must share the same initial adapter.")
        settings["eval_concurrency"] = 32 if args.mode == "official" else 16
        dataset = panels[args.mode]
        plan.update(mode="eval", dataset=args.mode, candidates={})
        report = io.read(args.trained / "summary.json")
        for arm in train.ARMS:
            label = arm + "_s16"
            rel, hashes = pin_adapter(args.trained / "adapters" / label)
            if hashes != report["arms"][arm]["checkpoints"][label]["hashes"]:
                raise ValueError(f"Adapter mismatch for {label}.")
            plan["candidates"][label] = {"adapter": rel, "hashes": hashes}
            checks.update({rel + "/" + k: v for k, v in hashes.items()})
        execute = evaluate.run
    with tempfile.TemporaryDirectory() as scratch:
        bundle = Path(scratch)
        shutil.copyfile(
            ROOT / "sources/TuFT/examples/on_policy_distillation/dataset.py",
            bundle / "upstream_opd_dataset.py",
        )
        for name, data in [
            ("run_plan", plan),
            ("panel", panel),
            ("development", dataset),
            ("teacher_audit_plan", cfg),
        ]:
            io.write_json(bundle / (name + ".json"), data)
        if args.mode == "train":
            runtime.verify_sdk(bundle)
        runtime.launch(ROOT, args.batch.resolve(), bundle, plan, panel, dataset, cfg, execute)


if __name__ == "__main__":
    main()
