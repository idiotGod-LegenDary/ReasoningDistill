"""Evaluate a frozen GSM8K panel with TokenSkip and preserve generation evidence."""

import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

SEPARATOR = "\n\nThe final answer is:"


def rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def key(question):
    return hashlib.sha256(" ".join(question.split()).encode()).hexdigest()


def validation_items(root, batch, suite):
    if suite in {"panel", "segments"}:
        manifest = read_json(batch / "inputs/recheck_plan/validation_panel_192.json")["items"]
        if suite == "segments":
            # Two from each of the 24 strata already frozen in panel order.
            manifest = [item for i, item in enumerate(manifest) if i % 8 < 2]
    else:
        manifest = read_json(batch / "inputs/split_manifest.json")["splits"]["validation"]
    gold = {
        key(row["question"]): row
        for row in rows(root / "sources/TokenSkip/datasets/gsm8k/train.jsonl")
    }
    expected_counts = {"panel": 192, "segments": 48, "validation": 664}
    if len(manifest) != expected_counts[suite] or len(
        {item["question_id"] for item in manifest}
    ) != len(manifest):
        raise RuntimeError(f"Unexpected fixed validation selection: {suite}")
    return [(item, gold[item["question_id"]]) for item in manifest]


def prepare_generation(root, batch, suite, official):
    if suite in {"test", "smoke"}:
        raw = rows(root / "sources/TokenSkip/datasets/gsm8k/test.jsonl")
        raw_indexed = [(f"gsm8k-test-test-{i}-0", item, {}) for i, item in enumerate(raw)]
        if len(raw_indexed) != 1319:
            raise RuntimeError("Official test coverage changed.")
        if suite == "smoke":
            raw_indexed = random.Random(42).sample(raw_indexed, 16)
    else:
        raw_indexed = [
            (entry["question_id"], gold, entry)
            for entry, gold in validation_items(root, batch, suite)
        ]
    result = []
    for item_id, raw, metadata in raw_indexed:
        (sample,) = list(official.process_gsm8k_test({**raw, "id": item_id}))
        sample["dataset"] = "gsm8k-test" if suite in {"test", "smoke"} else suite
        sample["reference"] = [sample["messages"][-1]["content"]]
        sample["messages"][-1]["content"] = ""
        if metadata:
            sample["validation_metadata"] = metadata
        result.append(sample)
    return result


def execution_capture(original, evidence):
    """Observe the untouched output tensor before the official decoder trims it."""

    def outer(*, model, **kwargs):
        generate = model.generate
        config_eos = model.generation_config.eos_token_id
        eos = {config_eos} if isinstance(config_eos, int) else set(config_eos or [])
        captures = []

        def monitored(*args, **generation_kwargs):
            output = generate(*args, **generation_kwargs)
            prompt_width = generation_kwargs["input_ids"].shape[1]
            sequences = output[:, prompt_width:].detach().cpu().tolist()
            max_tokens = kwargs["max_new_tokens"]
            for sequence in sequences:
                stop = next((i for i, token in enumerate(sequence) if token in eos), None)
                if stop is None:
                    count = len(sequence)
                    reason = "max_new_tokens" if count >= max_tokens else "other"
                else:
                    count = stop + 1
                    reason = "eos"
                captures.append(
                    {
                        "generated_tokens_including_eos": count,
                        "stop_reason": reason,
                        "stop_token_id": sequence[stop] if stop is not None else None,
                        "emitted_token_ids": sequence[:count],
                    }
                )
            return output

        model.generate = monitored
        try:
            generations, official_finished = original(model=model, **kwargs)
        finally:
            model.generate = generate
        if len(captures) != len(generations) or len(generations) != len(official_finished):
            raise RuntimeError("Token telemetry count differs from successful generations.")
        for record, finished in zip(captures, official_finished):
            record["official_end_marker_detected"] = bool(finished)
            evidence.append(record)
        return generations, official_finished

    return outer


def evaluate(args, root):
    model_path = root / "models/qwen2.5_3b_instruct"
    source = root / "sources/TokenSkip"
    sys.path[:0] = [str(source), str(root / "scripts")]
    import eval.utils as helpers
    import evaluation as official
    from cached_stopping import CachedKeyWordsCriteria

    helpers.KeyWordsCriteria = CachedKeyWordsCriteria
    original = official.generate_completions
    items = prepare_generation(root, args.batch, args.suite, official)
    if args.selected:
        selected = read_json(args.selected)
        by_id = {item["id"]: item for item in items}
        if (
            args.suite != "validation"
            or not 1 <= len(selected) <= 32
            or len(set(selected)) != len(selected)
        ):
            raise ValueError("The cap check takes at most 32 distinct validation IDs.")
        items = [by_id[item_id] for item_id in selected]
    official.set_random_seed(42)
    evidence = []
    official.generate_completions = execution_capture(original, evidence)
    model_args = SimpleNamespace(
        model_path=str(model_path),
        tokenizer_path=str(model_path),
        model_type="qwen",
        use_adapter=args.adapter is not None,
        adapter_path=str(args.adapter),
        use_vllm=False,
        compression_ratio=float(args.ratio),
        temperature=0.0,
        max_new_tokens=args.max_new_tokens,
        eval_batch_size=64,
    )
    try:
        predictions, elapsed = official.infer(model_args, items, "extract_last_single_answer")
    finally:
        official.generate_completions = original
    if len(predictions) != len(evidence) or len(predictions) != len(items):
        raise RuntimeError("Missing generation or token-level evidence.")
    for prediction, measurement in zip(predictions, evidence):
        prediction["accuracy"] = (
            bool(official.eval_math(prediction)) if prediction["prediction"] else False
        )
        prediction.update(
            measurement, exact_answer_separator=SEPARATOR in prediction["model_output"]
        )
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "predictions.jsonl").open("x", encoding="utf-8") as file:
        for prediction in predictions:
            file.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    metrics = {
        "n_samples": len(predictions),
        "correct": sum(row["accuracy"] for row in predictions),
        "accuracy": statistics.mean(row["accuracy"] for row in predictions),
        "avg_cot_length": statistics.mean(row["cot_length"] for row in predictions),
        "avg_generated_tokens_including_eos": statistics.mean(
            row["generated_tokens_including_eos"] for row in predictions
        ),
        "at_length_cap": sum(row["stop_reason"] == "max_new_tokens" for row in predictions),
        "exact_answer_separator": sum(row["exact_answer_separator"] for row in predictions),
        "empty_predictions": sum(not row["prediction"] for row in predictions),
        "sample_latency_with_capture": elapsed / len(predictions),
        "suite": args.suite,
        "gamma": args.ratio,
        "max_new_tokens": args.max_new_tokens,
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics), flush=True)


def encode_segment_example(tokenizer, example):
    prompt = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n"
        + example["instruction"]
        + "\n"
        + example["input"]
        + "<|im_end|>\n<|im_start|>assistant\n"
    )
    target = example["output"] + "<|im_end|>\n"
    boundary = target.index(SEPARATOR)
    tokenized = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = prompt_ids + tokenized["input_ids"]
    labels = [-100] * len(prompt_ids) + tokenized["input_ids"]
    identity = hashlib.sha256(
        json.dumps([full_ids, labels], separators=(",", ":")).encode()
    ).hexdigest()
    answer = [end > boundary for start, end in tokenized["offset_mapping"]]
    if not any(answer) or all(answer):
        raise RuntimeError("The reasoning/answer segment boundary is not usable.")
    return full_ids, tokenized["input_ids"], len(prompt_ids), answer, identity


def segments(args, root):
    import torch
    from peft import PeftModel
    from torch.nn import functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(42)
    model_path = root / "models/qwen2.5_3b_instruct"
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    heldout = read_json(root / "data/tokenskip_3b_seed42/validation.json")
    ids = read_json(args.batch / "inputs/split_manifest.json")["splits"]["validation"]
    index = {row["source_index"]: example for row, example in zip(ids, heldout)}
    expected = {
        row["source_index"]: row["encoding_sha256"]
        for row in rows(root / "data/tokenskip_3b_seed42/tokenization_manifest.jsonl")
    }
    prepared = []
    for metadata, _ in validation_items(root, args.batch, "segments"):
        row = metadata["source_index"]
        encoded = encode_segment_example(tokenizer, index[row])
        if encoded[-1] != expected[row]:
            raise RuntimeError(f"Segment diagnostic input does not match training encoding: {row}")
        prepared.append((metadata, encoded))
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    )
    model = (
        PeftModel.from_pretrained(model, args.adapter, device_map="auto").merge_and_unload().eval()
    )
    results = []
    with torch.inference_mode():
        for metadata, (ids, targets, prompt_width, answer, identity) in prepared:
            input_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
            logits = model(input_ids, use_cache=False).logits[0, prompt_width - 1 : -1].float()
            target_ids = torch.tensor(targets, dtype=torch.long, device=model.device)
            loss = F.cross_entropy(logits, target_ids, reduction="none").cpu().tolist()
            reason = [value for value, is_answer in zip(loss, answer) if not is_answer]
            final = [value for value, is_answer in zip(loss, answer) if is_answer]
            results.append(
                {
                    **metadata,
                    "encoding_sha256": identity,
                    "reason_n": len(reason),
                    "answer_n": len(final),
                    "reason_mean_nll": statistics.mean(reason),
                    "answer_mean_nll": statistics.mean(final),
                }
            )
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "segment_losses.jsonl").open("x", encoding="utf-8") as file:
        for row in results:
            file.write(json.dumps(row) + "\n")
    metrics = {
        "n_samples": len(results),
        "mean_reason_nll": statistics.mean(row["reason_mean_nll"] for row in results),
        "mean_answer_nll": statistics.mean(row["answer_mean_nll"] for row in results),
        "answer_span": "Original final-answer separator and following text, including the closing message marker.",
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--suite", choices=["panel", "validation", "test", "smoke", "segments"], required=True
    )
    parser.add_argument("--adapter", type=Path)
    parser.add_argument(
        "--ratio", choices=("1.0", "0.9", "0.8", "0.7", "0.6", "0.5"), default="0.9"
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--selected", type=Path)
    args = parser.parse_args()
    if args.adapter is None:
        args.ratio = "1.0"
    if not args.out.resolve().is_relative_to(args.batch.resolve()) or args.out.exists():
        raise ValueError("Diagnostic output must be a fresh path inside this replay batch.")
    if args.suite == "segments":
        if args.adapter is None:
            raise ValueError("The segment suite requires a checkpoint.")
        segments(args, args.root)
    else:
        evaluate(args, args.root)


if __name__ == "__main__":
    main()
