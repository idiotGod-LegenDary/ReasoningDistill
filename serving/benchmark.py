"""Compare eager and decode-only CUDA graphs on the same merged TokenSkip model."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import merged_benchmark as prior
import serving_helpers as h

ROOT = Path(__file__).resolve().parents[1]


def phase_metrics(results, repeats=(1, 2)):
    report = {}
    for concurrency in (1, 8):
        label = f"c{concurrency}"
        conditions = {}
        for mode in ("eager", "graph"):
            runs = [results[mode, repeat, concurrency] for repeat in repeats]
            data = [row for rows, _ in runs for row in rows]
            conditions[mode] = h.metrics(data, sum(seconds for _, seconds in runs))
        a, b = (conditions[k] for k in ("eager", "graph"))
        fixed = {}
        for mode in ("eager", "graph"):
            rows, sec = results[mode, 0, concurrency]
            fixed[mode] = prior.fixed_metrics(rows, sec)
        fa, fb = (fixed[k] for k in ("eager", "graph"))
        paired = []
        for repeat in repeats:
            before, after = (results[m, repeat, concurrency][0] for m in ("eager", "graph"))
            for x, y in zip(before, after, strict=True):
                if x["id"] != y["id"]:
                    raise ValueError("Natural request keys differ within a phase.")
                paired.append((x, y))
        report[label] = {
            "natural": conditions,
            "fixed": fixed,
            "steady_state_p50_latency_reduction": 1
            - b["e2e_seconds"]["p50"] / a["e2e_seconds"]["p50"],
            "steady_state_p95_latency_reduction": 1
            - b["e2e_seconds"]["p95"] / a["e2e_seconds"]["p95"],
            "requests_per_second_speedup": b["requests_per_second"] / a["requests_per_second"],
            "fixed_128_tokens_per_second_speedup": fb["output_tokens_per_second"]
            / fa["output_tokens_per_second"],
            "wrong_to_right": sum(not x["correct"] and y["correct"] for x, y in paired),
            "right_to_wrong": sum(x["correct"] and not y["correct"] for x, y in paired),
            "identical_answer": sum(x["prediction"] == y["prediction"] for x, y in paired),
            "identical_text": sum(x["text"] == y["text"] for x, y in paired),
            "pass": b["correct"] >= a["correct"]
            and b["at_cap"] <= a["at_cap"]
            and b["e2e_seconds"]["p50"] < a["e2e_seconds"]["p50"]
            and fb["output_tokens_per_second"] >= 1.1 * fa["output_tokens_per_second"],
        }
    return report


def phase(batch, work, plan):
    from tokenizers import Tokenizer

    pins = plan["pins"]
    base = ROOT / pins["base_relative"]
    adapter = ROOT / pins["adapter_relative"]
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    sys.path.insert(0, str(ROOT / "sources/TokenSkip"))
    from data_processing.answer_extraction import extract_last_single_answer
    from eval.eval_script import eval_math

    def grade(item, text):
        pred = extract_last_single_answer(item["question"], text, task="cot")
        return {
            "prediction": pred,
            "correct": bool(eval_math({"prediction": pred, "answer": str(item["gold"])}))
            if pred
            else False,
            "cot_tokens": len(tok.encode(text.split(h.MARKER, 1)[0], add_special_tokens=False).ids),
        }

    for item in work["measured"] + work["warmup"]:
        if h.encode(tok, item["question"], h.ADAPTER) != item["prompt_ids"]["dynamic_and_merged"]:
            raise ValueError("The gamma=0.9 request is not token-exact.")
    measured = work["measured"][:16]
    fixed = [
        item for key in work["fixed_length_ids"] for item in work["measured"] if item["id"] == key
    ]
    report = {}
    block_times = {}
    with tempfile.TemporaryDirectory(prefix="rd-graph-merged-", dir="/tmp") as name:
        scratch = Path(name)
        with (batch / "merge.log").open("x", encoding="utf-8") as log:
            subprocess.run(
                [
                    "bash",
                    str(ROOT / "scripts/run.sh"),
                    "tokenskip",
                    "cpu",
                    "python",
                    "-B",
                    str(ROOT / "serving/merge_step600.py"),
                    "--base",
                    str(base),
                    "--adapter",
                    str(adapter),
                    "--stage",
                    str(scratch),
                    "--keep",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=480,
            )
        shutil.copyfile(scratch / "merge_audit.json", batch / "merge_audit.json")
        export = prior.read(batch / "merge_audit.json")
        if export["changed_projections"] != 252:
            raise ValueError("BF16 merge did not change the expected projections.")
        for relative, digest in export["export_sha256"].items():
            if h.sha(scratch / "merged-step600" / relative) != digest:
                raise ValueError("The shared merged weights failed verification.")
        for block, mode, repeats in (
            ("eager_1", "eager", (1, 0)),
            ("graph_12", "graph", (1, 0, 2)),
            ("eager_2", "eager", (2,)),
        ):
            with prior.server_for(
                ROOT,
                batch,
                scratch,
                block,
                ("merged",),
                base,
                adapter,
                graph=plan["graph_compilation"] if mode == "graph" else None,
            ) as startup:
                block_times[block] = startup
                for workers, warm in ((8, work["warmup"]), (1, work["warmup"][:2])):
                    rs, _ = prior.run_phase("merged", workers, warm, False, grade)
                    h.rows(batch / f"warm_{block}_c{workers}.jsonl", rs)
                for rep in repeats:
                    for workers in (8, 1) if rep == 2 else (1, 8):
                        items = (
                            fixed
                            if rep == 0
                            else measured
                            if rep == 1
                            else list(reversed(measured))
                        )
                        rs, elapsed = prior.run_phase("merged", workers, items, rep == 0, grade)
                        report[mode, rep, workers] = rs, elapsed
                        h.rows(batch / f"{mode}_r{rep}_c{workers}.jsonl", rs)
                        print(mode, rep, workers, len(rs), round(elapsed, 2), flush=True)
    log = (batch / "graph_12_server.log").read_text(encoding="utf-8", errors="replace")
    capture = [
        line.strip()
        for line in log.splitlines()
        if "captur" in line.casefold()
        and ("graph" in line.casefold() or "cudagraph" in line.casefold())
    ]
    if not capture:
        raise RuntimeError("The serving log did not confirm CUDA graph capture.")
    return {
        "mode": "serving",
        "optimizer_updates": 0,
        "steady_state": phase_metrics(report),
        "startup_seconds": block_times,
        "capture_log_evidence": capture[-12:],
        "natural_requests": sum(len(rows) for (_, r, _), (rows, _) in report.items() if r),
        "fixed_requests": sum(len(rows) for (_, r, _), (rows, _) in report.items() if not r),
    }


def workload(source, plan):
    with source.open(encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(ROOT / plan["pins"]["base_relative"] / "tokenizer.json"))
    work = {"fixed_length_ids": plan["fixed_length_ids"]}
    for key in ("measured", "warmup"):
        work[key] = []
        for row in plan[key]:
            raw = data[row["index"]]
            q = raw["question"].strip()
            tokens = h.encode(tok, q, h.ADAPTER)
            if hashlib.sha256(json.dumps(tokens).encode()).hexdigest() != row["prompt_hash"]:
                raise ValueError("Serving prompt differs from its recorded tokens.")
            work[key].append(
                {
                    "id": row["id"],
                    "question": q,
                    "gold": raw["answer"].strip(),
                    "prompt_ids": {"dynamic_and_merged": tokens},
                }
            )
    return work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--batch", required=True, type=Path)
    args = parser.parse_args()
    batch = args.batch.resolve()
    if (
        batch.parent != ROOT / "outputs/tuft"
        or os.environ.get("REASONINGDISTILL_ROOT") != str(ROOT)
        or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"
    ):
        parser.error("Use scripts/run.sh tuft gpu and a new output path under outputs/tuft.")
    plan = prior.read(ROOT / "configs/serving.json")
    plan["pins"] = {
        "base_relative": "models/qwen2.5_3b_instruct",
        "adapter_relative": args.adapter.resolve(strict=True).relative_to(ROOT),
    }
    work = workload(ROOT / "sources/TokenSkip/datasets/gsm8k/train.jsonl", plan)
    batch.mkdir(exist_ok=False)
    h.write(batch / "summary.json", phase(batch, work, plan))


if __name__ == "__main__":
    main()
