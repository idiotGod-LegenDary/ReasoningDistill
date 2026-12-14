"""One-loopback-server A/B benchmark for the frozen TokenSkip serving workload."""

import hashlib
import json
import math
import os
import signal
import statistics
import subprocess

MARKER = "\n\nThe final answer is:"
BASE = "base"
ADAPTER = "step600"
PORT = 17622


def sha(p):
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def rows(path, items):
    with path.open("x", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")


def encode(tokenizer, question, role):
    control = "<|eot_id|>0.9<|eot_id|>" if role == ADAPTER else ""
    prompt = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
        "Please reason step by step, and put your final answer within \\boxed{}.\n"
        f"{question}{control}<|im_end|>\n<|im_start|>assistant\n"
    )
    return tokenizer.encode(prompt, add_special_tokens=False).ids


def distribution(xs):
    if not xs:
        return None
    xs = sorted(xs)
    return {
        "mean": statistics.fmean(xs),
        "p50": statistics.median(xs),
        "p95": xs[math.ceil(len(xs) * 0.95) - 1],
        "n": len(xs),
    }


def metrics(rs, seconds):
    count = len(rs)
    tokens = sum(r["completion_tokens"] for r in rs)
    return {
        "n": count,
        "correct": sum(r["correct"] for r in rs),
        "empty": sum(not r["text"].strip() for r in rs),
        "at_cap": sum(r["finish_reason"] == "length" for r in rs),
        "completion_tokens": tokens,
        "mean_completion_tokens": tokens / count,
        "mean_cot_tokens": statistics.fmean(r["cot_tokens"] for r in rs),
        "ttft_seconds": distribution(
            [r["ttft_seconds"] for r in rs if r["ttft_seconds"] is not None]
        ),
        "e2e_seconds": distribution([r["e2e_seconds"] for r in rs]),
        "wall_seconds": seconds,
        "requests_per_second": count / seconds,
        "output_tokens_per_second": tokens / seconds,
    }


def stop(server):
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait(timeout=10)
