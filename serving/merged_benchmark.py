"""Measure baseline, dynamic LoRA, and a merged BF16 checkpoint on one GPU."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import serving_helpers as h

ROUTES = {"base": "base", "dynamic": "step600", "merged": "step600-merged"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def request(role, item, fixed):
    prompts = item["prompt_ids"]
    tokens = prompts["base" if role == "base" else "dynamic_and_merged"]
    payload = {
        "model": ROUTES[role],
        "prompt": tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512,
        "seed": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if fixed:
        payload.update(max_tokens=128, min_tokens=128, ignore_eos=True)
    req = urllib.request.Request(
        f"http://127.0.0.1:{h.PORT}/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first = None
    answer = []
    finish = None
    usage = None
    ended = False
    with urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            block = line[5:].strip()
            if block == b"[DONE]":
                ended = True
                break
            event = json.loads(block)
            if event.get("error"):
                raise RuntimeError(f"Stream error: {event['error']}")
            if event.get("model", ROUTES[role]) != ROUTES[role]:
                raise RuntimeError("Response did not use the provisioned model route.")
            if event.get("choices"):
                output = event["choices"][0]
                if output.get("text"):
                    if first is None:
                        first = time.perf_counter()
                    answer.append(output["text"])
                finish = output.get("finish_reason") or finish
            usage = event.get("usage") or usage
    ended_at = time.perf_counter()
    if not ended or not finish or usage is None or usage["prompt_tokens"] != len(tokens):
        raise RuntimeError("Incomplete streaming response or unexpected tokenized prompt.")
    if fixed and usage["completion_tokens"] != 128:
        raise RuntimeError("Fixed-length request did not emit exactly 128 tokens.")
    return {
        "id": item["id"],
        "text": "".join(answer),
        "finish_reason": finish,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "ttft_seconds": None if first is None else first - started,
        "e2e_seconds": ended_at - started,
    }


def run_phase(role, concurrency, items, fixed, grade):
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        values = list(pool.map(lambda item: request(role, item, fixed), items))
    seconds = time.perf_counter() - started
    if not fixed:
        for item, result in zip(items, values, strict=True):
            result.update(grade(item, result["text"]))
    return values, seconds


def fixed_metrics(values, seconds):
    totals = sum(r["completion_tokens"] for r in values)
    assert totals == 128 * len(values)
    return {
        "n": len(values),
        "completion_tokens": totals,
        "mean_completion_tokens": totals / len(values),
        "ttft_seconds": h.distribution(
            [r["ttft_seconds"] for r in values if r["ttft_seconds"] is not None]
        ),
        "e2e_seconds": h.distribution([r["e2e_seconds"] for r in values]),
        "wall_seconds": seconds,
        "requests_per_second": len(values) / seconds,
        "output_tokens_per_second": totals / seconds,
    }


def await_ready(server, roles):
    end = time.monotonic() + 260
    while time.monotonic() < end:
        if server.poll() is not None:
            raise RuntimeError(f"Serving process exited before ready ({server.returncode}).")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{h.PORT}/v1/models", timeout=3
            ) as response:
                published = {m["id"] for m in json.load(response)["data"]}
            if set(roles) == published:
                return
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError("Timed out waiting for the new model routes.")


def wait_gpu(root):
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        result = subprocess.run(
            [sys.executable, "-B", str(root / "scripts/gpu_preflight.py")],
            capture_output=True,
            text=True,
            timeout=40,
        )
        if result.returncode == 0:
            return
        if result.returncode != 75:
            raise RuntimeError(result.stderr.strip())
        time.sleep(10)
    raise RuntimeError("GPU is still occupied. No additional service was started.")


@contextmanager
def server_for(root, batch, scratch, block, roles, base, adapter, graph=None):
    wait_gpu(root)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", h.PORT))
    dynamic = "dynamic" in roles
    weights = base if dynamic else scratch / "merged-step600"
    route = ROUTES["base" if dynamic else "merged"]
    command = [
        "vllm",
        "serve",
        str(weights),
        "--host",
        "127.0.0.1",
        "--port",
        str(h.PORT),
        "--served-model-name",
        route,
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        "0.55",
        "--max-model-len",
        "1536",
        "--max-num-seqs",
        "32",
        "--generation-config",
        "vllm",
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
        "--enforce-eager",
        "--disable-log-stats",
        "--seed",
        "0",
    ]
    if graph is not None:
        command.remove("--enforce-eager")
        command.extend(["--compilation-config", json.dumps(graph)])
    if dynamic:
        command += [
            "--enable-lora",
            "--max-loras",
            "1",
            "--max-lora-rank",
            "8",
            "--lora-modules",
            f"{ROUTES['dynamic']}={adapter}",
        ]
    h.write(
        batch / (block + "_server_settings.json"),
        {"argv": command, "expected_routes": [ROUTES[r] for r in roles]},
    )
    with tempfile.TemporaryDirectory(prefix="rd-vllm-", dir="/tmp") as temp:
        env = os.environ.copy()
        env.update(
            VLLM_NO_USAGE_STATS="1",
            VLLM_USE_V2_MODEL_RUNNER="0",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TMPDIR=temp,
            VLLM_CACHE_ROOT=str(Path(temp) / "vllm"),
            TORCHINDUCTOR_CACHE_DIR=str(Path(temp) / "inductor"),
            TRITON_CACHE_DIR=str(Path(temp) / "triton"),
        )
        with (batch / (block + "_server.log")).open("x", encoding="utf-8") as log:
            started = time.perf_counter()
            server = subprocess.Popen(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                await_ready(server, [ROUTES[r] for r in roles])
                yield time.perf_counter() - started
            finally:
                h.stop(server)
