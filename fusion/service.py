"""Loopback TuFT service and private adapter import."""

import importlib.metadata
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

import teacher_scores as score

HOST = "127.0.0.1"
PORT = 17610


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def status(path, state, **details):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"state": state, "updated_utc": utc(), **details}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def validate_runtime(root, plan):
    versions = {k: importlib.metadata.version(k).split("+", 1)[0] for k in plan["runtime"]}
    if versions != plan["runtime"]:
        raise ValueError(f"TuFT runtime mismatch: {versions}")
    for names in (
        plan["pinned_model_sha256"],
        {plan["adapter_relative"] + "/" + k: d for k, d in plan["adapter_sha256"].items()},
    ):
        for relative, expected in names.items():
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root) or score.digest(path) != expected:
                raise ValueError(f"Pinned input mismatch: {relative}")
    for path in (Path("/tmp"), root / "outputs" / "tuft"):
        if shutil.disk_usage(path).free < 256 * 2**20:
            raise ValueError(f"Insufficient scratch for the task in {path}")
    return versions


def server_config(root, private, plan, key):
    model = root / plan["model_relative"]
    settings = {k: v for k, v in plan["server"].items() if k not in ("host", "port")}
    return {
        "checkpoint_dir": str(private / "checkpoints"),
        "model_owner": "local-user",
        "supported_models": [
            {**settings, "model_name": plan["model_id"], "model_path": str(model), "colocate": True}
        ],
        "authorized_users": {key: "local-user"},
        "persistence": {"mode": "DISABLE"},
        "telemetry": {"enabled": False},
    }


def locate_checkpoint(root, path, name):
    if not path.startswith("tinker://"):
        raise ValueError("Missing native sampler checkpoint URI.")
    run_id, collection, leaf = path.removeprefix("tinker://").split("/")
    if str(uuid.UUID(run_id)) != run_id or collection != "sampler_weights" or leaf != name:
        raise ValueError("Unexpected native sampler checkpoint route.")
    adapter = root / run_id / name / "adapter"
    if adapter.resolve() != adapter or not adapter.is_dir():
        raise ValueError("The task's private registered adapter directory is missing.")
    return adapter


def import_frozen_teacher(client, private, root, plan):
    holder = client.create_lora_training_client(
        base_model=plan["model_id"],
        rank=plan["rank"],
        train_mlp=True,
        train_attn=True,
        train_unembed=False,
    )
    name = "frozen-tokenskip-direct-teacher"
    uri = holder.save_weights_for_sampler(name=name).result(timeout=180).path
    target = locate_checkpoint(private / "checkpoints", uri, name)
    config = score.read(target / "adapter_config.json")
    if (
        config["r"] != plan["rank"]
        or config["lora_alpha"] != plan["alpha"]
        or set(config["target_modules"]) != set(plan["target_modules"])
    ):
        raise ValueError("TuFT's private adapter template is incompatible with the source teacher.")
    for filename, expected in plan["adapter_sha256"].items():
        if Path(filename).name != filename:
            raise ValueError("Unexpected adapter filename.")
        dest = target / filename
        if dest.resolve() != dest or not dest.is_file():
            raise ValueError("Cannot replace a missing or linked adapter file.")
        temporary = target / (filename + ".seed")
        shutil.copyfile(root / plan["adapter_relative"] / filename, temporary)
        if score.digest(temporary) != expected:
            raise ValueError("Staged teacher adapter copy differs.")
        temporary.replace(dest)
        if score.digest(dest) != expected:
            raise ValueError("Registered teacher files differ after import.")
    return client.create_sampling_client(model_path=uri), {
        "sampler_checkpoint": uri,
        "adapter_sha256": plan["adapter_sha256"],
    }


def ready(server):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 510
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"TuFT server exited early with status {server.returncode}.")
        try:
            with opener.open(f"http://{HOST}:{PORT}/api/v1/healthz", timeout=3) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(3)
    raise TimeoutError("TuFT startup exceeded the microtest readiness window.")


def stop_server(server):
    if server.poll() is not None:
        return
    try:
        os.killpg(server.pid, signal.SIGTERM)
        server.wait(timeout=20)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait(timeout=10)


def watch_gpu(stop, path, values):
    csv = ("memory.used", "memory.free", "utilization.gpu")
    command = [
        "nvidia-smi",
        "--id=0",
        "--query-gpu=" + ",".join(csv),
        "--format=csv,noheader,nounits",
    ]
    with path.open("x", encoding="utf-8") as f:
        f.write("unix_time,used_mib,free_mib,util_pct\n")
        while not stop.is_set():
            try:
                data = subprocess.check_output(command, text=True, timeout=6).strip()
                used, free, util = (int(x.strip()) for x in data.split(","))
                values.append(used)
                f.write(f"{time.time():.3f},{used},{free},{util}\n")
                f.flush()
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            stop.wait(3)
