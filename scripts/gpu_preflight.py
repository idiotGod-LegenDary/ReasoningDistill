"""Check GPU availability before starting this project's GPU workflow."""

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
config = json.loads((ROOT / "configs/isolation.json").read_text())
if config["gpu_policy"] != "exclusive":
    print("Expected gpu_policy=exclusive in configs/isolation.json.", file=sys.stderr)
    sys.exit(78)


def query(fields):
    return subprocess.check_output(
        ["nvidia-smi", *fields, "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).strip()


try:
    active = query(["--query-compute-apps=pid,process_name,used_gpu_memory"])
    if active:
        print("An existing GPU compute process is active; no job was started.", file=sys.stderr)
        sys.exit(75)
    free = int(query(["--id=0", "--query-gpu=memory.free"]).splitlines()[0])
    if free < int(config["gpu_min_free_mib"]):
        print(f"Insufficient free GPU memory: {free} MiB.", file=sys.stderr)
        sys.exit(75)
except (OSError, ValueError, subprocess.SubprocessError) as exc:
    print(f"GPU preflight failed: {exc}", file=sys.stderr)
    sys.exit(78)
print(f"GPU preflight passed: {free} MiB free. External jobs can still start later.")
