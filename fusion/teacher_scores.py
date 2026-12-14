"""Token-exact scoring and paired metrics for the frozen TokenSkip teacher screen."""

import hashlib
import json
import math
import statistics
import time


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 * 2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def append_row(path, row):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def score_path(sampler, model_input, prefix, continuation):
    if not prefix or not continuation:
        raise ValueError("A scored path needs a conditioning prefix and response tokens.")
    began = time.monotonic()
    tokens = prefix + continuation
    output = list(sampler.compute_logprobs(model_input(tokens)).result(timeout=140))
    if len(output) != len(tokens) or output[0] is not None:
        raise ValueError("TuFT prompt score alignment differs from the frozen token input.")
    scored = output[len(prefix) :]
    if any(p is None or not math.isfinite(float(p)) or float(p) > 1e-5 for p in scored):
        raise ValueError("Invalid response token log probability.")
    scored = [float(p) for p in scored]
    return {
        "response_token_logprobs": scored,
        "first": scored[0],
        "mean": statistics.fmean(scored),
        "request_seconds": time.monotonic() - began,
    }
