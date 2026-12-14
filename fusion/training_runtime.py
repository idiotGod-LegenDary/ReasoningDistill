"""TuFT sampling, training data alignment, evaluation and launch."""

import math
import os
import secrets
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import service as shared
import teacher_scores as io
import trajectory_gate as gate

FILES = ("adapter_config.json", "adapter_model.safetensors")


def artifact(root, paths):
    for relative, digest in paths.items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or io.digest(path) != digest:
            raise ValueError(f"Input differs from the run plan: {relative}")


def progress(path, phase, **details):
    shared.status(path, phase, **details)
    print(phase, details, flush=True)


def request_sample(types, sampler, question, role, cfg, count, temperature, seed):
    prompt = types.ModelInput.from_ints(question[f"{role}_prompt_ids"])
    params = types.SamplingParams(
        max_tokens=cfg["cap"], temperature=temperature, top_p=1.0, seed=seed
    )
    return sampler.sample(prompt=prompt, num_samples=count, sampling_params=params)


def decode_sample(output, question, cfg, decode, extract, eos, count, seed):
    if len(output.sequences) != count:
        raise ValueError("Backend did not produce the planned sequence count.")
    rows = []
    for index, sequence in enumerate(output.sequences):
        ids = list(sequence.tokens)
        text = decode(ids)
        prediction = extract(question["question"], text) if text else None
        decision = gate.classify(
            prediction,
            question["gold"],
            getattr(sequence, "stop_reason", None),
            ids,
            cfg["cap"],
            eos,
        )
        raw = getattr(sequence, "logprobs", None)
        scores = list(raw) if raw is not None else None
        if (
            not ids
            or scores is None
            or len(scores) != len(ids)
            or any(x is None or not math.isfinite(float(x)) or float(x) > 1e-5 for x in scores)
        ):
            scores = None
        rows.append(
            {
                "id": question["id"],
                "gold": question["gold"],
                "index": index,
                "seed": seed,
                "response_ids": ids,
                "text": text,
                "prediction": prediction,
                "outcome": decision,
                "formatted": gate.MARKER in text,
                "sampling_logprobs": scores,
                "generated_non_eos_tokens": len(ids) - int(decision["terminal_eos_present"]),
            }
        )
    return rows


def supervised_datum(types, prompt, answer, weight=1.0):
    if not prompt or not answer:
        raise ValueError("SFT needs a prompt and a response.")
    targets = prompt[1:] + answer
    weights = [0.0] * (len(prompt) - 1) + [weight] * len(answer)
    return types.Datum(
        model_input=types.ModelInput.from_ints((prompt + answer)[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=targets, dtype="int64", shape=[len(targets)]),
            "weights": types.TensorData(data=weights, dtype="float32", shape=[len(weights)]),
        },
    )


def weighted_nll(result, datums):
    nll = weight = 0.0
    for output, datum in zip(result.loss_fn_outputs, datums, strict=True):
        logprobs = output["logprobs"]
        values = logprobs.data if hasattr(logprobs, "data") else logprobs
        for value, use in zip(values, datum.loss_fn_inputs["weights"].data, strict=True):
            if use:
                nll -= float(value) * use
                weight += use
    return nll / weight


def compare(reference, candidate):
    if not reference or len(reference) != len(candidate):
        raise ValueError("Paired evaluation requires complete equal panels.")
    pairs = list(zip(reference, candidate, strict=True))
    if any(a["id"] != b["id"] for a, b in pairs):
        raise ValueError("Paired evaluation IDs differ.")
    both = [(a, b) for a, b in pairs if a["outcome"]["correct"] and b["outcome"]["correct"]]

    def section(paired):
        if not paired:
            return {
                "count": 0,
                "mean_tokens": None,
                "reference_mean_tokens": None,
                "relative_token_reduction": None,
            }
        x = statistics.fmean(a["generated_non_eos_tokens"] for a, _ in paired)
        y = statistics.fmean(b["generated_non_eos_tokens"] for _, b in paired)
        return {
            "count": len(paired),
            "reference_mean_tokens": x,
            "mean_tokens": y,
            "relative_token_reduction": (x - y) / x if x else None,
        }

    return {
        "reference_correct": sum(a["outcome"]["correct"] for a, _ in pairs),
        "correct": sum(b["outcome"]["correct"] for _, b in pairs),
        "corrected": sum(not a["outcome"]["correct"] and b["outcome"]["correct"] for a, b in pairs),
        "regressed": sum(a["outcome"]["correct"] and not b["outcome"]["correct"] for a, b in pairs),
        "capped": sum(b["outcome"]["cap_reached"] for _, b in pairs),
        "reference_capped": sum(a["outcome"]["cap_reached"] for a, _ in pairs),
        "formatted": sum(b["formatted"] for _, b in pairs),
        "all": section(pairs),
        "both_correct": section(both),
    }


def insert_initial(trainer, private, source, hashes):
    import torch
    from safetensors.torch import load_file

    name = "stage0-exact"
    uri = trainer.save_state(name=name).result(timeout=180).path
    run, kind, leaf = uri.removeprefix("tinker://").split("/")
    if (
        not uri.startswith("tinker://")
        or str(uuid.UUID(run)) != run
        or kind != "weights"
        or leaf != name
    ):
        raise ValueError("Unexpected private native training checkpoint.")
    target = private / "checkpoints" / run / name / "adapter"
    if target.resolve() != target or not target.is_dir():
        raise ValueError("Missing private native training checkpoint.")
    for filename in FILES:
        temporary = target / (filename + ".seed")
        shutil.copyfile(source / filename, temporary)
        if io.digest(temporary) != hashes[filename]:
            raise ValueError("Stage-0 adapter copy failed verification.")
        temporary.replace(target / filename)
    trainer.load_state(uri).result(timeout=180)
    exported = trainer.save_weights_for_sampler(name="stage0-verified").result(timeout=180).path
    adapter = shared.locate_checkpoint(private / "checkpoints", exported, "stage0-verified")
    a = load_file(source / FILES[1], device="cpu")
    b = load_file(adapter / FILES[1], device="cpu")
    if a.keys() != b.keys() or len(a) != 504 or not all(torch.equal(a[k], b[k]) for k in a):
        raise ValueError("Independent training client did not load all 504 exact stage-0 tensors.")
    return exported


def load_sampler(client, private, trainer, source, name):
    path = trainer.save_weights_for_sampler(name=name).result(timeout=180).path
    target = shared.locate_checkpoint(private / "checkpoints", path, name)
    for filename in FILES:
        temporary = target / (filename + ".seed")
        shutil.copyfile(source / filename, temporary)
        if io.digest(temporary) != io.digest(source / filename):
            raise ValueError("The private evaluation adapter copy differs.")
        temporary.replace(target / filename)
    return client.create_sampling_client(model_path=path)


def snapshot(trainer, client, private, batch, arm, step):
    name = f"{arm}-{step}"
    path = trainer.save_weights_for_sampler(name=name).result(timeout=180).path
    target = shared.locate_checkpoint(private / "checkpoints", path, name)
    if step == 0:
        raise ValueError("Use the verified stage-0 source for zero-update arms.")
    dst = batch / "adapters" / arm
    dst.mkdir(parents=True, exist_ok=False)
    for filename in FILES:
        shutil.copyfile(target / filename, dst / filename)
    return client.create_sampling_client(model_path=path), {f: io.digest(dst / f) for f in FILES}


def evaluate(types, sampler, questions, label, cfg, decode, extract, eos, batch, phase):
    rows = []
    parallelism = cfg["eval_concurrency"]
    seed = 72513
    for start in range(0, len(questions), parallelism):
        group = questions[start : start + parallelism]
        future = [request_sample(types, sampler, q, "student", cfg, 1, 0.0, seed) for q in group]
        for q, item in zip(group, future, strict=True):
            (row,) = decode_sample(item.result(timeout=240), q, cfg, decode, extract, eos, 1, seed)
            io.append_row(batch / f"eval_{label}.jsonl", row)
            rows.append(row)
        progress(phase, "evaluation", arm=label, completed=len(rows), total=len(questions))
    return rows


def upstream_opd(directory):
    from importlib import util

    path = directory / "upstream_opd_dataset.py"
    spec = util.spec_from_file_location("pinned_tuft_opd_dataset", path)
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.build_distillation_datum


def verify_sdk(bundle):
    from tinker import types

    build = upstream_opd(bundle)
    types.SamplingParams(max_tokens=8, temperature=1.0, top_p=1.0, seed=42)
    sft = supervised_datum(types, [10, 11, 12], [20, 21])
    opd = build(
        prompt=types.ModelInput.from_ints([10, 11, 12]),
        answer_tokens=[20, 21],
        sampling_logprobs=[-0.3, -0.4],
        advantages=[0.1, -0.2],
    )
    assert sft.model_input.length == opd.model_input.length == 4
    assert list(opd.loss_fn_inputs["target_tokens"].data) == [0, 0, 20, 21]
    assert list(sft.loss_fn_inputs["weights"].data) == [0.0, 0.0, 1.0, 1.0]
    assert list(opd.loss_fn_inputs["advantages"].data)[:2] == [0.0, 0.0]
    print("Verified native SDK datums, prompt masks and pinned upstream import.", flush=True)


def launch(root, batch, bundle, plan, panel, development, teacher_plan, run):
    batch.mkdir(parents=True, exist_ok=False)
    for file in bundle.iterdir():
        if not file.is_file():
            continue
        shutil.copyfile(
            file, batch / ("INPUT_MANIFEST.sha256" if file.name == "MANIFEST.sha256" else file.name)
        )
    phase = batch / "status.json"
    key = "tml-" + secrets.token_urlsafe(32)
    sizes = []
    stop = threading.Event()
    watcher = None
    started = time.monotonic()
    try:
        progress(phase, "verifying_inputs", mode=plan["mode"])
        io.write_json(batch / "runtime.json", shared.validate_runtime(root, teacher_plan))
        artifact(root, plan["remote_pins"])
        if shutil.disk_usage(batch).free < 512 * 2**20:
            raise ValueError("Insufficient shared space for adapters and logs.")
        with socket.socket() as port:
            port.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            port.bind((shared.HOST, shared.PORT))
        with tempfile.TemporaryDirectory(prefix="rd-tr-", dir="/tmp") as scratch:
            private = Path(scratch)
            config = private / "server.yaml"
            log = private / "server.log"
            io.write_json(config, shared.server_config(root, private, teacher_plan, key))
            env = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "NO_PROXY": "127.0.0.1,localhost",
                "TMPDIR": scratch,
                "RAY_TMPDIR": scratch,
                "VLLM_CACHE_ROOT": str(private / "vllm-cache"),
            }
            os.environ["NO_PROXY"] = env["NO_PROXY"]
            watcher = threading.Thread(
                target=shared.watch_gpu, args=(stop, batch / "gpu_samples.csv", sizes), daemon=True
            )
            watcher.start()
            progress(phase, "starting_tuft")
            try:
                with log.open("x", encoding="utf-8") as stream:
                    server = subprocess.Popen(
                        [
                            "tuft",
                            "launch",
                            "--host",
                            shared.HOST,
                            "--port",
                            str(shared.PORT),
                            "--config",
                            str(config),
                        ],
                        cwd=root,
                        env=env,
                        start_new_session=True,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
                    try:
                        shared.ready(server)
                        result = run(
                            root, batch, private, plan, panel, development, teacher_plan, key, phase
                        )
                    finally:
                        shared.stop_server(server)
            finally:
                if log.exists():
                    (batch / "server.log").write_text(
                        log.read_text(encoding="utf-8", errors="replace").replace(
                            key, "[redacted]"
                        ),
                        encoding="utf-8",
                    )
        stop.set()
        watcher.join(timeout=15)
        io.write_json(
            batch / "summary.json",
            {
                **result,
                "wall_seconds": time.monotonic() - started,
                "sampled_peak_mib": max(sizes) if sizes else None,
            },
        )
        progress(phase, "completed")
    except (Exception, KeyboardInterrupt) as err:
        progress(
            phase,
            "failed",
            error_type=type(err).__name__,
            error=str(err).replace(key, "[redacted]"),
        )
        raise
    finally:
        stop.set()
        if watcher:
            watcher.join(timeout=15)
        temporary = batch / "MANIFEST.tmp"
        with temporary.open("x", encoding="utf-8") as stream:
            for path in sorted(batch.rglob("*")):
                if path.is_file() and path != temporary:
                    stream.write(f"{io.digest(path)}  {path.relative_to(batch).as_posix()}\n")
        temporary.replace(batch / "MANIFEST.sha256")


def fixtures():
    from types import SimpleNamespace

    fake = SimpleNamespace(
        ModelInput=SimpleNamespace(from_ints=tuple),
        Datum=SimpleNamespace,
        TensorData=SimpleNamespace,
    )
    example = supervised_datum(fake, [10, 11, 12], [20, 21])
    assert example.model_input == (10, 11, 12, 20)
    assert example.loss_fn_inputs["target_tokens"].data == [11, 12, 20, 21]
    assert example.loss_fn_inputs["weights"].data == [0, 0, 1, 1]
    row = {
        "id": "question",
        "outcome": {"correct": True, "cap_reached": False},
        "formatted": False,
        "generated_non_eos_tokens": 100,
    }
    assert (
        compare([row], [{**row, "generated_non_eos_tokens": 80}])["both_correct"][
            "relative_token_reduction"
        ]
        == 0.2
    )
    return gate.local_checks()
