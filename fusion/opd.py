"""Train and evaluate Qwen3 on-policy distillation with fixed GSM8K splits."""

import argparse
import json
import os
import random
import secrets
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import service
import teacher_scores as io
from trajectory_gate import sampled_advantages

ROOT = Path(__file__).resolve().parents[1]


def problem(row, ds):
    gold = row["answer"].strip().replace(",", "").replace("$", "")
    return ds.Problem(row["question"].strip(), gold)


def train_loop(client, tok, ds, types, cfg, questions, batch):
    settings = cfg["train"]
    rng = random.Random(settings["seed"])
    trainer = client.create_lora_training_client(
        base_model=cfg["model"],
        rank=settings["lora_rank"],
        train_mlp=True,
        train_attn=True,
        train_unembed=False,
    )
    teacher = client.create_sampling_client(base_model=cfg["model"])
    sampling = types.SamplingParams(
        max_tokens=settings["max_new_tokens"], temperature=settings["temperature"]
    )
    for step in range(1, settings["num_steps"] + 1):
        uri = trainer.save_weights_for_sampler(name=f"policy-{step}").result(timeout=300).path
        student = client.create_sampling_client(model_path=uri)
        datums = []
        chosen = [rng.randrange(len(questions)) for _ in range(settings["batch_size"])]
        for index in chosen:
            row = questions[index]
            prompt = types.ModelInput.from_ints(ds.student_prompt_ids(tok, row.question))
            context = ds.teacher_prompt_ids(tok, row.question)
            output = student.sample(
                prompt=prompt, num_samples=settings["group_size"], sampling_params=sampling
            ).result(timeout=300)
            for sequence in output.sequences:
                answer = list(sequence.tokens)
                lp = list(sequence.logprobs)
                target = io.score_path(teacher, types.ModelInput.from_ints, context, answer)[
                    "response_token_logprobs"
                ]
                advantages = sampled_advantages(
                    lp, target, len(answer), True, clip=settings["adv_clip"]
                )
                datums.append(
                    ds.build_distillation_datum(
                        prompt=prompt,
                        answer_tokens=answer,
                        sampling_logprobs=lp,
                        advantages=advantages,
                    )
                )
                io.append_row(
                    batch / "rollouts.jsonl",
                    {
                        "step": step,
                        "pool_index": index,
                        "tokens": answer,
                        "student_logprobs": lp,
                        "teacher_logprobs": target,
                        "advantages": advantages,
                    },
                )
        if len(datums) != settings["batch_size"] * settings["group_size"]:
            raise ValueError("Incomplete rollout group.")
        trainer.forward_backward(datums, loss_fn="importance_sampling").result(timeout=300)
        trainer.optim_step(types.AdamParams(learning_rate=settings["learning_rate"])).result(
            timeout=300
        )
        if step in (4, 8, 16):
            uri = trainer.save_weights_for_sampler(name=f"step-{step}").result(timeout=300).path
            state = trainer.save_state(name=f"resume-{step}").result(timeout=300).path
            io.write_json(batch / f"step-{step}.json", {"sampler": uri, "state": state})
    return teacher, client.create_sampling_client(model_path=uri)


def evaluate(client, tok, ds, types, cfg, items, batch, teacher, student):
    params = types.SamplingParams(max_tokens=512, temperature=0.0)
    base = client.create_sampling_client(base_model=cfg["model"])
    for role, sampler, render in (
        ("base", base, ds.student_prompt_ids),
        ("teacher", teacher, ds.teacher_prompt_ids),
        ("student", student, ds.student_prompt_ids),
    ):
        for offset in range(0, len(items), 4):
            group = items[offset : offset + 4]
            requests = [
                sampler.sample(
                    prompt=types.ModelInput.from_ints(render(tok, row.question)),
                    num_samples=1,
                    sampling_params=params,
                )
                for row in group
            ]
            for i, (row, request) in enumerate(zip(group, requests, strict=True)):
                (sample,) = request.result(timeout=300).sequences
                answer = tok.decode(sample.tokens, skip_special_tokens=True).strip()
                io.append_row(
                    batch / f"{role}.jsonl",
                    {
                        "id": offset + i,
                        "correct": ds.is_correct(answer, row.gold),
                        "generated_tokens": len(sample.tokens),
                        "response": answer,
                    },
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--steps", type=int, choices=(4, 16), default=4)
    parser.add_argument("--seed", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--official",
        action="store_true",
        help="Evaluate on all 1,319 test questions after training",
    )
    args = parser.parse_args()
    batch = args.batch.resolve()
    if (
        batch.parent != ROOT / "outputs/tuft"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"
        or os.environ.get("REASONINGDISTILL_ROOT") != str(ROOT)
    ):
        parser.error("Use scripts/run.sh tuft gpu with a fresh batch under outputs/tuft.")
    import tinker
    from tinker import types
    from transformers import AutoTokenizer

    sys.path.insert(0, str(ROOT / "sources/TuFT/examples/on_policy_distillation"))
    import dataset as ds

    cfg = io.read(ROOT / "configs/tuft/opd.json")
    cfg["train"].update(num_steps=args.steps, seed=args.seed)
    indices = io.read(ROOT / "configs/tuft/opd_indices.json")
    if cfg["train"]["kl_coef"] != 1 or len(set(indices["train"] + indices["validation"])) != 356:
        raise ValueError("Expected the frozen TuFT profile.")
    for name, digest in io.read(ROOT / "configs/tuft/fusion.json")["checksums"].items():
        if io.digest(ROOT / name) != digest:
            raise ValueError(f"Upstream file changed: {name}")
    data = ROOT / "sources/TokenSkip/datasets/gsm8k"
    with (data / "train.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    train = [problem(rows[i], ds) for i in indices["train"]]
    dev = [problem(rows[i], ds) for i in indices["validation"][16:]]
    if args.official:
        with (data / "test.jsonl").open(encoding="utf-8") as f:
            dev = [problem(json.loads(line), ds) for line in f if line.strip()]
    model = ROOT / "models/qwen3_1.7b"
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    batch.mkdir(parents=True, exist_ok=False)
    io.write_json(
        batch / "config.json", {**cfg, "evaluation": "official" if args.official else "dev84"}
    )
    with socket.socket() as probe:
        probe.bind((service.HOST, service.PORT))
    key = "tml-" + secrets.token_urlsafe(32)
    plan = {
        "model_relative": model.relative_to(ROOT).as_posix(),
        "model_id": cfg["model"],
        "server": cfg["server"],
    }
    with tempfile.TemporaryDirectory(prefix="rd-opd-", dir="/tmp") as temporary:
        config = Path(temporary) / "server.yaml"
        io.write_json(config, service.server_config(ROOT, batch, plan, key))
        env = {**os.environ, "RAY_TMPDIR": temporary, "TMPDIR": temporary, "HF_HUB_OFFLINE": "1"}
        os.environ["NO_PROXY"] = "127.0.0.1,localhost"
        url = f"http://{service.HOST}:{service.PORT}"
        with tempfile.TemporaryFile() as log:
            child = subprocess.Popen(
                [
                    "tuft",
                    "launch",
                    "--config",
                    str(config),
                    "--host",
                    service.HOST,
                    "--port",
                    str(service.PORT),
                ],
                env=env,
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                service.ready(child)
                client = tinker.ServiceClient(base_url=url, api_key=key)
                teacher, student = train_loop(client, tok, ds, types, cfg, train, batch)
                evaluate(client, tok, ds, types, cfg, dev, batch, teacher, student)
            finally:
                service.stop_server(child)
                log.seek(0)
                (batch / "server.log").write_text(
                    log.read().decode(errors="replace").replace(key, "[redacted]"), encoding="utf-8"
                )


if __name__ == "__main__":
    main()
