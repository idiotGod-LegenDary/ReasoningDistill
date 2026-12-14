"""Train matched compact-reference SFT and verified online distillation arms."""

import inspect
import sys
import time
from collections import Counter

import service as shared
import teacher_scores as io
import training_runtime as core
import trajectory_gate as gate

ARMS = ("compact_sft", "compact_sft_opd")


def tail_start(tokenizer, ids, text):
    if text.count(gate.MARKER) != 1:
        return None
    head = tokenizer.encode(text.split(gate.MARKER, 1)[0], add_special_tokens=False).ids
    boundary = next(
        (i for i, (a, b) in enumerate(zip(ids, head)) if a != b), min(len(ids), len(head))
    )
    return boundary if boundary > 8 else None


def train_one(
    types,
    client,
    trainer,
    initial,
    teacher,
    build_opd,
    tokenizer,
    extract,
    questions,
    plan,
    batch,
    phase,
    arm,
    evaluate_at,
):
    cfg = plan["training"]

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)

    eos = {151643, 151645}
    steps = []
    checkpoints = {}
    for move, start in enumerate(range(0, len(questions), cfg["questions_per_update"]), 1):
        began = time.monotonic()
        group = questions[start : start + cfg["questions_per_update"]]
        core.progress(phase, "training", arm=arm, step=move, total=cfg["updates"])
        op_rows = []
        counts = Counter()
        pending_datums = []
        if arm == "compact_sft_opd":
            uri = (
                initial
                if move == 1
                else trainer.save_weights_for_sampler(name=f"current-{move}")
                .result(timeout=180)
                .path
            )
            sampler = client.create_sampling_client(model_path=uri)
            selected = group[: cfg["online_per_update"]]
            futures = [
                core.request_sample(types, sampler, q, "student", cfg, 1, 1.0, q["rollout_seed"])
                for q in selected
            ]
            for q, future in zip(selected, futures, strict=True):
                (row,) = core.decode_sample(
                    future.result(timeout=240), q, cfg, decode, extract, eos, 1, q["rollout_seed"]
                )
                counts[row["outcome"]["category"]] += 1
                ids = row["response_ids"]
                lp = row["sampling_logprobs"]
                boundary = tail_start(tokenizer, ids, row["text"])
                scores = None
                advantages = None
                if row["outcome"]["eligible"] and lp is not None and boundary is not None:
                    scores = io.score_path(
                        teacher, types.ModelInput.from_ints, q["teacher_prompt_ids"], ids[:boundary]
                    )["response_token_logprobs"]
                    advantages = gate.sampled_advantages(
                        lp[:boundary], scores, boundary, True, clip=cfg["clip"]
                    )
                    pending_datums.append((q, ids[:boundary], lp[:boundary], advantages))
                elif row["outcome"]["eligible"]:
                    counts["verified_without_eligible_reasoning"] += 1
                record = {
                    **row,
                    "step": move,
                    "active_prefix_tokens": boundary if scores is not None else 0,
                    "teacher_logprobs": scores,
                    "unscaled_advantages": advantages,
                }
                op_rows.append(record)
                io.append_row(batch / "student_rollouts.jsonl", record)
        nll_tokens = sum(len(q["target_ids"]) for q in group)
        anchors = [
            core.supervised_datum(types, q["student_prompt_ids"], q["target_ids"], 1.0 / nll_tokens)
            for q in group
        ]
        ce = trainer.forward_backward(anchors, loss_fn="cross_entropy").result(timeout=240)
        anchor_nll = core.weighted_nll(ce, anchors)
        active_tokens = sum(len(a) for _, _, _, a in pending_datums)
        stats = None
        if active_tokens:
            factor = cfg["opd_weight"] / active_tokens
            datums = [
                build_opd(
                    prompt=types.ModelInput.from_ints(q["student_prompt_ids"]),
                    answer_tokens=ids,
                    sampling_logprobs=lp,
                    advantages=[factor * v for v in a],
                )
                for q, ids, lp, a in pending_datums
            ]
            feedback = trainer.forward_backward(datums, loss_fn="importance_sampling").result(
                timeout=240
            )
            stats = feedback.metrics
        trainer.optim_step(
            types.AdamParams(learning_rate=cfg["learning_rate"], grad_clip_norm=1.0)
        ).result(timeout=180)
        data = {
            "arm": arm,
            "step": move,
            "ids": [q["id"] for q in group],
            "ce_tokens": nll_tokens,
            "ce_nll": anchor_nll,
            "rollout_count": len(op_rows),
            "rollout_outcomes": dict(counts),
            "opd_datums": len(pending_datums),
            "opd_reasoning_tokens": active_tokens,
            "opd_stats": stats,
            "seconds": time.monotonic() - began,
        }
        steps.append(data)
        io.append_row(batch / "training_steps.jsonl", data)
        if move in cfg["archive_steps"]:
            label = f"{arm}_s{move}"
            sampler, hashes = core.snapshot(trainer, client, plan["_private"], batch, label, move)
            checkpoints[label] = {"hashes": hashes, "predictions": evaluate_at(sampler, label)}
    return steps, checkpoints


def run(root, batch, private, plan, panel, development, teacher_plan, key, phase):
    import tinker
    import torch
    from safetensors.torch import load_file
    from tinker import types
    from tokenizers import Tokenizer

    sys.path.insert(0, str(root / "sources/TokenSkip"))
    from data_processing.answer_extraction import extract_last_single_answer

    tokenizer = Tokenizer.from_file(str(root / teacher_plan["model_relative"] / "tokenizer.json"))

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)

    def extract(question, text):
        return extract_last_single_answer(question, text, task="cot")

    client = tinker.ServiceClient(base_url=f"http://{shared.HOST}:{shared.PORT}", api_key=key)
    kwargs = {
        "base_model": teacher_plan["model_id"],
        "rank": teacher_plan["rank"],
        "train_mlp": True,
        "train_attn": True,
        "train_unembed": False,
    }
    if "seed" in inspect.signature(client.create_lora_training_client).parameters:
        kwargs["seed"] = 42
    teacher, identity = shared.import_frozen_teacher(client, private, root, teacher_plan)
    io.write_json(batch / "teacher_identity.json", identity)
    cfg = plan["training"]
    eos = set(panel["eos_token_ids"])

    def evaluate_at(sampler, label):
        return core.evaluate(
            types, sampler, development, label, cfg, decode, extract, eos, batch, phase
        )

    before = evaluate_at(teacher, "step600")
    start_adapter = root / teacher_plan["adapter_relative"]
    initial_tensors = load_file(start_adapter / core.FILES[1], device="cpu")
    build = core.upstream_opd(batch)
    output = {}
    prediction_sets = {}
    for arm in ARMS:
        trainer = client.create_lora_training_client(**kwargs)
        initial = core.insert_initial(
            trainer, private, start_adapter, teacher_plan["adapter_sha256"]
        )
        steps, checkpoints = train_one(
            types,
            client,
            trainer,
            initial,
            teacher,
            build,
            tokenizer,
            extract,
            panel["questions"],
            {**plan, "_private": private},
            batch,
            phase,
            arm,
            evaluate_at,
        )
        stats = {}
        for label, record in checkpoints.items():
            tensors = load_file(batch / "adapters" / label / core.FILES[1], device="cpu")
            if tensors.keys() != initial_tensors.keys() or not all(
                torch.isfinite(v).all().item() for v in tensors.values()
            ):
                raise ValueError(
                    "A trained adapter has an invalid inventory or non-finite weights."
                )
            changed = sum(not torch.equal(tensors[name], v) for name, v in initial_tensors.items())
            if not changed:
                raise ValueError("None of the adapter tensors changed.")
            pred = record["predictions"]
            paired = core.compare(before, pred)
            subsets = {}
            for group in sorted({q["dev_group"] for q in development}):
                indices = [i for i, q in enumerate(development) if q["dev_group"] == group]
                subsets[group] = core.compare(
                    [before[i] for i in indices], [pred[i] for i in indices]
                )
            stats[label] = {
                "changed_tensors": changed,
                "hashes": record["hashes"],
                "vs_step600": paired,
                "dev_subsets": subsets,
            }
            prediction_sets[label] = pred
        output[arm] = {
            "steps": len(steps),
            "online_rollouts": sum(row["rollout_count"] for row in steps),
            "accepted_opd_rollouts": sum(row["opd_datums"] for row in steps),
            "opd_reasoning_tokens": sum(row["opd_reasoning_tokens"] for row in steps),
            "checkpoints": stats,
        }
    return {
        "mode": "train",
        "development_size": len(before),
        "arms": output,
        "opd_vs_matched_sft": {
            str(i): core.compare(
                prediction_sets[f"compact_sft_s{i}"], prediction_sets[f"compact_sft_opd_s{i}"]
            )
            for i in cfg["archive_steps"]
        },
    }
