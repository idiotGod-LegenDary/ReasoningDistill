"""Paired held-out evaluation of frozen Step 600 and verified compact adapters."""

import sys

import service as shared
import teacher_scores as io
import training_runtime as core


def run(root, batch, private, plan, panel, development, teacher_plan, key, phase):
    import tinker
    from tinker import types
    from tokenizers import Tokenizer

    sys.path.insert(0, str(root / "sources/TokenSkip"))
    from data_processing.answer_extraction import extract_last_single_answer

    tokenizer = Tokenizer.from_file(str(root / teacher_plan["model_relative"] / "tokenizer.json"))

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)

    def extract(q, t):
        return extract_last_single_answer(q, t, task="cot")

    client = tinker.ServiceClient(base_url=f"http://{shared.HOST}:{shared.PORT}", api_key=key)
    teacher, identity = shared.import_frozen_teacher(client, private, root, teacher_plan)
    io.write_json(batch / "teacher_identity.json", identity)
    trainer = client.create_lora_training_client(
        base_model=teacher_plan["model_id"],
        rank=teacher_plan["rank"],
        train_mlp=True,
        train_attn=True,
        train_unembed=False,
    )

    def evaluate(sampler, label):
        rows = (
            development
            if label == "step600"
            else [{**q, "student_prompt_ids": q["candidate_prompt_ids"]} for q in development]
        )
        return core.evaluate(
            types,
            sampler,
            rows,
            label,
            plan["training"],
            decode,
            extract,
            set(panel["eos_token_ids"]),
            batch,
            phase,
        )

    before = evaluate(teacher, "step600")
    reports = {}
    observed = {}
    for label, entry in plan["candidates"].items():
        sampler = core.load_sampler(client, private, trainer, root / entry["adapter"], label)
        observed[label] = evaluate(sampler, label)
        reports[label] = core.compare(before, observed[label])
    if len(observed) == 2:
        a, b = tuple(observed)
        reports["candidate_pair"] = {
            "reference": a,
            "candidate": b,
            **core.compare(observed[a], observed[b]),
        }
    return {
        "mode": "eval",
        "optimizer_updates": 0,
        "dataset": plan["dataset"],
        "metric": "exact numeric and response tokens excluding terminal EOS",
        "evaluated_questions": len(before),
        "results": reports,
    }
