"""Train TokenSkip with per-example validation losses and persistent LoRA snapshots."""

import argparse
import hashlib
import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import torch
from llamafactory.train.sft import workflow
from llamafactory.train.tuner import run_exp
from transformers import TrainerCallback

CHECKPOINTS = {300, 600, 900, 1200, 1500, 1800, 2100, 2241}


def atomic_json(path, data):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    partial.rename(path)


ROW_KEY = "_rd_source_indices"


def append_rows(path, rows):
    with path.open("a", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def read_metadata(directory, preparation):
    verified = {
        **preparation["data_file_sha256"],
        "tokenization_manifest.jsonl": preparation["tokenization_manifest_sha256"],
    }
    for name, expected in verified.items():
        if sha256(directory / name) != expected:
            raise RuntimeError(f"Frozen data checksum mismatch: {name}")

    split = json.loads((directory / "split_manifest.json").read_text(encoding="utf-8"))["splits"]
    with (directory / "tokenization_manifest.jsonl").open(encoding="utf-8") as file:
        encodings = {row["source_index"]: row for row in map(json.loads, file)}
    metadata = {}
    for rows in split.values():
        for row in rows:
            encoding = encodings[row["source_index"]]
            if encoding["question_id"] != row["question_id"]:
                raise RuntimeError("Data split and encoding disagree on question identity.")
            metadata[row["source_index"]] = {
                **row,
                "supervised_tokens": encoding["supervised_tokens"],
            }
    return split, encodings, metadata


def attach_indices(dataset, rows, encodings):
    """Check prepared training bytes against the dataset actually sent into Trainer."""
    if len(dataset) != len(rows):
        raise RuntimeError(f"Unexpected dataset size: {len(dataset)} != {len(rows)}")
    indices = []
    for row, prepared in zip(dataset.select_columns(["input_ids", "labels"]), rows):
        source_index = prepared["source_index"]
        actual = hashlib.sha256(
            json.dumps([row["input_ids"], row["labels"]], separators=(",", ":")).encode()
        ).hexdigest()
        if actual != encodings[source_index]["encoding_sha256"]:
            raise RuntimeError(f"Trainer encoding changed at source row {source_index}.")
        indices.append(source_index)
    return dataset.add_column(ROW_KEY, indices)


class CollateWithIndices:
    def __init__(self, collator):
        self.collator = collator

    def __call__(self, features):
        indices = tuple(example.pop(ROW_KEY) for example in features)
        batch = self.collator(features)
        batch[ROW_KEY] = indices
        return batch


class TrainingChecks(TrainerCallback):
    def __init__(self):
        self.started = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        params = [
            (name, param.numel()) for name, param in model.named_parameters() if param.requires_grad
        ]
        if not params or any("lora_" not in name for name, _ in params):
            raise RuntimeError("The training setup must update only LoRA parameters.")
        if sum(size for _, size in params) != 14_966_784:
            raise RuntimeError("Unexpected number of trainable LoRA parameters.")
        self.started = perf_counter()
        self.snapshots = Path(args.output_dir).parent / "snapshots"
        self.snapshots.mkdir(exist_ok=False)
        torch.cuda.reset_peak_memory_stats()

    def on_log(self, args, state, control, logs=None, **kwargs):
        for name in ("loss", "grad_norm", "eval_loss"):
            if name in (logs or {}) and not math.isfinite(float(logs[name])):
                raise RuntimeError(f"Nonfinite {name} at optimizer step {state.global_step}.")

    def on_save(self, args, state, control, **kwargs):
        if state.global_step not in CHECKPOINTS:
            return
        source = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        snapshot = self.snapshots / f"step-{state.global_step:04d}"
        incomplete = snapshot.with_suffix(".part")
        incomplete.mkdir(exist_ok=False)
        if snapshot.exists():
            raise FileExistsError(snapshot)
        hashes = {}
        for name in ["adapter_config.json", "adapter_model.safetensors"]:
            shutil.copy2(source / name, incomplete / name)
            digest = sha256(incomplete / name)
            if digest != sha256(source / name):
                raise RuntimeError(f"Adapter copy verification failed at step {state.global_step}.")
            hashes[name] = digest
        atomic_json(
            incomplete / "snapshot.json",
            {
                "step": state.global_step,
                "epoch": state.epoch,
                "sha256": hashes,
            },
        )
        incomplete.rename(snapshot)
        print(f"SNAPSHOT step={state.global_step} epoch={state.epoch:.6f}", flush=True)


def install_instrumented_trainer(evidence, split, encodings, metadata):
    class InstrumentedTrainer(workflow.CustomSeq2SeqTrainer):
        def __init__(self, *args, **kwargs):
            arguments = kwargs["args"]
            if arguments.world_size != 1 or arguments.per_device_eval_batch_size != 1:
                raise RuntimeError("Item-level evidence expects single-device, batch-1 evaluation.")
            kwargs["train_dataset"] = attach_indices(
                kwargs["train_dataset"], split["train"], encodings
            )
            kwargs["eval_dataset"] = attach_indices(
                kwargs["eval_dataset"], split["validation"], encodings
            )
            kwargs["data_collator"] = CollateWithIndices(kwargs["data_collator"])
            self.training_items = []
            self.eval_items = []
            self.record_seconds = 0.0
            self.validation_instants = []
            self.previous_log_step = 0
            super().__init__(*args, **kwargs)

        def training_step(self, model, inputs, num_items_in_batch=None):
            started = perf_counter()
            for source_index in inputs.pop(ROW_KEY):
                self.training_items.append((self.state.global_step + 1, source_index))
            self.record_seconds += perf_counter() - started
            return super().training_step(model, inputs, num_items_in_batch)

        def flush_training_items(self):
            started = perf_counter()
            append_rows(
                evidence / "train_examples.jsonl",
                ({"step": step, **metadata[index]} for step, index in self.training_items),
            )
            self.training_items.clear()
            self.record_seconds += perf_counter() - started

        def log(self, logs, *args, **kwargs):
            if "loss" in logs:
                if self.training_items:
                    self.flush_training_items()
                append_rows(
                    evidence / "train_intervals.jsonl",
                    [
                        {
                            "start_step": self.previous_log_step + 1,
                            "step": self.state.global_step,
                            **logs,
                        }
                    ],
                )
                self.previous_log_step = self.state.global_step
            return super().log(logs, *args, **kwargs)

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **kwargs):
            (source_index,) = inputs.pop(ROW_KEY)
            result = super().prediction_step(
                model, inputs, prediction_loss_only, ignore_keys, **kwargs
            )
            loss = result[0]
            if loss is None:
                raise RuntimeError("Validation forward did not return a loss.")
            self.eval_items.append((source_index, loss.detach().reshape(())))
            return result

        def evaluation_loop(self, *args, **kwargs):
            self.eval_items.clear()
            result = super().evaluation_loop(*args, **kwargs)
            started = perf_counter()
            observed = Counter(index for index, _ in self.eval_items)
            expected = Counter(row["source_index"] for row in split["validation"])
            if observed != expected:
                raise RuntimeError("Validation did not cover each frozen item exactly once.")
            losses = torch.stack([loss for _, loss in self.eval_items]).cpu().tolist()
            mean = sum(losses) / len(losses)
            if any(not math.isfinite(loss) for loss in losses) or not math.isclose(
                mean, result.metrics["eval_loss"], rel_tol=1e-6, abs_tol=1e-7
            ):
                raise RuntimeError("Per-item validation loss disagrees with the Trainer aggregate.")
            step = self.state.global_step
            path = evidence / f"validation_step_{step:04d}.jsonl"
            if path.exists():
                raise RuntimeError(f"Validation snapshot already exists: {path.name}")
            append_rows(
                path,
                (
                    {"step": step, **metadata[index], "loss": loss}
                    for (index, _), loss in zip(self.eval_items, losses)
                ),
            )
            self.eval_items.clear()
            self.record_seconds += perf_counter() - started
            self.validation_instants.append({"step": step, "mean_loss": mean, "n": len(losses)})
            # The workflow evaluates once more after saving the final model.
            if step == self.state.max_steps:
                if self.training_items:
                    self.flush_training_items()
                (evidence / "instrumentation.json").write_text(
                    json.dumps(
                        {
                            "steps": self.validation_instants,
                            "explicit_recording_seconds": self.record_seconds,
                            "time_scope": "Metadata collection, buffered output and scalar validation checks.",
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            return result

    workflow.CustomSeq2SeqTrainer = InstrumentedTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/training/sft.json"))
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    root = Path(os.environ["REASONINGDISTILL_ROOT"]).resolve()
    batch = args.batch.resolve()
    if batch.parent != root / "outputs/tokenskip_train":
        raise ValueError("Training batch must be a new child of outputs/tokenskip_train.")
    if not (root / "data/inputs/training_preparation.json").is_file():
        raise FileNotFoundError("Run scripts/prepare.py first.")
    batch.mkdir(parents=True, exist_ok=False)
    shutil.copytree(root / "data/inputs", batch / "inputs")
    out = batch / "train"
    evidence = batch / "loss"
    if out.exists() or evidence.exists():
        raise FileExistsError("This batch already contains training artifacts.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("model_name_or_path", "dataset_dir"):
        config[key] = str((root / config[key]).resolve())
    if config.get("adapter_name_or_path") or config["model_name_or_path"] != str(
        root / "models/qwen2.5_3b_instruct"
    ):
        raise ValueError("Full SFT must initialize from the frozen original base.")
    pins = json.loads((root / "configs/tuft/fusion.json").read_text(encoding="utf-8"))[
        "pinned_model_sha256"
    ]
    for relative, expected in pins.items():
        if sha256(root / relative) != expected:
            raise ValueError(f"Base model artifact differs: {relative}")
    preparation = json.loads(
        (batch / "inputs/training_preparation.json").read_text(encoding="utf-8")
    )
    split, encodings, metadata = read_metadata(Path(config["dataset_dir"]), preparation)
    if (len(split["train"]), len(split["validation"])) != (5974, 664):
        raise RuntimeError("Unexpected split sizes.")
    if (
        config["seed"],
        config["num_train_epochs"],
        config["gradient_accumulation_steps"],
        config["per_device_train_batch_size"],
        config["eval_steps"],
        config["logging_steps"],
    ) != (42, 3, 8, 1, 300, 10):
        raise ValueError("Full SFT settings differ from the reference recipe.")

    # Transformers 4.49 floors the default update count per epoch even though it runs
    # a final partial gradient-accumulation group. Include that group in all epochs.
    updates = math.ceil(len(split["train"]) / 8) * 3
    config.update(
        {
            "output_dir": str(out),
            "eval_on_start": True,
            "logging_nan_inf_filter": False,
            "max_steps": updates,
        }
    )
    evidence.mkdir()
    (batch / "effective_training_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    install_instrumented_trainer(evidence, split, encodings, metadata)
    checks = TrainingChecks()
    run_exp(config, callbacks=[checks])
    for step in CHECKPOINTS:
        if not (batch / "snapshots" / f"step-{step:04d}" / "snapshot.json").is_file():
            raise RuntimeError(f"Missing adapter snapshot at step {step}.")

    state = json.loads((out / "trainer_state.json").read_text(encoding="utf-8"))
    if state["global_step"] != updates or not math.isclose(state["epoch"], 3.0):
        raise RuntimeError(f"Training ended before completing all three epochs: {state['epoch']}.")
    with (evidence / "train_examples.jsonl").open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    expected_counts = Counter({row["source_index"]: 3 for row in split["train"]})
    if Counter(row["source_index"] for row in rows) != expected_counts:
        raise RuntimeError("Training did not consume each frozen example exactly three times.")
    step_counts = Counter(row["step"] for row in rows)
    expected_steps = {step: (6 if step % 747 == 0 else 8) for step in range(1, updates + 1)}
    if step_counts != expected_steps:
        raise RuntimeError("Optimizer updates do not match the expected sample coverage.")
    for step in [0, *range(300, updates, 300), updates]:
        if not (evidence / f"validation_step_{step:04d}.jsonl").is_file():
            raise RuntimeError(f"Missing validation snapshot at step {step}.")
    adapter = out / "adapter_model.safetensors"
    if not adapter.is_file():
        raise RuntimeError("Final adapter was not saved.")
    metrics = {
        "global_step": updates,
        "epochs": state["epoch"],
        "training_examples_consumed": len(rows),
        "validation_samples": len(split["validation"]),
        "adapter_sha256": sha256(adapter),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "train_and_validate_seconds": perf_counter() - checks.started,
    }
    (batch / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
