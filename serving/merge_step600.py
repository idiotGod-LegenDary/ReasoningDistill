"""Merge a dense Qwen2 BF16 checkpoint and standard FP32 LoRA using bounded CPU RAM."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MB = 2**20
SHARD_BUDGET = 320 * MB
CONFIG_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)
TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * MB), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def validate_config(model, adapter):
    if model["model_type"] != "qwen2" or model.get("tie_word_embeddings") is not True:
        raise ValueError("Expected the pinned Qwen2 model with tied token embeddings.")
    if (
        adapter["peft_type"] != "LORA"
        or adapter["task_type"] != "CAUSAL_LM"
        or adapter.get("bias", "none") != "none"
        or adapter.get("use_rslora", False)
        or adapter.get("use_dora", False)
        or adapter.get("fan_in_fan_out", False)
        or any(
            adapter.get(name)
            for name in ("rank_pattern", "alpha_pattern", "modules_to_save", "layer_replication")
        )
        or set(adapter["target_modules"]) != TARGETS
    ):
        raise ValueError("Only the frozen dense standard LoRA configuration is supported.")
    if adapter["r"] != 8 or adapter["lora_alpha"] != 16:
        raise ValueError("Unexpected LoRA rank or scaling.")


def adapter_pairs(adapter_file):
    parsed = defaultdict(dict)
    with safe_open(str(adapter_file), framework="pt", device="cpu") as f:
        for key in f.keys():
            m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", key)
            if not m:
                raise ValueError(f"Unexpected adapter tensor: {key}")
            parsed[m[1] + ".weight"][m[2]] = f.get_tensor(key)
    if any(set(pair) != {"A", "B"} for pair in parsed.values()):
        raise ValueError("Adapter A/B tensors do not pair.")
    return parsed


def peft_crosscheck(weight, a, b, merged, rank, alpha, seed):
    # An independent PEFT Linear wrapper exercises reference safe_merge on a full real projection.
    from peft.tuners.lora.layer import Linear

    module = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
    module.weight = torch.nn.Parameter(weight, requires_grad=False)
    wrapper = Linear(module, "audit", r=rank, lora_alpha=alpha, lora_dropout=0.0)
    wrapper.lora_A["audit"].weight = torch.nn.Parameter(a, requires_grad=False)
    wrapper.lora_B["audit"].weight = torch.nn.Parameter(b, requires_grad=False)
    wrapper.eval()
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn((16, weight.shape[1]), generator=generator, dtype=torch.float32).to(
        torch.bfloat16
    )
    before = wrapper(x).float()
    wrapper.merge(safe_merge=True, adapter_names=["audit"])
    after = wrapper(x).float()
    if not torch.equal(module.weight, merged):
        raise ValueError("A streamed merged projection differs from PEFT safe_merge.")
    difference = before - after
    return {
        "weights_bit_identical_to_peft": True,
        "layer_input_rows": x.shape[0],
        "max_activation_delta": float(difference.abs().max()),
        "relative_activation_rms": float(
            difference.square().mean().sqrt() / before.square().mean().sqrt()
        ),
    }


def export(base, adapter, target):
    model_file = base / "config.json"
    adapter_file = adapter / "adapter_config.json"
    model, config = read(model_file), read(adapter_file)
    validate_config(model, config)
    source = read(base / "model.safetensors.index.json")
    weight_map = source["weight_map"]
    by_file = defaultdict(set)
    for key, name in weight_map.items():
        if Path(name).name != name:
            raise ValueError("Invalid source shard path.")
        by_file[name].add(key)
    factor = config["lora_alpha"] / config["r"]
    pairs = adapter_pairs(adapter / "adapter_model.safetensors")
    expected = {
        f"model.layers.{i}.{prefix}.{name}.weight"
        for i in range(model["num_hidden_layers"])
        for prefix in ("self_attn", "mlp")
        for name in TARGETS
        if (name in {"q_proj", "k_proj", "v_proj", "o_proj"}) == (prefix == "self_attn")
    }
    if set(pairs) != expected or not expected.issubset(weight_map):
        raise ValueError("LoRA targets do not exactly cover the expected projections.")
    snapshot = read(adapter / "snapshot.json")
    for name, digest in snapshot["sha256"].items():
        if Path(name).name != name or checksum(adapter / name) != digest:
            raise ValueError("The adapter differs from the frozen adapter snapshot.")

    pending = {}
    pending_bytes = 0
    target_map = {}
    shapes = {}
    sample_projections = {}
    changed = set()
    total_bytes = 0
    file_keys = []
    started = time.perf_counter()

    def flush():
        nonlocal pending_bytes
        if not pending:
            return
        shard = target / f"weight-block-{len(file_keys) + 1:04}.safetensors"
        save_file(pending, str(shard), metadata={"format": "pt"})
        file_keys.append((shard, tuple(pending)))
        pending.clear()
        pending_bytes = 0

    with torch.inference_mode():
        for source_name, declared in sorted(by_file.items()):
            with safe_open(str(base / source_name), framework="pt", device="cpu") as sf:
                if set(sf.keys()) != declared:
                    raise ValueError("Source shard inventory differs from its index.")
                for name in sorted(declared):
                    weight = sf.get_tensor(name)
                    if weight.dtype != torch.bfloat16:
                        raise ValueError(f"Unexpected source dtype for {name}.")
                    output = weight
                    if name in pairs:
                        a, b = (pairs[name][key] for key in ("A", "B"))
                        rank = config["r"]
                        if (
                            weight.ndim != 2
                            or a.shape != (rank, weight.shape[1])
                            or b.shape != (weight.shape[0], rank)
                            or a.dtype != torch.float32
                            or b.dtype != torch.float32
                        ):
                            raise ValueError(f"Unexpected shape or dtype for {name}.")
                        output = (weight.float() + ((b @ a) * factor)).to(weight.dtype)
                        if not torch.isfinite(output).all():
                            raise ValueError(f"Non-finite merged tensor: {name}.")
                        projection = name.split(".")[-2]
                        if projection not in sample_projections:
                            sample_projections[projection] = {
                                "tensor": name,
                                **peft_crosscheck(
                                    weight,
                                    a,
                                    b,
                                    output,
                                    rank,
                                    config["lora_alpha"],
                                    2026 + len(sample_projections),
                                ),
                            }
                        if not torch.equal(output, weight):
                            changed.add(name)
                    size = nbytes(output)
                    if pending_bytes + size > SHARD_BUDGET:
                        flush()
                    pending[name] = output
                    pending_bytes += size
                    total_bytes += size
                    shapes[name] = list(output.shape)
                    if pending_bytes >= SHARD_BUDGET:
                        flush()
                    del output, weight
            print(f"Processed {source_name}: {len(shapes)} tensors", flush=True)
    flush()
    if len(sample_projections) != len(TARGETS) or set(shapes) != set(weight_map) or not changed:
        raise ValueError("Incomplete export evidence.")
    for number, (shard, keys) in enumerate(file_keys, 1):
        named = target / f"model-{number:05}-of-{len(file_keys):05}.safetensors"
        shard.rename(named)
        with safe_open(str(named), framework="pt", device="cpu") as check:
            if set(check.keys()) != set(keys) or check.metadata() != {"format": "pt"}:
                raise ValueError("Saved shard cannot be read back with its expected tensors.")
            for key in keys:
                saved = check.get_slice(key)
                if saved.get_shape() != shapes[key] or saved.get_dtype() != "BF16":
                    raise ValueError(f"Saved tensor shape or dtype differs: {key}.")
        target_map.update({key: named.name for key in keys})

    # Tied output embeddings use the source architecture's original index convention.
    if total_bytes != source["metadata"]["total_size"]:
        raise ValueError("The merged index does not preserve the BF16 parameter byte count.")
    for name in CONFIG_FILES:
        shutil.copyfile(base / name, target / name)
    write(
        target / "model.safetensors.index.json",
        {"metadata": {"total_size": total_bytes}, "weight_map": dict(sorted(target_map.items()))},
    )
    return {
        "configured_lora_projections": len(expected),
        "changed_projections": len(changed),
        "exported_base_tensors": len(shapes),
        "weight_shards": len(file_keys),
        "tensor_bytes": total_bytes,
        "adapter_factor": factor,
        "projection_checks": sample_projections,
        "export_seconds_before_hashing": time.perf_counter() - started,
        "export_sha256": {p.name: checksum(p) for p in sorted(target.iterdir())},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep the full merged checkpoint under the designated staging path.",
    )
    args = parser.parse_args()
    base, adapter, stage = (x.resolve(strict=True) for x in (args.base, args.adapter, args.stage))
    if stage in (base, adapter) or any(
        stage.is_relative_to(path) or path.is_relative_to(stage) for path in (base, adapter)
    ):
        raise ValueError("Choose a staging directory disjoint from both source archives.")
    if shutil.disk_usage(stage).free < 8 * 2**30:
        raise RuntimeError("Need at least 8 GiB free in the selected staging filesystem.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    report_path = stage / "merge_audit.json"
    if report_path.exists():
        raise FileExistsError("Use a fresh staging directory.")
    if args.keep:
        target = stage / "merged-step600"
        target.mkdir(exist_ok=False)
        report = export(base, adapter, target)
    else:
        with tempfile.TemporaryDirectory(prefix="rd-merge-", dir=stage) as tmp:
            target = Path(tmp).resolve(strict=True)
            if target.parent != stage:
                raise ValueError("Temporary output escapes the intended staging directory.")
            report = export(base, adapter, target)
    report.update(
        {
            "full_checkpoint_kept": args.keep,
            "base_index_sha256": checksum(base / "model.safetensors.index.json"),
            "adapter_snapshot_sha256": checksum(adapter / "snapshot.json"),
            "versions": {k: version(k) for k in ("torch", "peft", "safetensors")},
            "scope": "Full BF16 state-dict export and schema readback on CPU. PEFT weight checks and activation deltas on one actual projection of each kind. No full-model generation or serving latency measurement.",
        }
    )
    write(report_path, report)
    print(
        json.dumps({k: v for k, v in report.items() if k != "export_sha256"}, ensure_ascii=True),
        flush=True,
    )


if __name__ == "__main__":
    main()
