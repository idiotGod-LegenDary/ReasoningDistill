"""Local CPU-only TokenSkip split, official preprocessing audit, and config preparation."""

import argparse
import collections
import copy
import hashlib
import importlib.metadata as md
import json
import os
import platform
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for key, value in {
    "CUDA_VISIBLE_DEVICES": "",
    "HF_HOME": str(ROOT / ".local/train-audit-cache/hf"),
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "MPLCONFIGDIR": str(ROOT / ".local/matplotlib"),
    "NUMBA_CACHE_DIR": str(ROOT / ".local/train-audit-cache/numba"),
}.items():
    os.environ[key] = value


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def identity(row):
    m = re.search(r"<\|eot_id\|>(0\.[5-9])<\|eot_id\|>$", row["input"])
    q = row["input"][: m.start()] if m else row["input"]
    return {
        "question_id": sha(" ".join(q.split()).encode()),
        "ratio": m.group(1) if m else "1.0",
        "question": q,
    }


def main():
    import numpy as np
    import torch
    from datasets import Dataset
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.collator import SFTDataCollatorWith4DAttentionMask
    from llamafactory.data.converter import AlpacaDatasetConverter
    from llamafactory.data.parser import DatasetAttr
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.hparams import DataArguments
    from transformers import AutoTokenizer

    if not __debug__:
        raise RuntimeError("Run data checks with assertions enabled.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-path", type=Path, default=ROOT / "models/qwen2.5_3b_instruct")
    parser.add_argument("--source", type=Path, default=ROOT / "sources/TokenSkip")
    args = parser.parse_args()
    src = args.source / "datasets/gsm8k"
    raw_path = src / "llamafactory_inputs/mydataset_compressed_gsm8k_llmlingua2_qwen_3B.json"
    if (
        sha(raw_path.read_bytes())
        != "df73ea50eeaa8ad6bd38cb2b101cc46193d5134e0c5783f1977cf0c8c4200ff3"
    ):
        raise ValueError("Unexpected TokenSkip data revision.")
    rows = json.loads(raw_path.read_text(encoding="utf-8"))
    ids = [identity(r) for r in rows]
    assert len(rows) == 6638 and len({r["question_id"] for r in ids}) == 6638
    official_test = [
        json.loads(x) for x in (src / "test.jsonl").open(encoding="utf-8") if x.strip()
    ]
    test_ids = {sha(" ".join(r["question"].split()).encode()) for r in official_test}
    assert not test_ids.intersection(r["question_id"] for r in ids)
    split = Dataset.from_dict({"source_index": list(range(len(rows)))}).train_test_split(
        test_size=0.1, seed=42
    )
    train = list(split["train"]["source_index"])
    validation = list(split["test"]["source_index"])
    assert len(train) == 5974 and len(validation) == 664 and not set(train) & set(validation)
    dest = ROOT / "data/tokenskip_3b_seed42"
    dest.mkdir(exist_ok=False, parents=True)
    for name, indexes in [
        ("train", train),
        ("validation", validation),
        ("probe_validation", validation[:64]),
    ]:
        write_json(dest / (name + ".json"), [rows[i] for i in indexes])
    registry = {
        "rd_" + name: {
            "file_name": name + ".json",
            "formatting": "alpaca",
            "columns": {"prompt": "instruction", "query": "input", "response": "output"},
        }
        for name in ["train", "validation", "probe_validation"]
    }
    write_json(dest / "dataset_info.json", registry)
    write_json(
        dest / "reload_examples.json",
        [
            {"source_index": i, **ids[i], "instruction": rows[i]["instruction"]}
            for i in validation[:8]
        ],
    )
    manifest = {
        "seed": 42,
        "algorithm": "datasets==3.1.0 Dataset.train_test_split(test_size=0.1, seed=42)",
        "source_sha256": sha(raw_path.read_bytes()),
        "counts": {
            "train": len(train),
            "validation": len(validation),
            "probe_validation": 64,
            "official_test": len(official_test),
        },
        "overlap_with_official_test": 0,
        "splits": {
            name: [
                {"source_index": i, "question_id": ids[i]["question_id"], "ratio": ids[i]["ratio"]}
                for i in indexes
            ]
            for name, indexes in [("train", train), ("validation", validation)]
        },
        "note": "Matches the published 10% split rule. The author did not publish a training-framework commit or split IDs, so exact author membership is unverified. Later training seeds keep these files unchanged.",
    }
    write_json(dest / "split_manifest.json", manifest)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path, local_files_only=True, trust_remote_code=False
    )
    original_vocab = len(tokenizer)
    data_args = DataArguments(
        template="qwen",
        default_system="You are a helpful assistant.",
        cutoff_len=2048,
        train_on_prompt=False,
        packing=False,
    )
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    assert len(tokenizer) == original_vocab
    converter = AlpacaDatasetConverter(DatasetAttr(load_from="file", dataset_name="rd"), data_args)
    processor = SupervisedDatasetProcessor(template, tokenizer, None, data_args)
    audit = []
    features = []
    examples = []
    for i, row in enumerate(rows):
        assert all(
            isinstance(row[k], str) and row[k].strip() for k in ["instruction", "input", "output"]
        )
        e = converter(row)
        source, target = template.encode_oneturn(
            tokenizer, e["_prompt"] + e["_response"], e["_system"], e["_tools"]
        )
        expected = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            + row["instruction"]
            + "\n"
            + row["input"]
            + "<|im_end|>\n<|im_start|>assistant\n"
        )
        assert source == tokenizer.encode(expected, add_special_tokens=False), (
            f"Prompt mismatch at {i}"
        )
        tokens, labels = processor._encode_data_example(
            e["_prompt"], e["_response"], e["_system"], e["_tools"], [], [], []
        )
        prefix = next((j for j, x in enumerate(labels) if x != -100), len(labels))
        assert len(tokens) == len(labels) <= 2048 and prefix > 0 and prefix < len(labels)
        assert labels[:prefix] == [-100] * prefix and labels[prefix:] == tokens[prefix:]
        audit.append(
            {
                "source_index": i,
                "question_id": ids[i]["question_id"],
                "prompt_tokens": len(source),
                "target_tokens": len(target),
                "full_tokens": len(source) + len(target),
                "effective_tokens": len(tokens),
                "supervised_tokens": len(labels) - prefix,
                "truncated": len(tokens) < len(source) + len(target),
                "encoding_sha256": sha(
                    json.dumps([tokens, labels], separators=(",", ":")).encode()
                ),
            }
        )
        features.append(
            {"input_ids": tokens, "attention_mask": [1] * len(tokens), "labels": labels}
        )
        if i < 3:
            examples.append(
                {
                    "source_index": i,
                    "prompt": expected,
                    "supervised_text": tokenizer.decode(tokens[prefix:], skip_special_tokens=False),
                    "masked_prefix_tokens": prefix,
                }
            )
    collator = SFTDataCollatorWith4DAttentionMask(
        tokenizer=tokenizer,
        template=template,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
        attn_implementation="sdpa",
    )
    shortest = min(range(len(features)), key=lambda i: len(features[i]["input_ids"]))
    longest = max(range(len(features)), key=lambda i: len(features[i]["input_ids"]))
    batch = collator([copy.deepcopy(features[shortest]), copy.deepcopy(features[longest])])
    assert torch.all(batch["labels"][batch["attention_mask"] == 0] == -100)
    with (dest / "tokenization_manifest.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for item in audit:
            f.write(json.dumps(item, separators=(",", ":")) + "\n")
    write_json(dest / "encoding_examples.json", examples)

    def stats(values):
        return {
            "min": min(values),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": max(values),
            "mean": float(np.mean(values)),
        }

    report = {
        "state": "local_preparation_complete",
        "scope": "CPU validation of converter, tokenizer, processor and collator.",
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            k: md.version(k)
            for k in [
                "llamafactory",
                "torch",
                "transformers",
                "tokenizers",
                "datasets",
                "peft",
                "accelerate",
            ]
        },
        "counts": manifest["counts"],
        "source_sha256": manifest["source_sha256"],
        "overlap_with_official_test": 0,
        "all_prompts_match_author_evaluation_format": True,
        "all_prompt_labels_masked": True,
        "padding_labels_masked": True,
        "tokenizer_vocab_size_unchanged": len(tokenizer),
        "delimiter_token_ids": tokenizer.encode("<|eot_id|>", add_special_tokens=False),
        "truncated_rows": sum(x["truncated"] for x in audit),
        "full_sequence_tokens": stats([x["full_tokens"] for x in audit]),
        "supervised_tokens": stats([x["supervised_tokens"] for x in audit]),
        "split_ratio_histograms": {
            name: dict(collections.Counter(ids[i]["ratio"] for i in indexes))
            for name, indexes in [("train", train), ("validation", validation)]
        },
        "longest_train_source_index": max(train, key=lambda i: audit[i]["effective_tokens"]),
        "tokenization_manifest_sha256": sha((dest / "tokenization_manifest.jsonl").read_bytes()),
        "data_file_sha256": {p.name: sha(p.read_bytes()) for p in dest.glob("*.json")},
    }
    panel = json.loads((ROOT / "configs/training/panel_indices.json").read_text(encoding="utf-8"))
    if len(panel) != 192 or len(set(panel)) != 192 or not set(panel) <= set(validation):
        raise ValueError("Panel is not a subset of validation.")
    ready = ROOT / "data" / "inputs"
    write_json(
        ready / "recheck_plan" / "validation_panel_192.json",
        {"items": [{"source_index": i, "question_id": ids[i]["question_id"]} for i in panel]},
    )
    write_json(ready / "training_preparation.json", report)
    write_json(ready / "split_manifest.json", manifest)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ["data_file_sha256", "split_ratio_histograms"]
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
