"""Paired Greedy/VAF latency benchmark in the TAVEN software stack."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from benchmark import atomic_json, digest, valid_result
from taven_vaf_adapter import TavenStackVafAttention
from worker import generate


METHODS = ("taven_greedy", "taven_vaf")
EXPECTED_SAMPLE_IDS = (
    "COCO_val2014_000000105156",
    "COCO_val2014_000000022861",
)


def source_state(path):
    return {
        "commit": subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip(),
        "tracked_diff_sha256": hashlib.sha256(
            subprocess.check_output(
                ["git", "-C", str(path), "diff", "HEAD", "--", "*.py"]
            )
        ).hexdigest(),
    }


def code_hashes():
    paths = [
        Path(__file__),
        Path(__file__).with_name("taven_vaf_adapter.py"),
        Path(__file__).with_name("worker.py"),
        Path(__file__).with_name("benchmark.py"),
    ]
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def make_config(args, root):
    reference = json.loads(Path(args.reference_config).read_text())
    samples = reference["samples"][:2]
    if tuple(sample["id"] for sample in samples) != EXPECTED_SAMPLE_IDS:
        raise ValueError("Reference sample order changed")
    source = Path(args.project_root) / "VisionFocus"
    environment_python = Path(args.env_root) / "taven/bin/python"
    config = {
        "model": args.model,
        "asset_root": args.asset_root,
        "project_root": args.project_root,
        "env_root": args.env_root,
        "rounds": 3,
        "warmups": 5,
        "max_new_tokens": 128,
        "min_new_tokens": 128,
        "fixed_output_length": True,
        "prompt": "Please describe the image in detail.",
        "seed": 42,
        "parameters": {
            "taven_greedy": {},
            "taven_vaf": {
                "enhance": 1.15,
                "suppress": 0.9,
                "layers": list(range(9, 15)),
            },
        },
        "conv_mode": "vicuna_v1",
        "dtype": "float16",
        "batch_size": 1,
        "attention_backend": "eager",
        "comparison": "paired_alternating_order_same_process_taven_stack",
        "hardware": subprocess.check_output(
            [
                "nvidia-smi",
                "--id=" + str(args.gpu),
                "--query-gpu=name,compute_cap,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        "source": source_state(source),
        "environment": subprocess.check_output(
            [str(environment_python), "-m", "pip", "freeze"], text=True
        ).splitlines(),
        "code_hashes": code_hashes(),
        "samples": samples,
        "reference_fingerprint": reference["fingerprint"],
    }
    config["fingerprint"] = digest(config)
    atomic_json(root / "config.json", config)
    return config


def check_config(config):
    expected = {
        "rounds": 3,
        "warmups": 5,
        "max_new_tokens": 128,
        "min_new_tokens": 128,
        "attention_backend": "eager",
        "code_hashes": code_hashes(),
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError("Existing configuration differs: " + key)
    if tuple(sample["id"] for sample in config["samples"]) != EXPECTED_SAMPLE_IDS:
        raise ValueError("Existing sample list differs")


def load_model(config, method):
    import torch
    import transformers

    source = Path(config["project_root"]) / "VisionFocus"
    sys.path.insert(0, str(source))
    from llava.model.language_model import llava_llama
    from llava.utils import disable_torch_init
    from transformers import AutoTokenizer

    disable_torch_init()
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"], use_fast=False, local_files_only=True
    )
    model_config = llava_llama.LlavaConfig.from_pretrained(config["model"])
    model_config._attn_implementation = "eager"
    model = llava_llama.LlavaLlamaForCausalLM.from_pretrained(
        config["model"],
        config=model_config,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map={"": 0},
        attn_implementation="eager",
    )
    tower = model.get_vision_tower()
    if not tower.is_loaded:
        tower.load_model()
    tower.to(device="cuda", dtype=torch.float16)
    model.eval()
    if method == "taven_vaf":
        for layer_index in range(9, 15):
            layer = model.model.layers[layer_index]
            attention = TavenStackVafAttention(
                layer.self_attn.config,
                layer_idx=layer_index,
                enhance=1.15,
                suppress=0.9,
            )
            attention.load_state_dict(layer.self_attn.state_dict())
            layer.self_attn = attention.half().cuda().eval()
    metadata = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "python": sys.version,
        "source": str(source),
        "git_commit": subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip(),
        "gpu": torch.cuda.get_device_name(),
        "model_class": type(model.model).__name__,
        "attention_classes": sorted(
            {type(layer.self_attn).__name__ for layer in model.model.layers}
        ),
        "attention_backend": model.config._attn_implementation,
        "preprocessing": "official_process_images",
        "integration_notes": (
            "TAVEN-vendored vanilla LLaVA with native eager attention."
            if method == "taven_greedy"
            else "VAF scaling only in layers 9-14, adapted to DynamicCache; no TAVEN SCA/SVE."
        ),
    }
    return model, tokenizer, tower.image_processor, {}, metadata


def result_path(root, method, round_index, sample_id):
    return root / "records" / method / str(round_index) / (sample_id + ".json")


def summarize(root, config):
    rows = []
    round_rows = []
    paired = {key: [] for key in ("prefill_s", "ttft_s", "total_s", "tps")}
    metrics = ("prefill_s", "ttft_s", "vision_s", "decode_s", "total_s", "tps", "tokens")
    for method in METHODS:
        sample_means = []
        for sample in config["samples"]:
            records = []
            for round_index in range(config["rounds"]):
                path = result_path(root, method, round_index, sample["id"])
                if valid_result(path, config["fingerprint"], sample["id"]):
                    records.append(json.loads(path.read_text()))
            if len(records) == config["rounds"]:
                sample_means.append(
                    {key: statistics.mean(record[key] for record in records) for key in metrics}
                )
        row = {
            "method": method,
            "complete_samples": len(sample_means),
            "expected_samples": len(config["samples"]),
        }
        for key in metrics:
            values = [sample[key] for sample in sample_means]
            row[key] = statistics.mean(values) if values else None
            row[key + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        rows.append(row)
        for round_index in range(config["rounds"]):
            records = []
            for sample in config["samples"]:
                path = result_path(root, method, round_index, sample["id"])
                if valid_result(path, config["fingerprint"], sample["id"]):
                    records.append(json.loads(path.read_text()))
            round_rows.append(
                {
                    "method": method,
                    "round": round_index,
                    "samples": len(records),
                    "tps": statistics.mean(item["tps"] for item in records) if records else None,
                    "total_s": statistics.mean(item["total_s"] for item in records) if records else None,
                }
            )
    for sample in config["samples"]:
        for round_index in range(config["rounds"]):
            paths = [result_path(root, method, round_index, sample["id"]) for method in METHODS]
            if all(valid_result(path, config["fingerprint"], sample["id"]) for path in paths):
                baseline, vaf = [json.loads(path.read_text()) for path in paths]
                for key in paired:
                    paired[key].append(vaf[key] - baseline[key])
    output = {
        "rows": rows,
        "rounds": round_rows,
        "paired_count": len(paired["tps"]),
        "vaf_minus_greedy": {
            key: {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values) if len(values) > 1 else None,
            }
            for key, values in paired.items()
            if values
        },
    }
    if all(row["complete_samples"] == len(config["samples"]) for row in rows):
        output["vaf_over_greedy_tps"] = rows[1]["tps"] / rows[0]["tps"]
        output["vaf_over_greedy_total"] = rows[1]["total_s"] / rows[0]["total_s"]
    atomic_json(root / "summary.json", output)
    with (root / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(output, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference-config", required=True)
    parser.add_argument("--asset-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[3]))
    parser.add_argument("--env-root", default=str(Path.home() / "envs"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config_path = root / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
        check_config(config)
    else:
        config = make_config(args, root)
    if args.summarize_only:
        summarize(root, config)
        return

    import torch
    from PIL import Image

    torch.set_num_threads(4)
    models = {}
    for method in METHODS:
        models[method] = load_model(config, method)
        atomic_json(root / "environments" / (method + ".json"), models[method][4])
    images = [
        (sample, Image.open(sample["path"]).convert("RGB"))
        for sample in config["samples"]
    ]
    if args.validate:
        for method in METHODS:
            model, tokenizer, processor, auxiliary, _ = models[method]
            untimed = generate(
                config, method, model, tokenizer, processor, auxiliary,
                images[0][1], 42, timed=False, validate=True
            )
            timed = generate(
                config, method, model, tokenizer, processor, auxiliary,
                images[0][1], 42, timed=True, validate=True
            )
            if untimed["output_ids"] != timed["output_ids"]:
                raise AssertionError("Timing changed output tokens for " + method)
            atomic_json(
                root / "validation" / (method + ".json"),
                {"identical_outputs": True, "untimed": untimed, "timed": timed},
            )

    for round_index in range(config["rounds"]):
        pending = sum(
            not valid_result(
                result_path(root, method, round_index, sample["id"]),
                config["fingerprint"], sample["id"]
            )
            for method in METHODS
            for sample in config["samples"]
        )
        print(
            "round=%d complete=%d skipped=%d invalid=0 remaining=%d"
            % (round_index, len(METHODS) * len(images) - pending,
               len(METHODS) * len(images) - pending, pending),
            flush=True,
        )
        for warmup in range(config["warmups"]):
            order = METHODS if (round_index + warmup) % 2 == 0 else METHODS[::-1]
            for method in order:
                model, tokenizer, processor, auxiliary, _ = models[method]
                generate(
                    config, method, model, tokenizer, processor, auxiliary,
                    images[warmup % len(images)][1], 42 + warmup
                )
        for sample_index, (sample, image) in enumerate(images):
            order = METHODS if (round_index + sample_index) % 2 == 0 else METHODS[::-1]
            for method in order:
                path = result_path(root, method, round_index, sample["id"])
                if valid_result(path, config["fingerprint"], sample["id"]):
                    continue
                model, tokenizer, processor, auxiliary, _ = models[method]
                result = generate(
                    config, method, model, tokenizer, processor, auxiliary,
                    image, 42 + sample_index
                )
                result.update(
                    fingerprint=config["fingerprint"],
                    sample_id=sample["id"],
                    method=method,
                    round=round_index,
                    seed=42 + sample_index,
                    pair_order=list(order),
                    timestamp=time.time(),
                )
                if result["tokens"] != 128:
                    raise AssertionError("Fixed-length generation failed")
                if result["prefill_s"] + result["vision_s"] > result["ttft_s"]:
                    raise AssertionError("Invalid phase timing")
                if not all(
                    math.isfinite(result[key])
                    for key in ("prefill_s", "ttft_s", "decode_s", "total_s", "tps")
                ):
                    raise AssertionError("Non-finite timing result")
                atomic_json(path, result)
                print(
                    "COMPLETE", round_index, sample["id"], method,
                    result["tokens"], round(result["tps"], 3), flush=True
                )
    summarize(root, config)


if __name__ == "__main__":
    main()
