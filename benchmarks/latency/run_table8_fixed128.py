"""Build the six-method, two-image fixed-length result set for Table 8."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from benchmark import atomic_json, digest, environment, valid_result


METHODS = ("greedy", "vcd", "agla", "vaf", "memvr", "taven")
MISSING_METHODS = ("vcd", "agla", "memvr")
REUSED_METHODS = {
    "greedy": "taven_greedy",
    "vaf": "taven_vaf",
    "taven": "taven",
}
PARAMETERS = {
    "greedy": {},
    "vcd": {"alpha": 1.0, "beta": 0.2, "noise_step": 500},
    "agla": {"alpha": 2.0, "beta": 0.5, "cache_semantics": "upstream_shared_original"},
    "vaf": {"enhance": 1.15, "suppress": 0.9, "layers": list(range(9, 15))},
    "memvr": {"ratio": 0.12, "threshold": 0.75, "start": 5, "end": 16},
    "taven": {"alpha": 1.15, "beta": 0.85, "gamma": 0.25},
}
EXPECTED_SAMPLES = (
    "COCO_val2014_000000105156",
    "COCO_val2014_000000022861",
)


def code_hashes():
    paths = [Path(__file__), Path(__file__).with_name("worker.py"),
             Path(__file__).with_name("benchmark.py")]
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def build_config(args, root):
    source_root = Path(args.reused_results)
    source_config = json.loads((source_root / "config.json").read_text())
    samples = source_config["samples"]
    if tuple(sample["id"] for sample in samples) != EXPECTED_SAMPLES:
        raise ValueError("Unexpected source sample list")
    env_packages = {}
    for name in ("vcd", "agla", "memvr", "taven"):
        python = Path(args.env_root) / name / "bin/python"
        env_packages[name] = subprocess.check_output(
            [str(python), "-m", "pip", "freeze"], text=True
        ).splitlines()
    config = {
        "model": args.model,
        "asset_root": args.asset_root,
        "project_root": args.project_root,
        "env_root": args.env_root,
        "rounds": 3,
        "warmups": 5,
        "max_new_tokens": 128,
        "min_new_tokens": 128,
        "prompt": "Please describe the image in detail.",
        "seed": 42,
        "parameters": PARAMETERS,
        "conv_mode": "vicuna_v1",
        "dtype": "float16",
        "batch_size": 1,
        "use_cache": True,
        "hardware": subprocess.check_output(
            ["nvidia-smi", "--id=" + str(args.gpu),
             "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
        "samples": samples,
        "code_hashes": code_hashes(),
        "environment_packages": env_packages,
        "reused_results": {
            "path": str(source_root),
            "fingerprint": source_config["fingerprint"],
            "methods": REUSED_METHODS,
        },
        "aggregation": "mean rounds per image, then mean images",
        "tps_aggregation": "arithmetic mean of per-request TPS",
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
        "code_hashes": code_hashes(),
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError("Existing configuration differs: " + key)
    if tuple(sample["id"] for sample in config["samples"]) != EXPECTED_SAMPLES:
        raise ValueError("Existing sample list differs")


def result_path(root, method, round_index, sample_id):
    return root / "records" / method / str(round_index) / (sample_id + ".json")


def reuse_completed_records(root, config):
    source_root = Path(config["reused_results"]["path"])
    old_fingerprint = config["reused_results"]["fingerprint"]
    for method, source_method in REUSED_METHODS.items():
        for round_index in range(config["rounds"]):
            for sample in config["samples"]:
                source = result_path(source_root, source_method, round_index, sample["id"])
                if not valid_result(source, old_fingerprint, sample["id"]):
                    raise ValueError("Invalid reused record: " + str(source))
                destination = result_path(root, method, round_index, sample["id"])
                if valid_result(destination, config["fingerprint"], sample["id"]):
                    continue
                record = json.loads(source.read_text())
                record.update(
                    fingerprint=config["fingerprint"],
                    method=method,
                    reused_from={
                        "path": str(source),
                        "fingerprint": old_fingerprint,
                        "method": source_method,
                    },
                )
                atomic_json(destination, record)
        source_env = source_root / "environments" / (source_method + ".json")
        if source_env.exists():
            metadata = json.loads(source_env.read_text())
            metadata["reused_from"] = str(source_env)
            atomic_json(root / "environments" / (method + ".json"), metadata)
        source_validation = source_root / "validation" / (source_method + ".json")
        if source_validation.exists():
            validation = json.loads(source_validation.read_text())
            validation["reused_from"] = str(source_validation)
            atomic_json(root / "validation" / (method + ".json"), validation)


def run_missing(root, config, gpu):
    worker = Path(__file__).with_name("worker.py")
    orders = (
        ("vcd", "agla", "memvr"),
        ("agla", "memvr", "vcd"),
        ("memvr", "vcd", "agla"),
    )
    for round_index, order in enumerate(orders):
        for method in order:
            paths = [result_path(root, method, round_index, sample["id"])
                     for sample in config["samples"]]
            complete = sum(valid_result(path, config["fingerprint"]) for path in paths)
            invalid = sum(path.exists() and not valid_result(path, config["fingerprint"])
                          for path in paths)
            print(
                "round=%d method=%s complete=%d skipped=%d invalid=%d remaining=%d"
                % (round_index, method, complete, complete, invalid, len(paths) - complete),
                flush=True,
            )
            if complete == len(paths):
                continue
            for _ in range(30):
                state = subprocess.check_output(
                    ["nvidia-smi", "--id=" + str(gpu),
                     "--query-gpu=memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits"], text=True
                )
                memory, utilization = map(int, state.strip().split(","))
                if memory <= 1000 and utilization <= 5:
                    break
                time.sleep(2)
            else:
                raise RuntimeError("GPU is occupied: " + state.strip())
            python = Path(config["env_root"]) / method / "bin/python"
            command = [
                str(python), str(worker), "--config", str(root / "config.json"),
                "--method", method, "--round", str(round_index),
            ]
            if round_index == 0:
                command.append("--validate")
            log = root / "logs" / ("%s-%d.log" % (method, round_index))
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a") as handle:
                subprocess.run(
                    command,
                    env=environment(config, method, gpu),
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=True,
                )


def summarize(root, config):
    metrics = ("prefill_s", "ttft_s", "vision_s", "decode_s", "total_s", "tps", "tokens")
    rows = []
    for method in METHODS:
        sample_means = []
        for sample in config["samples"]:
            paths = [result_path(root, method, round_index, sample["id"])
                     for round_index in range(config["rounds"])]
            if not all(valid_result(path, config["fingerprint"], sample["id"])
                       for path in paths):
                continue
            records = [json.loads(path.read_text()) for path in paths]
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
    baseline = rows[0]
    for row in rows:
        row["relative_total_s"] = (
            row["total_s"] / baseline["total_s"]
            if row["total_s"] is not None and baseline["total_s"] is not None else None
        )
        row["relative_tps"] = (
            row["tps"] / baseline["tps"]
            if row["tps"] is not None and baseline["tps"] is not None else None
        )
    atomic_json(root / "summary.json", rows)
    with (root / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reused-results", required=True)
    parser.add_argument("--asset-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[3]))
    parser.add_argument("--env-root", default=str(Path.home() / "envs"))
    parser.add_argument("--gpu", type=int, default=0)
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
        config = build_config(args, root)
    reuse_completed_records(root, config)
    if not args.summarize_only:
        run_missing(root, config, args.gpu)
    summarize(root, config)


if __name__ == "__main__":
    main()
