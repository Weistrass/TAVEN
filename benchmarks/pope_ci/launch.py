import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from common import (
    ENVIRONMENTS,
    METHODS,
    PARAMETERS,
    atomic_json,
    file_sha256,
    fingerprint,
    load_questions,
    record_path,
    valid_record,
)


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DEFAULT_OUTPUT = "/share/m2v_intern/huangwenwang03/benchmarks/pope_ci_llava15"
DEFAULT_MODEL = "/share/m2v_intern/huangwenwang03/models/llava-v1.5-7b"
DEFAULT_IMAGES = "/share/m2v_intern/huangwenwang03/datasets/val2014/val2014"
DEFAULT_QUESTIONS = PROJECT_ROOT / "playground/data/eval/pope/llava_pope_test_new.jsonl"
DEFAULT_ASSET_ROOT = "/share/m2v_intern/huangwenwang03/benchmarks/llava15_latency"
DEFAULT_ENV_ROOT = PROJECT_ROOT.parent.parent / "envs"


def parse_gpus(value):
    gpus = [item.strip() for item in value.split(",") if item.strip()]
    if not gpus or len(gpus) != len(set(gpus)):
        raise argparse.ArgumentTypeError("--gpus must contain unique comma-separated GPU ids")
    return gpus


def build_config(args):
    question_path = Path(args.questions).resolve()
    model_path = Path(args.model).resolve()
    image_folder = Path(args.images).resolve()
    for path in (question_path, model_path, image_folder, Path(args.asset_root), Path(args.env_root)):
        if not path.exists():
            raise FileNotFoundError(str(path))
    samples = load_questions(question_path, image_folder, args.limit)
    stable = {
        "schema_version": 1,
        "sve_logit_mode": args.sve_logit_mode,
        "model": str(model_path),
        "image_folder": str(image_folder),
        "question_file": str(question_path),
        "question_sha256": file_sha256(question_path),
        "sample_count": len(samples),
        "samples": samples,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "conv_mode": "vicuna_v1",
        "preprocessing": "shared CLIP-mean square padding",
        "dtype": "float16",
        "batch_size": 1,
        "parameters": PARAMETERS,
        "project_root": str(PROJECT_ROOT.parent),
        "asset_root": str(Path(args.asset_root).resolve()),
        "env_root": str(Path(args.env_root).resolve()),
        "code_sha256": {
            str(path.relative_to(PROJECT_ROOT)): file_sha256(path)
            for path in (
                HERE / "launch.py", HERE / "common.py", HERE / "worker.py",
                HERE.parent / "latency/worker.py",
                PROJECT_ROOT / "llava/model/language_model/taven/taven_llama.py",
                PROJECT_ROOT / "llava/model/language_model/llava_llama.py",
                PROJECT_ROOT / "llava/model/multimodal_encoder/clip_encoder.py",
                PROJECT_ROOT / "llava/model/llava_arch.py",
            )
        },
    }
    stable["fingerprint"] = fingerprint(stable)
    return stable


def initialize_config(root, config):
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".config.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config_path = root / "config.json"
        if config_path.exists():
            existing = json.loads(config_path.read_text())
            if existing.get("fingerprint") != config["fingerprint"]:
                raise ValueError(
                    "Output directory contains a different experiment configuration: "
                    + str(config_path)
                )
        else:
            atomic_json(config_path, config)
    return root / "config.json"


def main():
    parser = argparse.ArgumentParser(description="Launch one POPE method across local GPUs.")
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--sve-logit-mode", choices=("legacy", "absolute"), default="legacy")
    parser.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2,3,4,5,6,7"))
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--images", default=DEFAULT_IMAGES)
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--asset-root", default=DEFAULT_ASSET_ROOT)
    parser.add_argument("--env-root", default=str(DEFAULT_ENV_ROOT))
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.sve_logit_mode == "absolute" and args.method != "taven":
        parser.error("--sve-logit-mode absolute is only supported for taven")
    if args.num_nodes < 1 or not 0 <= args.node_rank < args.num_nodes:
        parser.error("--node-rank must be in [0, --num-nodes)")

    root = Path(args.output).resolve()
    config_path = initialize_config(root, build_config(args))
    worker_count = args.num_nodes * len(args.gpus)
    env_name = ENVIRONMENTS[args.method]
    python = Path(args.env_root) / env_name / "bin/python"
    if not python.is_file():
        raise FileNotFoundError(str(python))
    processes = []
    for local_index, gpu in enumerate(args.gpus):
        worker_index = args.node_rank * len(args.gpus) + local_index
        command = [
            str(python),
            str(HERE / "worker.py"),
            "--config", str(config_path),
            "--method", args.method,
            "--worker-index", str(worker_index),
            "--worker-count", str(worker_count),
        ]
        if args.validate and worker_index == 0:
            command.append("--validate")
        log_path = root / "logs" / args.method / ("node%d-gpu%s.log" % (args.node_rank, gpu))
        print("GPU", gpu, "worker", "%d/%d" % (worker_index, worker_count), "log", log_path)
        if args.dry_run:
            print(" ".join(command))
            continue
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = log_path.open("a")
        environment = os.environ.copy()
        environment.update(
            CUDA_VISIBLE_DEVICES=gpu,
            PYTHONDONTWRITEBYTECODE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="4",
            HF_HOME=str(Path(args.asset_root) / "cache/huggingface"),
            TORCH_HOME=str(Path(args.asset_root) / "cache/torch"),
            XDG_CACHE_HOME=str(Path(args.asset_root) / "cache"),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        if args.method in ("greedy", "vcd", "agla", "vaf"):
            library_root = Path(args.env_root) / "agla/lib/python3.9/site-packages"
            libraries = [
                library_root / "torch/lib",
                library_root / "nvidia/cusparse/lib",
                library_root / "nvidia/cuda_runtime/lib",
            ]
            previous = environment.get("LD_LIBRARY_PATH")
            environment["LD_LIBRARY_PATH"] = ":".join(
                [str(path) for path in libraries] + ([previous] if previous else [])
            )
        processes.append((subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT), log))
    failures = []
    for process, log in processes:
        return_code = process.wait()
        log.close()
        if return_code:
            failures.append(return_code)
    if failures:
        raise SystemExit("%d worker(s) failed; inspect %s" % (len(failures), root / "logs" / args.method))
    config = json.loads(config_path.read_text())
    completed = sum(
        valid_record(
            record_path(root, args.method, sample["question_id"]),
            config["fingerprint"],
            sample["question_id"],
        )
        for sample in config["samples"]
    )
    print("STATUS method=%s complete=%d expected=%d" % (args.method, completed, len(config["samples"])))


if __name__ == "__main__":
    main()
