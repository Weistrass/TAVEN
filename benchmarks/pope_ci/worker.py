import argparse
import contextlib
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from common import assigned, atomic_json, record_path, valid_record


HERE = Path(__file__).resolve().parent


def pad_to_square(image, image_mean):
    from PIL import Image
    width, height = image.size
    side = max(width, height)
    background = tuple(int(channel * 255) for channel in image_mean)
    padded = Image.new("RGB", (side, side), background)
    padded.paste(image, ((side - width) // 2, (side - height) // 2))
    return padded


def load_latency_worker():
    path = HERE.parent / "latency" / "worker.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("pope_ci_latency_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StandardRunner:
    def __init__(self, config, method):
        self.config = config
        self.method = method
        self.backend = load_latency_worker()
        self.model, self.tokenizer, self.processor, self.auxiliary, self.metadata = self.backend.setup(
            config, method
        )
        if method == "taven":
            self.sve_mode = config.get("sve_logit_mode", "legacy")
            for layer in self.model.model.layers:
                layer.self_attn.sve_logit_mode = self.sve_mode
                layer.self_attn.sve_absolute_calls = {"prefill": 0, "decode": 0}
            self.metadata.update(sve_logit_mode=self.sve_mode,
                                 code_sha256=config.get("code_sha256", {}))

    def generate(self, sample, image, validate=False):
        if self.method == "taven":
            for layer in self.model.model.layers:
                layer.self_attn.sve_absolute_calls = {"prefill": 0, "decode": 0}
        local_config = dict(self.config)
        local_config["prompt"] = sample["question"]
        image = pad_to_square(image, self.processor.image_mean)
        result = self.backend.generate(
            local_config,
            self.method,
            self.model,
            self.tokenizer,
            self.processor,
            self.auxiliary,
            image,
            self.config["seed"] + sample["position"],
            timed=True,
            validate=validate,
        )
        if self.method == "taven":
            counts = {key: sum(layer.self_attn.sve_absolute_calls[key]
                               for layer in self.model.model.layers)
                      for key in ("prefill", "decode")}
            result["sve_logit_mode"] = self.sve_mode
            result["sve_absolute_calls"] = counts
            if validate:
                expected = ({"prefill": 6, "decode": 6 * (result["tokens"] - 1)}
                            if self.sve_mode == "absolute" else {"prefill": 0, "decode": 0})
                if counts != expected:
                    raise AssertionError(("SVE branch mismatch", counts, expected))
        return result


class OttRunner:
    def __init__(self, config):
        self.config = config
        ott_root = Path(config["project_root"]) / "OTT"
        sys.path.insert(0, str(ott_root))
        import myutils
        import model_loader
        import pope_fast
        from eval_data_loader import augment_image

        self.myutils = myutils
        self.pope_fast = pope_fast
        self.augment_image = augment_image
        loader = model_loader.ModelLoader.__new__(model_loader.ModelLoader)
        loader.model_name = "llava-1.5"
        loader.tokenizer, loader.vlm_model, loader.image_processor, loader.llm_model = (
            model_loader.load_llava_model(config["model"])
        )
        loader.vlm_model.eval()
        loader.vlm_model.tie_weights()
        self.loader = loader
        parameters = config["parameters"]["ott"]
        self.args = SimpleNamespace(
            model="llava-1.5",
            crc=True,
            svc=True,
            crc_lambda=parameters["crc_lambda"],
            svc_ratio=parameters["svc_ratio"],
            layers=None,
        )
        pope_fast.inject_vision_adapter_to_mlp_once(self.args, loader.vlm_model)
        import torch
        import transformers
        self.torch = torch
        self.metadata = {
            "source": str(ott_root),
            "git_commit": subprocess.check_output(
                ["git", "-C", str(ott_root), "rev-parse", "HEAD"], text=True
            ).strip(),
            "python": sys.version,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(),
            "model_class": type(loader.vlm_model).__name__,
            "integration_notes": "Official OTT POPE path adapted to per-sample atomic records.",
        }

    def _processor_batch(self, image):
        processed = self.loader.image_processor.preprocess(image, return_tensors="pt")
        return processed["pixel_values"].half().cuda()

    def generate(self, sample, image, validate=False):
        seed = self.config["seed"] + sample["position"]
        self.myutils.seed_everything(seed)
        image = pad_to_square(image, self.loader.image_processor.image_mean)
        raw_pixels = self._processor_batch(image)
        augmented_pixels = self._processor_batch(self.augment_image(image))
        start = time.perf_counter()
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), self.torch.inference_mode():
            from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
            from llava.conversation import conv_templates
            from llava.mm_utils import tokenizer_image_token
            vision = self.loader.vlm_model.encode_images(raw_pixels).squeeze(0).detach().cpu()
            augmented_vision = (
                self.loader.vlm_model.encode_images(augmented_pixels).squeeze(0).detach().cpu()
            )
            vision = self.torch.cat([vision, augmented_vision], dim=0)
            conversation = conv_templates[self.config["conv_mode"]].copy()
            conversation.append_message(
                conversation.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + sample["question"]
            )
            conversation.append_message(conversation.roles[1], None)
            input_ids = tokenizer_image_token(
                conversation.get_prompt(), self.loader.tokenizer, IMAGE_TOKEN_INDEX,
                return_tensors="pt",
            ).unsqueeze(0).cuda()
            kwargs = {"input_ids": input_ids, "images": raw_pixels}
            positive = self.loader.prepare_pos_prompt(self.args, kwargs)
            visual_vector, _ = self.pope_fast.obtain_crc_llava_extra(
                self.args, self.loader.llm_model, [[positive, positive]]
            )
            crc = self.torch.stack([visual_vector], dim=1).cuda()
            self.pope_fast.update_unimlp_crc_and_vision_token(
                self.loader.vlm_model, crc, vision
            )
            output = self.loader.llm_model.generate(
                do_sample=False,
                max_new_tokens=self.config["max_new_tokens"],
                use_cache=True,
                num_beams=1,
                output_attentions=False,
                output_hidden_states=True,
                repetition_penalty=1.0,
                return_dict=True,
                **kwargs,
            )
        self.torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        sequences = output.sequences if hasattr(output, "sequences") else output
        input_length = kwargs["input_ids"].shape[1]
        output_ids = sequences[0, input_length:].tolist()
        decoded = self.loader.tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        if validate:
            layers = self.pope_fast.get_layers(self.loader.vlm_model)
            if not all(type(layer.mlp).__name__ == "UnifiedMLP" for layer in layers):
                raise AssertionError("OTT UnifiedMLP injection is inactive")
        return {
            "status": "complete",
            "text": decoded,
            "output_ids": output_ids,
            "tokens": len(output_ids),
            "total_s": elapsed,
            "validation_counts": {"unified_mlp_layers": len(self.pope_fast.get_layers(self.loader.vlm_model))},
        }


def acquire_sample_lock(root, method, question_id):
    path = Path(root) / "locks" / method / (str(question_id) + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def main():
    parser = argparse.ArgumentParser(description="Run one resumable POPE inference shard.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--worker-index", type=int, required=True)
    parser.add_argument("--worker-count", type=int, required=True)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    root = Path(args.config).parent
    selected = [
        sample
        for sample in config["samples"]
        if assigned(sample["position"], args.worker_index, args.worker_count)
    ]
    complete = sum(
        valid_record(record_path(root, args.method, sample["question_id"]), config["fingerprint"], sample["question_id"])
        for sample in selected
    )
    print(
        "START method=%s worker=%d/%d assigned=%d complete=%d remaining=%d"
        % (args.method, args.worker_index, args.worker_count, len(selected), complete, len(selected) - complete),
        flush=True,
    )
    if complete == len(selected):
        return

    import torch
    from PIL import Image
    torch.set_num_threads(4)
    runner = OttRunner(config) if args.method == "ott" else StandardRunner(config, args.method)
    environment_path = root / "environments" / args.method / ("worker-%d.json" % args.worker_index)
    metadata = dict(runner.metadata)
    metadata.update(worker_index=args.worker_index, worker_count=args.worker_count)
    atomic_json(environment_path, metadata)
    packages_path = environment_path.with_name("worker-%d-packages.json" % args.worker_index)
    atomic_json(
        packages_path,
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
    )

    validation_pending = args.validate
    for local_position, sample in enumerate(selected, 1):
        destination = record_path(root, args.method, sample["question_id"])
        if valid_record(destination, config["fingerprint"], sample["question_id"]):
            continue
        lock = acquire_sample_lock(root, args.method, sample["question_id"])
        if lock is None:
            continue
        try:
            if valid_record(destination, config["fingerprint"], sample["question_id"]):
                continue
            if destination.exists():
                raise ValueError("Invalid existing record: " + str(destination))
            image = Image.open(sample["image_path"]).convert("RGB")
            result = runner.generate(sample, image, validate=validation_pending)
            result.update(
                fingerprint=config["fingerprint"],
                method=args.method,
                question_id=sample["question_id"],
                image=sample["image"],
                category=sample["category"],
                label=sample["label"],
                prompt=sample["question"],
                seed=config["seed"] + sample["position"],
                worker_index=args.worker_index,
                timestamp=time.time(),
            )
            atomic_json(destination, result)
            if validation_pending:
                atomic_json(root / "validation" / (args.method + ".json"), result)
                validation_pending = False
            print(
                "COMPLETE method=%s worker=%d sample=%d/%d question_id=%s"
                % (args.method, args.worker_index, local_position, len(selected), sample["question_id"]),
                flush=True,
            )
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()


if __name__ == "__main__":
    main()
