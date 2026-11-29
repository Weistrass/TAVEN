import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from transformers import LlamaConfig
from transformers.cache_utils import DynamicCache
from llava.model.language_model.taven.taven_llama import TavenLlamaAttention
from common import atomic_json, fingerprint
from compare_sve import check_compatible, read_config, read_predictions, main as compare_main


class AttentionTest(unittest.TestCase):
    def run_attention(self, mode, decode=False, positive=False):
        model = TavenLlamaAttention(LlamaConfig(hidden_size=8, intermediate_size=16,
                    num_attention_heads=2, num_key_value_heads=2), layer_idx=0).eval()
        model.sve_logit_mode = mode
        model.sve_absolute_calls = {"prefill": 0, "decode": 0}
        length = 1 if decode else 6
        raw = torch.tensor([-2., 0., 2., -4., 3., 1.]).repeat(1, 2, length, 1)
        if positive:
            raw = raw.abs()
        mask = torch.zeros(1, 1, length, 6)
        if not decode:
            mask.masked_fill_(torch.ones(length, 6, dtype=torch.bool).triu(1), float("-inf"))
        mask[..., 2] = torch.finfo(torch.float32).min  # padded visual key
        cache = None
        if decode:
            cache = DynamicCache()
            cache.update(torch.zeros(1, 2, 5, 4), torch.zeros(1, 2, 5, 4), 0)
        matmul = torch.matmul
        softmax = torch.nn.functional.softmax
        seen = []
        first = [True]

        def product(a, b):
            if first[0]:
                first[0] = False
                return raw.clone() * 2  # forward divides by sqrt(head_dim)
            return matmul(a, b)

        def capture(value, *args, **kwargs):
            seen.append(value.clone())
            return softmax(value, *args, **kwargs)

        with torch.inference_mode(), mock.patch("torch.matmul", side_effect=product), \
                mock.patch("torch.nn.functional.softmax", side_effect=capture):
            result = model(torch.zeros(1, length, 8), attention_mask=mask,
                           position_ids=torch.arange(6-length, 6).unsqueeze(0),
                           past_key_value=cache, aug_decode=True, image_token_split=[1, 3],
                           enh_weights=torch.tensor([[1.15, 1.1, 1.0]]),
                           sup_para=.85, enh_para=0, output_attentions=True)
        self.assertTrue(torch.isfinite(result[0]).all())
        self.assertTrue(torch.isfinite(result[1]).all())
        self.assertTrue((result[1][..., 2] == 0).all())
        if not decode:
            self.assertTrue((result[1].triu(1) == 0).all())
        return raw, mask, seen[0], model.sve_absolute_calls

    def test_absolute_direction_scope_and_masks(self):
        for decode in (False, True):
            raw, mask, logits, counts = self.run_attention("absolute", decode)
            expected = raw.clone()
            rows = slice(None) if decode else slice(4, None)
            expected[:, :, rows, 1:4] += torch.tensor([.15, .1, 0.]) * raw[:, :, rows, 1:4].abs()
            expected[:, :, rows, :1] -= .15 * raw[:, :, rows, :1].abs()
            torch.testing.assert_close(logits, expected + mask)
            self.assertEqual(counts, {"prefill": int(not decode), "decode": int(decode)})

    def test_legacy_and_positive_equivalence(self):
        for decode in (False, True):
            raw, mask, logits, counts = self.run_attention("legacy", decode)
            expected = raw + mask
            rows = slice(None) if decode else slice(4, None)
            expected[:, :, rows, 1:4] *= torch.tensor([1.15, 1.1, 1.])
            expected[:, :, rows, :1] *= .85
            torch.testing.assert_close(logits, expected)
            self.assertEqual(counts, {"prefill": 0, "decode": 0})
            _, mask, old, _ = self.run_attention("legacy", decode, positive=True)
            _, _, new, _ = self.run_attention("absolute", decode, positive=True)
            visible = (mask == 0).expand_as(old)
            torch.testing.assert_close(old[visible], new[visible])


class ComparisonInputTest(unittest.TestCase):
    def setUp(self):
        self.samples = [{"question_id": str(i), "question": "Question?", "position": i,
                         "image": "a.jpg", "category": "random", "label": "yes"}
                        for i in range(2)]
        self.config = {"samples": self.samples, "sample_count": 2, "seed": 42}
        self.config["fingerprint"] = fingerprint(self.config)

    def test_config_alignment_and_rejections(self):
        after = copy.deepcopy(self.config)
        after.update(sve_logit_mode="absolute", code_sha256={"new": "hash"})
        after["samples"].reverse()
        check_compatible(self.config, after)
        after["seed"] = 43
        with self.assertRaisesRegex(ValueError, "seed"):
            check_compatible(self.config, after)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_json(root / "config.json", self.config)
            read_config(root, "legacy")
            broken = copy.deepcopy(self.config)
            broken["samples"].append(broken["samples"][0])
            broken["fingerprint"] = fingerprint({k: v for k, v in broken.items() if k != "fingerprint"})
            atomic_json(root / "config.json", broken)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_config(root, "legacy")

    def test_records_order_missing_duplicates_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for sample in reversed(self.samples):
                row = dict(sample, status="complete", method="taven", text="Yes",
                           prompt=sample["question"], seed=42+sample["position"],
                           fingerprint=self.config["fingerprint"])
                path = root / "records/taven" / (sample["question_id"] + ".json")
                atomic_json(path, row)
                paths.append(path)
            self.assertEqual(read_predictions(root, self.config, self.samples, 2), [1, 1])
            extra = paths[0].with_name("extra.json")
            extra.write_text(paths[0].read_text())
            with self.assertRaises(ValueError):
                read_predictions(root, self.config, self.samples, 2)
            extra.unlink()
            row = json.loads(paths[0].read_text())
            row["label"] = "no"
            atomic_json(paths[0], row)
            with self.assertRaisesRegex(ValueError, "metadata"):
                read_predictions(root, self.config, self.samples, 2)
            paths[0].unlink()
            with self.assertRaisesRegex(ValueError, "exactly"):
                read_predictions(root, self.config, self.samples, 2)

    def test_formal_comparison_outputs_and_incomplete_rejection(self):
        samples = []
        for image in range(500):
            for category in ("random", "popular", "adversarial"):
                for question in range(6):
                    samples.append(dict(question_id=str(len(samples)), image=str(image),
                                        category=category, label="yes" if question % 2 else "no"))
        config = dict(self.config, samples=samples, sample_count=9000,
                      parameters={"taven": {"sup_para": .85}})
        after = dict(config, sve_logit_mode="absolute")
        with tempfile.TemporaryDirectory() as tmp:
            arguments = ["compare_sve.py", "--output", tmp, "--resamples", "20"]
            def predictions(root, configuration, ordered, workers):
                return [int(row["label"] == "yes") for row in ordered]
            with mock.patch.object(sys, "argv", arguments), \
                    mock.patch("compare_sve.read_config", side_effect=[config, after]), \
                    mock.patch("compare_sve.read_predictions", side_effect=predictions), \
                    mock.patch("builtins.print"):
                compare_main()
            result = json.loads((Path(tmp) / "comparison.json").read_text())
            self.assertEqual(len(result["results"]), 4)
            for row in result["results"]:
                for metric in ("accuracy", "f1"):
                    for suffix in ("difference", "ci_low", "ci_high"):
                        self.assertEqual(row[metric + "_" + suffix], 0)
            for name in ("comparison.csv", "comparison.json", "comparison.tex"):
                self.assertTrue((Path(tmp) / name).is_file())
            with mock.patch.object(sys, "argv", arguments), \
                    mock.patch("compare_sve.read_config", side_effect=[self.config, self.config]):
                with self.assertRaisesRegex(ValueError, "9000"):
                    compare_main()


if __name__ == "__main__":
    unittest.main()
