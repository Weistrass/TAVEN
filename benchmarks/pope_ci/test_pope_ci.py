import unittest
from pathlib import Path
import json
import sys
import tempfile
from unittest import mock

import numpy as np

from bootstrap import arrange_by_image, calculate, classify_answer, interval, main
from common import METHODS, assigned, atomic_json


class ShardingTest(unittest.TestCase):
    def test_shards_are_disjoint_and_complete(self):
        for worker_count in (1, 3, 8, 16):
            assignments = [
                [position for position in range(37) if assigned(position, worker, worker_count)]
                for worker in range(worker_count)
            ]
            self.assertEqual(sorted(value for shard in assignments for value in shard), list(range(37)))
            self.assertEqual(sum(map(len, assignments)), len(set(value for shard in assignments for value in shard)))


class BootstrapTest(unittest.TestCase):
    def setUp(self):
        self.samples = []
        predictions = []
        for image_id in range(4):
            for category in ("random", "popular", "adversarial"):
                for question in range(2):
                    label = "yes" if (image_id + question) % 2 else "no"
                    self.samples.append(
                        {
                            "question_id": "%d-%s-%d" % (image_id, category, question),
                            "image": "image-%d.jpg" % image_id,
                            "category": category,
                            "label": label,
                        }
                    )
                    predictions.append(1 if label == "yes" else 0)
        _, self.labels, arranged = arrange_by_image(self.samples, {"a": predictions})
        self.predictions = arranged["a"]

    def test_identical_predictions_have_zero_difference(self):
        point_a, distribution_a = calculate(self.labels, self.predictions, 100, 42)
        point_b, distribution_b = calculate(self.labels, self.predictions, 100, 42)
        self.assertTrue(np.array_equal(point_a - point_b, np.zeros_like(point_a)))
        low, high = interval(distribution_a - distribution_b)
        self.assertTrue(np.array_equal(low, np.zeros_like(low)))
        self.assertTrue(np.array_equal(high, np.zeros_like(high)))

    def test_fixed_seed_is_reproducible_and_average_is_split_mean(self):
        modified = self.predictions.copy()
        modified[0, 0, 0] ^= 1
        point_a, distribution_a = calculate(self.labels, modified, 100, 7)
        point_b, distribution_b = calculate(self.labels, modified, 100, 7)
        self.assertTrue(np.array_equal(distribution_a, distribution_b))
        self.assertTrue(np.allclose(point_a[3], point_a[:3].mean(axis=0)))
        self.assertTrue(np.allclose(distribution_a[:, 3], distribution_a[:, :3].mean(axis=1)))

    def test_swapping_methods_negates_interval(self):
        modified = self.predictions.copy()
        modified[0, 0, 0] ^= 1
        _, distribution_a = calculate(self.labels, self.predictions, 100, 9)
        _, distribution_b = calculate(self.labels, modified, 100, 9)
        low_ab, high_ab = interval(distribution_a - distribution_b)
        low_ba, high_ba = interval(distribution_b - distribution_a)
        self.assertTrue(np.allclose(low_ab, -high_ba))
        self.assertTrue(np.allclose(high_ab, -low_ba))

    def test_answer_parser_matches_existing_pope_rule(self):
        self.assertEqual(classify_answer("No, there is not."), 0)
        self.assertEqual(classify_answer("There is no bus."), 0)
        self.assertEqual(classify_answer("Yes."), 1)

    def test_cli_writes_all_48_paired_comparisons(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {"fingerprint": "fixture", "samples": self.samples,
                      "parameters": {"taven": {"sup_para": 0.85}}}
            atomic_json(root / "config.json", config)
            for method_index, method in enumerate(METHODS):
                for sample_index, sample in enumerate(self.samples):
                    correct = sample["label"] == "yes"
                    if method != "taven" and (sample_index + method_index) % 7 == 0:
                        correct = not correct
                    atomic_json(
                        root / "records" / method / (sample["question_id"] + ".json"),
                        {
                            "status": "complete", "fingerprint": "fixture",
                            "question_id": sample["question_id"], "image": sample["image"],
                            "category": sample["category"], "label": sample["label"],
                            "text": "Yes" if correct else "No",
                        },
                    )
            output = root / "summary"
            arguments = ["bootstrap.py", "--input", str(root), "--output", str(output),
                         "--resamples", "20", "--allow-smoke"]
            with mock.patch.object(sys, "argv", arguments):
                main()
            result = json.loads((output / "results.json").read_text())
            self.assertEqual(len(result["differences"]), 48)
            self.assertEqual(len(result["scores"]), 56)
            for name in ("scores.csv", "differences.csv", "comparison_to_table2.csv",
                         "scores.tex", "differences.tex"):
                self.assertTrue((output / name).is_file())


if __name__ == "__main__":
    unittest.main()
