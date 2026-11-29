"""CPU checks for result validation and image-first aggregation."""
import contextlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from benchmark import atomic_json, valid_result, summarize


class ResultsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ['LATENCY_TEST_TMP'])
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, tokens=4):
        return dict(status='complete', fingerprint='a', sample_id='image', tokens=tokens,
                    output_ids=[1]*tokens, prefill_s=.1, ttft_s=.2, vision_s=.05,
                    decode_s=.8, total_s=1., tps=(tokens-1)/.8 if tokens > 1 else None)

    def test_resume_rejects_corrupt_or_other_configuration(self):
        path = self.root / 'record.json'
        atomic_json(path, self.record())
        self.assertTrue(valid_result(path, 'a', 'image'))
        self.assertFalse(valid_result(path, 'b'))
        self.assertFalse(valid_result(path, 'a', 'other_image'))
        path.write_text('{')
        self.assertFalse(valid_result(path, 'a'))

    def test_nan_and_short_output(self):
        path = self.root / 'record.json'
        data = self.record()
        data['total_s'] = math.inf
        path.write_text(json.dumps(data))
        self.assertFalse(valid_result(path, 'a'))
        atomic_json(path, self.record(tokens=1))
        self.assertTrue(valid_result(path, 'a'))

    def test_average_tps_not_ratio_of_averages(self):
        cfg = {'fingerprint': 'a', 'samples': [{'id': 'image'}], 'rounds': 2,
               'max_new_tokens': 512, 'warmups': 5}
        for r, tps in enumerate([2., 8.]):
            data = self.record()
            data['tps'] = tps
            atomic_json(self.root / 'records/greedy' / str(r) / 'image.json', data)
        with contextlib.redirect_stdout(io.StringIO()):
            summarize(self.root, cfg)
        summary = json.loads((self.root/'summary.json').read_text())
        self.assertEqual(summary[0]['tps'], 5.)
        self.assertEqual(summary[0]['relative_total_s'], 1.)
        self.assertEqual(summary[1]['complete_samples'], 0)


if __name__ == '__main__':
    unittest.main()
