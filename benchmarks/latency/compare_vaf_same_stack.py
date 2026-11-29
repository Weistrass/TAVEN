"""Paired Greedy/VAF benchmark in one ClearSight process and software stack."""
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
from worker import generate, setup


METHODS = ('vaf_greedy', 'vaf')


def source_state(path):
    return {
        'commit': subprocess.check_output(
            ['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip(),
        'tracked_diff_sha256': hashlib.sha256(subprocess.check_output(
            ['git', '-C', str(path), 'diff', 'HEAD', '--', '*.py'])).hexdigest(),
    }


def make_config(args, root):
    reference = json.loads(Path(args.reference_config).read_text())
    samples = reference['samples'][:args.samples]
    source = Path(args.asset_root) / 'sources/ClearSight'
    env_python = Path(args.env_root) / 'vaf/bin/python'
    scripts = [Path(__file__), Path(__file__).with_name('worker.py'),
               Path(__file__).with_name('benchmark.py')]
    config = {
        'model': args.model,
        'asset_root': args.asset_root,
        'project_root': args.project_root,
        'env_root': args.env_root,
        'rounds': args.rounds,
        'warmups': args.warmups,
        'max_new_tokens': args.tokens,
        'min_new_tokens': args.tokens,
        'fixed_output_length': True,
        'prompt': 'Please describe the image in detail.',
        'seed': 42,
        'parameters': {
            'vaf_greedy': {},
            'vaf': {'enhance': 1.15, 'suppress': .9, 'layers': list(range(9, 15))},
        },
        'conv_mode': 'vicuna_v1',
        'dtype': 'float16',
        'batch_size': 1,
        'hardware': subprocess.check_output([
            'nvidia-smi', '--id=' + str(args.gpu),
            '--query-gpu=name,compute_cap,driver_version', '--format=csv,noheader'],
            text=True).strip(),
        'comparison': 'paired_alternating_order_same_process_same_stack',
        'source': source_state(source),
        'environment': subprocess.check_output(
            [str(env_python), '-m', 'pip', 'freeze'], text=True).splitlines(),
        'code_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts},
        'samples': samples,
        'reference_fingerprint': reference['fingerprint'],
    }
    config['fingerprint'] = digest(config)
    atomic_json(root / 'config.json', config)
    return config


def check_config(args, root, config):
    expected = {
        'rounds': args.rounds,
        'warmups': args.warmups,
        'max_new_tokens': args.tokens,
        'min_new_tokens': args.tokens,
        'model': args.model,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError('Existing configuration differs: ' + key)
    if len(config['samples']) != args.samples:
        raise ValueError('Existing sample count differs')
    scripts = [Path(__file__), Path(__file__).with_name('worker.py'),
               Path(__file__).with_name('benchmark.py')]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts}
    if hashes != config['code_hashes']:
        raise ValueError('Benchmark code changed; use a new output directory')


def record_path(root, method, round_index, sample_id):
    return root / 'records' / method / str(round_index) / (sample_id + '.json')


def summarize(root, config):
    rows = []
    paired_deltas = {key: [] for key in ('prefill_s', 'ttft_s', 'decode_s', 'total_s', 'tps')}
    round_rows = []
    for method in METHODS:
        per_sample = []
        for sample in config['samples']:
            records = [json.loads(record_path(root, method, r, sample['id']).read_text())
                       for r in range(config['rounds'])
                       if valid_result(record_path(root, method, r, sample['id']),
                                       config['fingerprint'], sample['id'])]
            if len(records) == config['rounds']:
                per_sample.append({key: statistics.mean(x[key] for x in records)
                                   for key in ('prefill_s', 'ttft_s', 'vision_s', 'decode_s',
                                               'total_s', 'tps', 'tokens')})
        row = {'method': method, 'complete_samples': len(per_sample),
               'expected_samples': len(config['samples'])}
        for key in ('prefill_s', 'ttft_s', 'vision_s', 'decode_s', 'total_s', 'tps', 'tokens'):
            values = [x[key] for x in per_sample]
            row[key] = statistics.mean(values) if values else None
            row[key + '_std'] = statistics.stdev(values) if len(values) > 1 else None
        rows.append(row)
        for round_index in range(config['rounds']):
            records = [json.loads(record_path(root, method, round_index, s['id']).read_text())
                       for s in config['samples']
                       if valid_result(record_path(root, method, round_index, s['id']),
                                       config['fingerprint'], s['id'])]
            round_rows.append({'method': method, 'round': round_index,
                               'samples': len(records),
                               'tps': statistics.mean(x['tps'] for x in records) if records else None,
                               'total_s': statistics.mean(x['total_s'] for x in records) if records else None})
    for sample in config['samples']:
        for round_index in range(config['rounds']):
            paths = [record_path(root, m, round_index, sample['id']) for m in METHODS]
            if all(valid_result(p, config['fingerprint'], sample['id']) for p in paths):
                baseline, vaf = [json.loads(p.read_text()) for p in paths]
                for key in paired_deltas:
                    paired_deltas[key].append(vaf[key] - baseline[key])
    comparison = {
        'rows': rows,
        'rounds': round_rows,
        'paired_count': len(paired_deltas['tps']),
        'vaf_minus_greedy': {
            key: {'mean': statistics.mean(values),
                  'std': statistics.stdev(values) if len(values) > 1 else None}
            for key, values in paired_deltas.items() if values
        },
    }
    if all(row['complete_samples'] == len(config['samples']) for row in rows):
        comparison['vaf_over_greedy_tps'] = rows[1]['tps'] / rows[0]['tps']
        comparison['vaf_over_greedy_total'] = rows[1]['total_s'] / rows[0]['total_s']
    atomic_json(root / 'summary.json', comparison)
    with (root / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(comparison, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reference-config', required=True)
    parser.add_argument('--asset-root', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[3]))
    parser.add_argument('--env-root', default=str(Path.home() / 'envs'))
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--warmups', type=int, default=5)
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config_path = root / 'config.json'
    if config_path.exists():
        config = json.loads(config_path.read_text())
        check_config(args, root, config)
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
        models[method] = setup(config, method)
        atomic_json(root / 'environments' / (method + '.json'), models[method][4])
    images = [(s, Image.open(s['path']).convert('RGB')) for s in config['samples']]
    if args.validate:
        for method in METHODS:
            model, tokenizer, processor, aux, _ = models[method]
            untimed = generate(config, method, model, tokenizer, processor, aux,
                               images[0][1], 42, timed=False, validate=True)
            timed = generate(config, method, model, tokenizer, processor, aux,
                             images[0][1], 42, timed=True, validate=True)
            if untimed['output_ids'] != timed['output_ids']:
                raise AssertionError('Timing changed output tokens for ' + method)
            atomic_json(root / 'validation' / (method + '.json'),
                        {'identical_outputs': True, 'untimed': untimed, 'timed': timed})

    for round_index in range(config['rounds']):
        pending = sum(
            not valid_result(record_path(root, method, round_index, sample['id']),
                             config['fingerprint'], sample['id'])
            for method in METHODS for sample in config['samples'])
        print('round=%d complete=%d skipped=%d invalid=%d remaining=%d' % (
            round_index, len(METHODS) * len(config['samples']) - pending,
            len(METHODS) * len(config['samples']) - pending, 0, pending), flush=True)
        for warmup in range(config['warmups']):
            for method in (METHODS if (round_index + warmup) % 2 == 0 else METHODS[::-1]):
                model, tokenizer, processor, aux, _ = models[method]
                generate(config, method, model, tokenizer, processor, aux,
                         images[warmup % len(images)][1], 42 + warmup)
        for index, (sample, image) in enumerate(images):
            order = METHODS if (round_index + index) % 2 == 0 else METHODS[::-1]
            for method in order:
                path = record_path(root, method, round_index, sample['id'])
                if valid_result(path, config['fingerprint'], sample['id']):
                    continue
                model, tokenizer, processor, aux, _ = models[method]
                result = generate(config, method, model, tokenizer, processor, aux,
                                  image, 42 + index)
                result.update(fingerprint=config['fingerprint'], sample_id=sample['id'],
                              method=method, round=round_index, seed=42 + index,
                              pair_order=list(order), timestamp=time.time())
                if result['tokens'] != config['max_new_tokens']:
                    raise AssertionError('Fixed-length generation failed')
                if result['prefill_s'] + result['vision_s'] > result['ttft_s']:
                    raise AssertionError('Invalid phase timing')
                atomic_json(path, result)
                print('COMPLETE', round_index, index + 1, method,
                      result['tokens'], round(result['tps'], 3), flush=True)
    summarize(root, config)


if __name__ == '__main__':
    main()
