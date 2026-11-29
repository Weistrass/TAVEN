"""Resumable, serial, native-environment LLaVA latency benchmark."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

METHODS = ['greedy', 'vcd', 'agla', 'vaf', 'memvr', 'taven']
PARAMETERS = {
    'greedy': {}, 'vcd': {'alpha': 1., 'beta': .2, 'noise_step': 500},
    'agla': {'alpha': 2., 'beta': .5, 'cache_semantics': 'upstream_shared_original'},
    'vaf': {'enhance': 1.15, 'suppress': .9, 'layers': list(range(9, 15))},
    'memvr': {'ratio': .12, 'threshold': .75, 'start': 5, 'end': 16},
    'taven': {'alpha': 1.15, 'beta': .85, 'gamma': .25},
}


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.%s' % os.getpid())
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def provenance(config):
    revisions = {}
    for source in config['source_revisions']:
        revisions[source] = {
            'commit': subprocess.check_output(['git', '-C', source, 'rev-parse', 'HEAD'], text=True).strip(),
            'tracked_diff_sha256': hashlib.sha256(subprocess.check_output(
                ['git', '-C', source, 'diff', 'HEAD', '--', '*.py'])).hexdigest()}
    packages = {}
    for name in ('agla', 'vcd', 'vaf', 'memvr', 'taven'):
        packages[name] = subprocess.check_output(
            [str(Path(config['env_root']) / name / 'bin/python'), '-m', 'pip', 'freeze'], text=True).splitlines()
    return {'sources': revisions, 'packages': packages}


def valid_result(path, fingerprint, sample_id=None):
    try:
        d = json.loads(Path(path).read_text())
        return (d['fingerprint'] == fingerprint and d['status'] == 'complete'
                and (sample_id is None or d['sample_id'] == sample_id)
                and d['tokens'] >= 1 and d['total_s'] > 0
                and all(math.isfinite(d[k]) and d[k] >= 0
                        for k in ('total_s', 'ttft_s', 'prefill_s', 'vision_s', 'decode_s'))
                and (d['tps'] is None if d['tokens'] < 2 else
                     isinstance(d['tps'], (int, float)) and math.isfinite(d['tps']) and d['tps'] > 0)
                and 0 < d['ttft_s'] <= d['total_s']
                and 0 < d['prefill_s'] <= d['ttft_s']
                and isinstance(d['output_ids'], list)
                and len(d['output_ids']) == d['tokens'])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def environment(config, method, gpu):
    env = os.environ.copy()
    cache = str(Path(config['asset_root']) / 'cache')
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
               HF_HOME=cache + '/huggingface', TORCH_HOME=cache + '/torch',
               XDG_CACHE_HOME=cache, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if method in ('greedy', 'vcd', 'agla', 'vaf'):
        base = Path(config['env_root']) / 'agla/lib/python3.9/site-packages'
        env['LD_LIBRARY_PATH'] = ':'.join(str(base / p) for p in (
            'torch/lib', 'nvidia/cusparse/lib', 'nvidia/cuda_runtime/lib'))
    return env


def summarize(root, config):
    rows = []
    for method in METHODS:
        samples = []
        undefined_tps = 0
        for item in config['samples']:
            paths = [root / 'records' / method / str(r) / (item['id'] + '.json')
                     for r in range(config['rounds'])]
            if all(valid_result(p, config['fingerprint'], item['id']) for p in paths):
                runs = [json.loads(p.read_text()) for p in paths]
                undefined_tps += sum(x['tps'] is None for x in runs)
                samples.append({k: statistics.mean(x[k] for x in runs if x[k] is not None)
                                if any(x[k] is not None for x in runs) else None
                                for k in ('prefill_s', 'ttft_s', 'vision_s', 'decode_s',
                                          'total_s', 'tps', 'tokens')})
        row = {'method': method, 'complete_samples': len(samples),
               'expected_samples': len(config['samples'])}
        for k in ('prefill_s', 'ttft_s', 'vision_s', 'decode_s', 'total_s', 'tps', 'tokens'):
            values = [x[k] for x in samples if x[k] is not None]
            row[k] = statistics.mean(values) if values else None
            row[k + '_std'] = statistics.stdev(values) if len(values) > 1 else None
        row['tps_valid_samples'] = sum(x['tps'] is not None for x in samples)
        row['undefined_tps_runs'] = undefined_tps
        rows.append(row)
    baseline = rows[0]
    for row in rows:
        for metric in ('total_s', 'decode_s'):
            row['relative_' + metric] = (row[metric] / baseline[metric]
                                        if baseline[metric] and row[metric] else None)
    atomic_json(root / 'summary.json', rows)
    with (root / 'summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['% Native software stacks; A800; prefill excludes vision encoding.',
             r'Method & Prefill (ms) & TPS & Total (s) & Relative total \\']
    for r in rows:
        if r['complete_samples'] == len(config['samples']) and r['tps'] is not None:
            lines.append('%s & %.2f & %.2f & %.3f & %.3f$\\times$ \\\\' % (
                r['method'], r['prefill_s'] * 1000, r['tps'], r['total_s'],
                r['relative_total_s']) if r['relative_total_s'] else '% ' + r['method'] + ': baseline pending')
    (root / 'table.tex').write_text('\n'.join(lines) + '\n')
    (root / 'protocol.tex').write_text(
        'All methods were re-evaluated on a single NVIDIA A800-SXM4-80GB GPU '
        'using their respective software stacks, FP16 LLaVA weights, batch size one, '
        'greedy token selection, and KV caching. We sampled %d COCO val2014 images '
        'with seed 42 and used the prompt ``Please describe the image in detail.'' '
        'Generation stopped at EOS or %d output tokens. Each method received %d warm-up '
        'requests and %d measurement rounds. Prefilling time includes the language-model '
        'decoder and output head for all required branches, excluding visual encoding. '
        'Decoding throughput is computed from tokens after the first token. Total response '
        'latency includes preprocessing, method-specific preparation, visual encoding, '
        'prefilling, decoding, and text conversion, but excludes model loading and disk I/O. '
        'Metrics are averaged over rounds per image and then over images. '
        'Results reflect both method and native implementation/software-stack differences. '
        'TAVEN uses the existing script coefficients 1.15, 0.85, and 0.25; '
        'the suppression coefficient differs from the manuscript configuration.\n' % (
            len(config['samples']), config['max_new_tokens'], config['warmups'], config['rounds']))
    print(json.dumps(rows, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('--asset-root', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--images', required=True)
    ap.add_argument('--project-root', default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument('--env-root', default=str(Path.home() / 'envs'))
    ap.add_argument('--samples', type=int, default=100)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--warmups', type=int, default=5)
    ap.add_argument('--max-new-tokens', type=int, default=512)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--summarize-only', action='store_true')
    args = ap.parse_args()
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    hardware = subprocess.check_output(['nvidia-smi', '--id=' + str(args.gpu),
        '--query-gpu=name,compute_cap,driver_version', '--format=csv,noheader'], text=True).strip()
    if (root / 'config.json').exists():
        config = json.loads((root / 'config.json').read_text())
        if not args.summarize_only:
            for key, value in [('rounds', args.rounds), ('warmups', args.warmups),
                               ('max_new_tokens', args.max_new_tokens), ('model', args.model)]:
                if config[key] != value:
                    raise ValueError('Existing configuration differs: ' + key)
            if len(config['samples']) != args.samples:
                raise ValueError('Existing sample count differs')
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in Path(__file__).parent.glob('*.py')}
            if config['code_hashes'] != hashes:
                raise ValueError('Benchmark code changed; use a new output directory')
            if config['provenance'] != provenance(config):
                raise ValueError('Source/environment changed; use a new output directory')
            if config['hardware'] != hardware:
                raise ValueError('GPU model/driver changed; use a new output directory')
    else:
        files = sorted(Path(args.images).glob('*.jpg'))
        chosen = random.Random(42).sample(files, args.samples)
        code_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in Path(__file__).parent.glob('*.py')}
        sources = [Path(args.project_root) / name for name in ('AGLA', 'MemVR', 'VisionFocus')]
        sources += [Path(args.asset_root) / 'sources' / name for name in ('VCD', 'ClearSight')]
        sources.append(Path(args.env_root) / 'memvr/src/llava')
        revisions = {str(p): subprocess.check_output(['git', '-C', str(p), 'rev-parse', 'HEAD'], text=True).strip()
                     for p in sources}
        config = dict(model=args.model, asset_root=args.asset_root,
                      project_root=args.project_root, env_root=args.env_root,
                      rounds=args.rounds, warmups=args.warmups, max_new_tokens=args.max_new_tokens,
                      prompt='Please describe the image in detail.', seed=42, parameters=PARAMETERS,
                      conv_mode='vicuna_v1', dtype='float16', batch_size=1,
                      hardware=hardware, cpu_threads=4,
                      code_hashes=code_hashes,
                      source_revisions=revisions,
                      model_revision='4481d270cc22fd5c4d1bb5df129622006ccd9234',
                      model_config_sha256=hashlib.sha256((Path(args.model)/'config.json').read_bytes()).hexdigest(),
                      samples=[{'id': p.stem, 'path': str(p), 'size': p.stat().st_size} for p in chosen])
        config['provenance'] = provenance(config)
        config['fingerprint'] = digest(config)
        atomic_json(root / 'config.json', config)
    if args.summarize_only:
        summarize(root, config)
        return
    worker = Path(__file__).with_name('worker.py')
    for r in range(config['rounds']):
        order = METHODS[r:] + METHODS[:r]
        for method in order:
            if method not in args.methods:
                continue
            paths = [root / 'records' / method / str(r) / (s['id'] + '.json') for s in config['samples']]
            count = sum(valid_result(p, config['fingerprint']) for p in paths)
            invalid = sum(p.exists() and not valid_result(p, config['fingerprint']) for p in paths)
            print('round=%s method=%s complete=%s skipped=%s invalid=%s remaining=%s' %
                  (r, method, count, count, invalid, len(paths)-count), flush=True)
            if count == len(paths):
                continue
            # Wait without allocating model memory if another compute job occupies this GPU.
            # Utilization is sampled over a trailing window and can remain nonzero
            # briefly after our preceding worker exits and releases all memory.
            for attempt in range(30):
                gpu_state = subprocess.check_output(['nvidia-smi', '--id=' + str(args.gpu),
                    '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
                memory, utilization = map(int, gpu_state.strip().split(','))
                if memory <= 1000 and utilization <= 5:
                    break
                time.sleep(2)
            else:
                raise RuntimeError('GPU is occupied; resume later: ' + gpu_state.strip())
            env_name = 'agla' if method == 'greedy' else method
            command = [str(Path(args.env_root) / env_name / 'bin/python'), str(worker),
                       '--config', str(root / 'config.json'), '--method', method, '--round', str(r)]
            if args.validate:
                command.append('--validate')
            log = root / 'logs' / ('%s-%s.log' % (method, r))
            log.parent.mkdir(exist_ok=True)
            with log.open('a') as f:
                subprocess.run(command, env=environment(config, method, args.gpu),
                               stdout=f, stderr=subprocess.STDOUT, check=True)
    summarize(root, config)


if __name__ == '__main__':
    main()
