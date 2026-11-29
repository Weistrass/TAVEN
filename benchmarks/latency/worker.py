"""One method in one process; timing boundaries exclude load and image file I/O."""
import argparse
import functools
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

from benchmark import atomic_json, valid_result


def module_file(name, path, replacements=()):
    module = types.ModuleType(name)
    module.__file__ = str(path)
    source = Path(path).read_text()
    for old, new in replacements:
        if old not in source:
            raise ValueError('Upstream source changed: ' + old)
        source = source.replace(old, new)
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


def setup(config, method):
    import torch
    import transformers
    project = Path(config['project_root'])
    sources = Path(config['asset_root']) / 'sources'
    source = {'greedy': project / 'AGLA', 'agla': project / 'AGLA',
              'vcd': sources / 'VCD', 'vaf': sources / 'ClearSight/LLaVA',
              'vaf_greedy': sources / 'ClearSight/LLaVA',
              'taven': project / 'VisionFocus',
              'memvr': Path(config['env_root']) / 'memvr/src/llava'}[method]
    sys.path.insert(0, str(source))
    if method == 'vcd':
        # Official VCD vendors LLaVA under its LLaVA directory.
        sys.path.insert(0, str(source / 'experiments'))
    from llava.model.language_model import llava_llama
    if method == 'taven':
        from llava.model.language_model.taven.taven_llama import TavenLlamaModel
        from llava.model.llava_arch import LlavaMetaModel
        class ActiveTavenModel(LlavaMetaModel, TavenLlamaModel):
            config_class = llava_llama.LlavaConfig
        llava_llama.LlavaLlamaModel = ActiveTavenModel
    if method == 'memvr':
        sys.path.insert(0, str(project / 'MemVR'))
        import memvr
        transformers.models.llama.modeling_llama.LlamaMLP = memvr.LlamaMLP
    if method in ('vcd', 'agla'):
        path = (source / 'vcd_utils/vcd_sample.py' if method == 'vcd'
                else source / 'eval/sample.py')
        sample = module_file('native_contrastive_greedy', path, [
            ('torch.multinomial(cd_probs, num_samples=1).squeeze(1)', 'torch.argmax(cd_probs, dim=-1)'),
            ('torch.multinomial(probs, num_samples=1).squeeze(1)', 'torch.argmax(probs, dim=-1)')])
        transformers.generation.utils.GenerationMixin.sample = sample.sample
    from transformers import AutoTokenizer
    from llava.utils import disable_torch_init
    disable_torch_init()
    tokenizer = AutoTokenizer.from_pretrained(config['model'], use_fast=False, local_files_only=True)
    model_config = llava_llama.LlavaConfig.from_pretrained(config['model'])
    model = llava_llama.LlavaLlamaForCausalLM.from_pretrained(
        config['model'], config=model_config, torch_dtype=torch.float16,
        low_cpu_mem_usage=True, device_map={'': 0})
    tower = model.get_vision_tower()
    if not tower.is_loaded:
        tower.load_model()
    tower.to(device='cuda', dtype=torch.float16)
    model.eval()
    if method == 'memvr':
        memvr.apply_memvr_llama(model, 5, 16, .75, .12)
    if method == 'vaf':
        adapter = module_file('vaf_adapter', sources / 'ClearSight/visaug/inference/AttnAdapter.py')
        for index in range(9, 15):
            layer = model.model.layers[index]
            attention = adapter.AttnAdapter(layer.self_attn.config, 1.15, .9)
            attention.load_state_dict(layer.self_attn.state_dict())
            layer.self_attn = attention.half().cuda().eval()
    auxiliary = {}
    if method == 'agla':
        sys.path.insert(0, str(source / 'eval'))
        from lavis.models import load_model_and_preprocess
        from lavis.common.registry import registry
        registry.mapping['paths']['cache_root'] = str(Path(config['asset_root']) / 'cache/lavis')
        itm, visual, text = load_model_and_preprocess('blip_image_text_matching', 'large',
                                                      device='cuda', is_eval=True)
        auxiliary.update(itm=itm, visual=visual, text=text)
    if method == 'vcd':
        auxiliary['noise'] = module_file('vcd_noise', source / 'vcd_utils/vcd_add_noise.py').add_diffusion_noise
    metadata = dict(torch=torch.__version__, transformers=transformers.__version__,
                    cuda=torch.version.cuda, python=sys.version, source=str(source),
                    attention_classes=sorted({type(l.self_attn).__name__ for l in model.model.layers}),
                    gpu=torch.cuda.get_device_name(), model_class=type(model.model).__name__,
                    auxiliary_dtype='float32' if method == 'agla' else None,
                    preprocessing='official_crop' if method in ('greedy','vcd','agla','vaf','vaf_greedy') else 'official_process_images',
                    git_commit=subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip(),
                    gpu_state=subprocess.check_output(['nvidia-smi'], text=True))
    metadata['integration_notes'] = {
        'greedy': 'Unmodified AGLA-vendored LLaVA greedy baseline.',
        'vcd': 'Official sampler with multinomial replaced by argmax; independent branch caches retained; CPU FP32 diffusion noise before FP16 conversion.',
        'agla': 'Official sampler with multinomial replaced by argmax; upstream per-step copy of original cache retained; BLIP GradCAM auxiliary remains FP32.',
        'vaf': 'Official ClearSight AttnAdapter in layers 9 through 14; no attention code edits.',
        'vaf_greedy': 'ClearSight-vendored LLaVA baseline with the native attention unchanged.',
        'memvr': 'Official apply_memvr_llama plus environment-local LLaVA integration; original entropy and retracing calculations retained.',
        'taven': 'Select TavenLlamaModel explicitly because the checked-out entrypoint selects vanilla Llama; existing attention and vision code retained.',
    }[method]
    return model, tokenizer, tower.image_processor, auxiliary, metadata


class Timer:
    def __init__(self, model, enabled=True):
        import torch
        self.torch = torch
        self.enabled = enabled
        self.prefill = 0.
        self.vision = 0.
        self.prefill_calls = 0
        self.calls = 0
        self.first = None
        self.handles = []
        self.orig_encode = model.encode_images
        @functools.wraps(self.orig_encode)
        def encode(*args, **kwargs):
            if not enabled:
                return self.orig_encode(*args, **kwargs)
            torch.cuda.synchronize()
            t = time.perf_counter()
            result = self.orig_encode(*args, **kwargs)
            torch.cuda.synchronize()
            self.vision += time.perf_counter() - t
            return result
        model.encode_images = encode
        self.model = model
        self.active = False
        def pre(module, args, kwargs):
            self.calls += 1
            embeds = kwargs.get('inputs_embeds')
            ids = kwargs.get('input_ids', args[0] if args else None)
            value = embeds if embeds is not None else ids
            self.active = value is not None and value.shape[1] > 1
            if self.active:
                self.prefill_calls += 1
                if enabled:
                    torch.cuda.synchronize()
                    self.begin = time.perf_counter()
        def post(module, args, output):
            if self.active and enabled:
                torch.cuda.synchronize()
                self.prefill += time.perf_counter() - self.begin
        self.handles.append(model.model.register_forward_pre_hook(pre, with_kwargs=True))
        # End after the LM head, not merely after the decoder stack.
        self.handles.append(model.register_forward_hook(post))

    def criterion(self):
        from transformers import StoppingCriteria
        timer = self
        class FirstToken(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                if timer.first is None:
                    if timer.enabled:
                        timer.torch.cuda.synchronize()
                    timer.first = time.perf_counter()
                return False
        return FirstToken()

    def close(self):
        self.model.encode_images = self.orig_encode
        for handle in self.handles:
            handle.remove()


def generate(config, method, model, tokenizer, processor, aux, image, seed,
             timed=True, validate=False):
    import torch
    from transformers import StoppingCriteriaList, set_seed
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token
    set_seed(seed)
    timer = Timer(model, timed)
    counts = {'retracing': 0, 'active_attention': 0, 'cache_lengths': []}
    handles = []
    if validate:
        def mlp_pre(module, args):
            if getattr(module, 'adpt_sign', 0) == 1:
                counts['retracing'] += 1
        def attn_pre(module, args, kwargs):
            if method in ('vaf', 'taven_vaf') or kwargs.get('aug_decode', False):
                counts['active_attention'] += 1
        for i, layer in enumerate(model.model.layers):
            if method == 'memvr':
                handles.append(layer.mlp.register_forward_pre_hook(mlp_pre))
            if method in ('taven', 'vaf', 'taven_vaf') and i in range(9, 15):
                handles.append(layer.self_attn.register_forward_pre_hook(attn_pre, with_kwargs=True))
        def finite(module, args, output):
            if not torch.isfinite(output.logits).all().item():
                raise ValueError('Non-finite model logits')
            cache = output.past_key_values
            length = cache.get_seq_length() if hasattr(cache, 'get_seq_length') else cache[0][0].shape[-2]
            counts['cache_lengths'].append(int(length))
        handles.append(model.register_forward_hook(finite))
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        conv = conv_templates[config['conv_mode']].copy()
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + config['prompt'])
        conv.append_message(conv.roles[1], None)
        ids = tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX,
                                    return_tensors='pt').unsqueeze(0).cuda()
        if method in ('greedy', 'vcd', 'agla', 'vaf', 'vaf_greedy'):
            processed = processor.preprocess(image, return_tensors='pt')['pixel_values']
            pixels = processed.half().cuda()
        else:
            from llava.mm_utils import process_images
            pixels = process_images([image], processor, model.config).half().cuda()
        kwargs = dict(images=pixels, do_sample=False, max_new_tokens=config['max_new_tokens'],
                      use_cache=True, stopping_criteria=StoppingCriteriaList([timer.criterion()]),
                      pad_token_id=tokenizer.eos_token_id)
        if config.get('min_new_tokens') is not None:
            kwargs['min_new_tokens'] = config['min_new_tokens']
        if method in ('vcd', 'agla'):
            if method == 'vcd':
                contrastive = aux['noise'](processed[0], 500).unsqueeze(0).half().cuda()
            else:
                from augmentation import augmentation
                from torchvision import transforms
                itm = aux['itm']
                itm.zero_grad(set_to_none=True)
                visual = aux['visual']['eval'](image).unsqueeze(0).cuda()
                text = aux['text']['eval'](config['prompt'])
                tokenized = itm.tokenizer(text, padding='longest', truncation=True,
                                          return_tensors='pt').to('cuda')
                # GradCAM enables gradients internally; other preparation needs none.
                with torch.no_grad():
                    augmented = augmentation(visual, text, transforms.ToTensor()(image.resize((384,384))),
                                             itm, tokenized, image)
                contrastive = processor.preprocess(augmented, return_tensors='pt')['pixel_values'].half().cuda()
            p = config['parameters'][method]
            kwargs.update(images_cd=contrastive, cd_alpha=p['alpha'], cd_beta=p['beta'],
                          do_sample=True, temperature=1., top_p=1., top_k=0)
        if method == 'taven':
            kwargs.update(enh_para=.25, sup_para=.85, vision_weight=1.15, image_sizes=[image.size])
        with torch.inference_mode():
            output = model.generate(ids, **kwargs)
        torch.cuda.synchronize()
        end = time.perf_counter()
        # Native transformers versions differ: old LLaVA returns prompt+output,
        # 4.37 inputs_embeds generation adds BOS, 4.40 returns only new tokens.
        branches = 2 if method in ('vcd', 'agla') else 1
        generated_steps = timer.calls // branches
        assert output.shape[1] >= generated_steps
        prefix_tokens = output.shape[1] - generated_steps
        output_ids = output[0, prefix_tokens:].tolist()
        text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        total = time.perf_counter() - start
        first = timer.first or end
        decode = end - first
        n = len(output_ids)
        assert n > 0
        assert timer.prefill_calls == (2 if method in ('vcd','agla') else 1), timer.prefill_calls
        assert timer.calls == n * (2 if method in ('vcd','agla') else 1), (timer.calls, n)
        if validate and method in ('vaf', 'taven', 'taven_vaf'):
            assert counts['active_attention'] == n * 6, counts
        if validate:
            branches = 2 if method in ('vcd', 'agla') else 1
            lengths = counts['cache_lengths']
            assert lengths == [lengths[0] + i // branches for i in range(n * branches)], lengths
            if method == 'memvr':
                assert counts['retracing'] > 0, 'Validation image did not exercise MemVR retracing'
            if method in ('vaf', 'taven_vaf'):
                assert (ids[0] == IMAGE_TOKEN_INDEX).nonzero().item() == 35, 'VAF assumes system length 35'
        return dict(status='complete', tokens=n, output_ids=output_ids, text=text,
                    prefill_s=timer.prefill, vision_s=timer.vision, ttft_s=first-start,
                    decode_s=decode, total_s=total,
                    tps=(n-1)/decode if n > 1 and decode > 0 else None,
                    ended_eos=output_ids[-1] == tokenizer.eos_token_id,
                    prefill_calls=timer.prefill_calls, forward_calls=timer.calls,
                    returned_prefix_tokens=prefix_tokens,
                    validation_counts=counts, image_token_position=(ids[0] == IMAGE_TOKEN_INDEX).nonzero().item())
    finally:
        timer.close()
        for handle in handles:
            handle.remove()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--method', required=True)
    parser.add_argument('--round', type=int, required=True)
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    root = Path(args.config).parent
    import torch
    from PIL import Image
    torch.set_num_threads(4)
    model, tokenizer, processor, aux, metadata = setup(config, args.method)
    atomic_json(root / 'environments' / (args.method + '.json'), metadata)
    atomic_json(root / 'environments' / (args.method + '-packages.json'),
                subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines())
    # Load all inputs before any request timing, consistently excluding disk latency.
    images = [(s, Image.open(s['path']).convert('RGB')) for s in config['samples']]
    first_sample, first_image = images[0]
    if args.validate:
        a = generate(config, args.method, model, tokenizer, processor, aux, first_image, 42,
                     timed=False, validate=True)
        b = generate(config, args.method, model, tokenizer, processor, aux, first_image, 42,
                     timed=True, validate=True)
        assert a['output_ids'] == b['output_ids'], 'Timing changed output tokens'
        atomic_json(root / 'validation' / (args.method + '.json'),
                    {'identical_outputs': True, 'untimed': a, 'timed': b})
        print('VALIDATION_PASS', args.method,
              {k: v for k, v in b['validation_counts'].items() if k != 'cache_lengths'}, flush=True)
    for i in range(config['warmups']):
        generate(config, args.method, model, tokenizer, processor, aux, images[i % len(images)][1], 42+i)
    for index, (sample, image) in enumerate(images):
        path = root / 'records' / args.method / str(args.round) / (sample['id'] + '.json')
        if valid_result(path, config['fingerprint'], sample['id']):
            continue
        # Same perturbation seed across repeated timings of each sample.
        result = generate(config, args.method, model, tokenizer, processor, aux, image, 42+index)
        result.update(fingerprint=config['fingerprint'], sample_id=sample['id'], method=args.method,
                      round=args.round, seed=42+index, timestamp=time.time())
        assert result['prefill_s'] + result['vision_s'] <= result['ttft_s']
        atomic_json(path, result)
        print('COMPLETE', args.method, args.round, index+1, result['tokens'],
              round(result['total_s'], 3), flush=True)


if __name__ == '__main__':
    main()
