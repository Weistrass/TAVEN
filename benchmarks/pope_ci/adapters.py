"""Native method integrations, adapted from the existing latency worker.

All original image branches share CLIP mean padding and the same prompt. Only
method-specific augmentations differ. Each process loads exactly one method.
"""
from pathlib import Path
import sys
import types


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


def setup(runtime):
    import torch
    import transformers
    from transformers import AutoTokenizer
    method = runtime['method']
    source = Path(runtime['source_root'])
    code_root = {'vcd': source / 'experiments', 'vaf': source / 'LLaVA',
                 'memvr': Path(runtime['llava_root'])}.get(method, source)
    sys.path.insert(0, str(code_root))
    sys.path.insert(1, str(source))
    from llava.model.language_model import llava_llama
    if method == 'taven':
        from llava.model.language_model.taven.taven_llama import TavenLlamaModel
        from llava.model.llava_arch import LlavaMetaModel
        class ActiveTavenModel(LlavaMetaModel, TavenLlamaModel):
            config_class = llava_llama.LlavaConfig
        llava_llama.LlavaLlamaModel = ActiveTavenModel
    if method == 'memvr':
        import memvr
        transformers.models.llama.modeling_llama.LlamaMLP = memvr.LlamaMLP
    if method in ('vcd', 'agla'):
        sample_path = source / ('vcd_utils/vcd_sample.py' if method == 'vcd' else 'eval/sample.py')
        sample = module_file('pope_contrastive_greedy', sample_path, [
            ('torch.multinomial(cd_probs, num_samples=1).squeeze(1)', 'torch.argmax(cd_probs, dim=-1)'),
            ('torch.multinomial(probs, num_samples=1).squeeze(1)', 'torch.argmax(probs, dim=-1)')])
        transformers.generation.utils.GenerationMixin.sample = sample.sample
    from llava.utils import disable_torch_init
    disable_torch_init()
    model_path = runtime['protocol']['model']
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, local_files_only=True)
    config = llava_llama.LlavaConfig.from_pretrained(model_path)
    model = llava_llama.LlavaLlamaForCausalLM.from_pretrained(
        model_path, config=config, torch_dtype=torch.float16,
        low_cpu_mem_usage=True, device_map={'': 0})
    tower = model.get_vision_tower()
    if not tower.is_loaded:
        tower.load_model()
    tower.to(device='cuda', dtype=torch.float16)
    model.eval()
    p = runtime['method_config']['parameters']
    auxiliary = {}
    if method == 'memvr':
        memvr.apply_memvr_llama(model, p['start'], p['end'], p['threshold'], p['ratio'])
    if method == 'vaf':
        adapter = module_file('pope_vaf', source / 'visaug/inference/AttnAdapter.py')
        for index in p['layers']:
            layer = model.model.layers[index]
            attention = adapter.AttnAdapter(layer.self_attn.config, p['enhance'], p['suppress'])
            attention.load_state_dict(layer.self_attn.state_dict())
            layer.self_attn = attention.half().cuda().eval()
    if method == 'agla':
        sys.path.insert(0, str(source / 'eval'))
        from lavis.models import load_model_and_preprocess
        from lavis.common.registry import registry
        registry.mapping['paths']['cache_root'] = str(Path(runtime['asset_root']) / 'cache/lavis')
        itm, visual, text = load_model_and_preprocess('blip_image_text_matching', 'large', device='cuda', is_eval=True)
        auxiliary.update(itm=itm, visual=visual, text=text)
    if method == 'vcd':
        auxiliary['noise'] = module_file('pope_noise', source / 'vcd_utils/vcd_add_noise.py').add_diffusion_noise
    if method == 'ott':
        # Reuse the checked-out OTT implementation. Silence its per-layer debug
        # prints in memory, without changing its tensor computations or files.
        ott = module_file('pope_ott', source / 'pope_fast.py')
        ott.print = lambda *args, **kwargs: None
        args = types.SimpleNamespace(model='llava-1.5', crc=True, svc=True,
                                     crc_lambda=p['crc_lambda'], svc_ratio=p['svc_ratio'])
        # Some LLaVA releases omit config on LlamaMLP; injection needs it.
        for layer in model.model.layers:
            layer.mlp.config = model.config
        ott.inject_vision_adapter_to_mlp_once(args, model)
        from eval_data_loader import augment_image
        auxiliary.update(ott=ott, args=args, augment_image=augment_image)
    metadata = dict(torch=torch.__version__, transformers=transformers.__version__,
                    cuda=torch.version.cuda, python=sys.version, gpu=torch.cuda.get_device_name(),
                    model_class=type(model.model).__name__,
                    attention_classes=sorted({type(l.self_attn).__name__ for l in model.model.layers}),
                    mlp_classes=sorted({type(l.mlp).__name__ for l in model.model.layers}),
                    preprocessing=runtime['protocol']['preprocessing'],
                    parameters=p, source_root=str(source), llava_root=str(code_root),
                    adaptations=['shared prompt and padded image preprocessing',
                                 'argmax in native contrastive sampler' if method in ('vcd', 'agla') else 'native greedy',
                                 'OTT state reset before each question' if method == 'ott' else 'per-question seed'])
    return model, tokenizer, tower.image_processor, auxiliary, metadata


def preprocess(image, processor):
    from PIL import Image
    width, height = image.size
    size = max(width, height)
    padded = Image.new('RGB', (size, size), tuple(int(x * 255) for x in processor.image_mean))
    padded.paste(image, ((size - width) // 2, (size - height) // 2))
    return processor.preprocess(padded, return_tensors='pt')['pixel_values']


def generate(runtime, bundle, question, image, seed, validate=False):
    import torch
    from transformers import set_seed
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token
    model, tokenizer, processor, aux, metadata = bundle
    method = runtime['method']
    protocol = runtime['protocol']
    p = runtime['method_config']['parameters']
    set_seed(seed)
    conv = conv_templates[protocol['conv_mode']].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + question['text'])
    conv.append_message(conv.roles[1], None)
    ids = tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
    processed = preprocess(image, processor)
    pixels = processed.half().cuda()
    if method == 'vaf' and (ids[0] == IMAGE_TOKEN_INDEX).nonzero().item() != 35:
        raise ValueError('VAF assumes image token starts at position 35')
    kwargs = dict(images=pixels, do_sample=False, max_new_tokens=protocol['max_new_tokens'],
                  use_cache=True, num_beams=1, pad_token_id=tokenizer.eos_token_id)
    if method in ('vcd', 'agla'):
        if method == 'vcd':
            contrastive = aux['noise'](processed[0], p['noise_step']).unsqueeze(0).half().cuda()
        else:
            from augmentation import augmentation
            from torchvision import transforms
            itm = aux['itm']
            itm.zero_grad(set_to_none=True)
            visual = aux['visual']['eval'](image).unsqueeze(0).cuda()
            text = aux['text']['eval'](question['text'])
            tokenized = itm.tokenizer(text, padding='longest', truncation=True, return_tensors='pt').to('cuda')
            with torch.no_grad():
                augmented = augmentation(visual, text, transforms.ToTensor()(image.resize((384, 384))),
                                         itm, tokenized, image)
            contrastive = preprocess(augmented, processor).half().cuda()
        # Native samplers implement the method only through sample(). Their
        # multinomial calls have been replaced by argmax above.
        kwargs.update(images_cd=contrastive, cd_alpha=p['alpha'], cd_beta=p['beta'],
                      do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
    if method == 'taven':
        kwargs.update(enh_para=p['enh_para'], sup_para=p['sup_para'],
                      vision_weight=p['vision_weight'], image_sizes=[image.size])
    if method == 'ott':
        ott = aux['ott']
        # No previous question's steering/retracing state may enter CRC creation.
        ott.update_unimlp_crc_and_vision_token(model, None, None)
        with torch.inference_mode():
            vision = model.encode_images(pixels).squeeze(0).detach().cpu()
            aug_pixels = preprocess(aux['augment_image'](image), processor).half().cuda()
            aug_vision = model.encode_images(aug_pixels).squeeze(0).detach().cpu()
            inputs = dict(input_ids=ids, images=pixels)
            vector, _ = ott.obtain_crc_llava_extra(aux['args'], model, [[inputs, inputs]])
            ott.update_unimlp_crc_and_vision_token(model, torch.stack([vector], dim=1).cuda(),
                                                   torch.cat([vision, aug_vision], dim=0))
    counts = dict(forward=0, active_attention=0, retracing=0, crc=0)
    handles = []
    def forward(module, args, out):
        counts['forward'] += 1
        if validate and not torch.isfinite(out.logits).all().item():
            raise ValueError('Non-finite output logits')
    handles.append(model.register_forward_hook(forward))
    if validate:
        def attention(module, args, kwargs):
            if method == 'vaf' or (kwargs.get('aug_decode') and kwargs.get('with_image')):
                counts['active_attention'] += 1
        def mlp(module, args):
            counts['retracing'] += int(getattr(module, 'adpt_sign', 0) == 1)
            counts['crc'] += int(getattr(module, 'use_crc', 0) == 1 and getattr(module, 'crc', None) is not None)
        for i, layer in enumerate(model.model.layers):
            if method in ('taven', 'vaf') and i in range(9, 15):
                handles.append(layer.self_attn.register_forward_pre_hook(attention, with_kwargs=True))
            if method in ('memvr', 'ott'):
                handles.append(layer.mlp.register_forward_pre_hook(mlp))
    try:
        with torch.inference_mode():
            output = model.generate(ids, **kwargs)
        branches = 2 if method in ('vcd', 'agla') else 1
        if counts['forward'] % branches:
            raise ValueError('Unexpected contrastive forward count')
        n = counts['forward'] // branches
        if n < 1 or n > protocol['max_new_tokens'] or output.shape[1] < n:
            raise ValueError('Cannot identify generated token span')
        tokens = output[0, -n:].tolist()
        text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        if not text:
            raise ValueError('Empty generated answer')
        if validate:
            if method in ('taven', 'vaf') and counts['active_attention'] != n * 6:
                raise ValueError('Attention intervention did not run on all target layers: ' + str(counts))
            if method == 'ott' and (counts['crc'] == 0 or counts['retracing'] == 0):
                raise ValueError('OTT interventions did not run: ' + str(counts))
        return dict(text=text, output_ids=tokens, tokens=n, ended_eos=tokens[-1] == tokenizer.eos_token_id,
                    validation_counts=counts)
    finally:
        for handle in handles:
            handle.remove()
