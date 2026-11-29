<h1 align="center">Mitigating hallucinations in Multimodal Large Language Models via Token-Aware Visual Enhancement</h1>

<p align="center">
  <strong>Wenwang Huang<sup>*</sup>, Keyu Chen<sup>*</sup>, Junjie Wang, Muhammad Rashid, Yulin Li, Rui Shao, Zhuotao Tian<sup>†</sup></strong><br>
  Harbin Institute of Technology, Shenzhen, China<br>
  <sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author
</p>

<p align="center">
  <strong>Pattern Recognition, Volume 183 (2027), Article 115143</strong> · Available online 18 October 2026
</p>

<p align="center">
  <a href="https://www.sciencedirect.com/science/article/abs/pii/S0031320326021060"><img src="https://img.shields.io/badge/Paper-ScienceDirect-orange?style=flat&labelColor=555" alt="Paper: ScienceDirect"></a>
  <a href="https://doi.org/10.1016/j.patcog.2026.115143"><img src="https://img.shields.io/badge/DOI-10.1016%2Fj.patcog.2026.115143-blue?style=flat&labelColor=555" alt="DOI: 10.1016/j.patcog.2026.115143"></a>
</p>

Official implementation of **Token-Aware Visual ENhancement (TAVEN)**, a training-free method for mitigating hallucinations in multimodal large language models. TAVEN enhances informative visual tokens during inference without additional model training.

## 🔖 Table of Contents

- [Highlights](#highlights)
- [Motivation](#motivation)
- [Method](#method)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Evaluation](#evaluation)
- [Acknowledgement](#acknowledgement)
- [Citation](#citation)

<a id="highlights"></a>

## ✨ Highlights

- **Token-aware enhancement:** distinguish informative visual tokens from tokens whose indiscriminate amplification can worsen hallucinations.
- **Complementary interventions:** Selective Visual Enhancement (SVE) strengthens global visual understanding, while Semantic Covariant Attention (SCA) improves local semantic understanding.
- **No additional training:** apply TAVEN to pretrained models during inference. This repository contains LLaVA and Qwen2.5-VL implementations and hallucination-evaluation entry points.

<a id="motivation"></a>

## 💡 Motivation

Not all visual tokens contribute equally to hallucination mitigation. The paper observes that the vision encoder concentrates attention on a subset of visual tokens, and that these highly attended tokens are especially useful. Enhancing all visual tokens uniformly can also amplify irrelevant information. TAVEN uses this distinction to guide decoding toward informative visual content.

<a id="method"></a>

## 🧩 Method

**SVE** assigns token-specific enhancement weights using visual attention and calibrates attention to system tokens. **SCA** complements this intervention by augmenting attention outputs with visual semantic information.

| Component                                              | Implementation                                                                                        |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| LLaVA visual-token ranking and enhancement weights     | [clip_encoder.py](llava/model/multimodal_encoder/clip_encoder.py)                                      |
| LLaVA SVE and SCA                                      | [taven_llama.py](llava/model/language_model/taven/taven_llama.py)                                      |
| Multimodal token boundaries and generation integration | [llava_arch.py](llava/model/llava_arch.py), [llava_llama.py](llava/model/language_model/llava_llama.py) |
| Qwen2.5-VL SVE and SCA                                 | [taven_qwen2_5_vl.py](qwen/taven_qwen2_5_vl.py)                                                        |
| Qwen visual weighting and model integration            | [utils.py](qwen/utils.py), [modeling_qwen2_5_vl.py](qwen/modeling_qwen2_5_vl.py)                        |

The current implementations apply decoder interventions at zero-based layers **9–14**. The evaluation entry points map parameters as follows:

| CLI parameter | Internal parameter | Role                                               |
| ------------- | ------------------ | -------------------------------------------------- |
| `--alpha`   | `vision_weight`  | Upper endpoint of visual-token enhancement weights |
| `--beta`    | `sup_para`       | System-token attention scaling                     |
| `--gamma`   | `enh_para`       | SCA contribution strength                          |

The legacy LLaVA POPE and Qwen POPE scripts use `(alpha, beta, gamma) = (1.15, 0.9, 0.25)`. The LLaVA CHAIR script and paired POPE benchmark use `(1.15, 0.85, 0.25)`. These are script-specific settings, not a single universal default.

<a id="installation"></a>

## ⚙️ Installation

Run commands from the repository root. Use separate environments for LLaVA and Qwen2.5-VL: their custom model implementations depend on different Transformers internals.

### LLaVA environment

The existing local TAVEN environment contains Python **3.10**, Transformers **4.37.2**, and tokenizers **0.15.2**. These versions were inspected from the environment; they are not a fresh-install or end-to-end validation. The [package manifest](pyproject.toml) instead pins tokenizers to **0.15.1**, leaves Torch and Transformers unpinned, and retains upstream serving dependencies. It is not a tested, minimal TAVEN environment lockfile.

In an already provisioned, compatible LLaVA environment, register this checkout without replacing its dependencies:

```bash
python -m pip install -e . --no-deps
```

This command does **not** install dependencies. A fresh environment also needs compatible CUDA/PyTorch, Transformers, image-processing and model-loading dependencies from the manifest. The upstream `train` extra is not required by TAVEN. No new dependency combination is claimed to be validated here.

### Qwen2.5-VL environment

Use a separate environment with CUDA/PyTorch, Transformers supporting Qwen2.5-VL and the private APIs imported by the vendored model files, `qwen-vl-utils`, FlashAttention 2, Accelerate, Pillow, tqdm and shortuuid. The Qwen entry points explicitly request `flash_attention_2`. The LLaVA Transformers 4.37.2 environment cannot be reused for this model. A verified Qwen environment lockfile is not included.

### Models and data

- **LLaVA example:** prepare `liuhaotian/llava-v1.5-7b` and its `openai/clip-vit-large-patch14-336` vision encoder. Keep `llava` in the local model-directory name because the loader dispatches by name. The current CLIP weighting path assumes 576 patch tokens; the example uses the 336-pixel encoder.
- **Qwen example:** the existing entry points load `Qwen/Qwen2.5-VL-7B-Instruct` and its processor by model ID. Prepare them in the Hugging Face cache.
- **Data:** prepare the benchmark images, questions and annotations separately. The legacy JSONL question files use `question_id`, `image` (relative to the image folder), and `text`; POPE scoring additionally needs `category` and matching label files.

Replace the `/share/...` example paths below with your shared-storage locations. For cached models, set `HF_HOME` to your prepared cache, for example `/share/models/huggingface`. Offline execution requires all model, tokenizer, processor and vision-encoder assets to be cached beforehand.

<a id="quickstart"></a>

## 🚀 Quickstart

### LLaVA inference

**Enable TAVEN before using the legacy evaluation entry points.** In [llava_llama.py](llava/model/language_model/llava_llama.py), the currently active declaration is:

```python
class LlavaLlamaModel(LlavaMetaModel, LlamaModel):
```

Replace that declaration with the existing TAVEN alternative, retaining the class body:

```python
class LlavaLlamaModel(LlavaMetaModel, TavenLlamaModel):
```

The import is already present. Passing `alpha`, `beta` and `gamma` alone does not activate the full method while the original `LlamaModel` inheritance is selected. This README update does not change that source-code selection.

After selecting TAVEN and preparing the environment, checkpoint and questions:

```bash
python -m llava.eval.model_vqa_loader \
  --model-path /share/models/llava-v1.5-7b \
  --question-file /share/datasets/pope/llava_pope_test_new.jsonl \
  --image-folder /share/datasets/coco/val2014 \
  --answers-file /share/outputs/taven/llava-pope.jsonl \
  --conv-mode vicuna_v1 \
  --temperature 0 --max_new_tokens 128 \
  --alpha 1.15 --beta 0.9 --gamma 0.25
```

This uses the legacy POPE parameter setting and the loader's 128-token default, not the separate paired-bootstrap protocol. Legacy evaluation scripts open the answer file in write mode; use a new output path to preserve previous predictions.

### Qwen2.5-VL inference

[qwen_model_loader_vqa.py](qwen/qwen_model_loader_vqa.py) imports the custom model and installs the visual/generation patches directly; it does not require the LLaVA class switch.

```bash
export HF_HOME=/share/models/huggingface
python qwen/qwen_model_loader_vqa.py \
  --question-file /share/datasets/pope/llava_pope_test_new.jsonl \
  --image-folder /share/datasets/coco/val2014 \
  --answers-file /share/outputs/taven/qwen-pope.jsonl \
  --alpha 1.15 --beta 0.9 --gamma 0.25
```

This entry point uses greedy generation with at most 256 new tokens. Although it declares `--model-path`, the model and processor are both loaded from the hard-coded ID `Qwen/Qwen2.5-VL-7B-Instruct`; that argument does not override their location. Using a local checkpoint directly requires updating both `from_pretrained` calls in the entry point. The answer file is also overwritten on rerun.

<a id="evaluation"></a>

## 📊 Evaluation

### POPE scoring

Use the question file corresponding to the predictions, and an annotation directory containing the matching dataset's `*_pope_{random,popular,adversarial}.json` label files. Preserve the question/answer ordering within each category, since the legacy scorer compares category-filtered answers to labels in file order.

```bash
python llava/eval/eval_pope.py \
  --annotation-dir /share/datasets/pope/coco \
  --question-file /share/datasets/pope/llava_pope_test_new.jsonl \
  --result-file /share/outputs/taven/llava-pope.jsonl
```

For Qwen predictions, substitute `/share/outputs/taven/qwen-pope.jsonl` as the result file.

| Evaluation                                | Existing entry points                   |
| ----------------------------------------- | --------------------------------------- |
| LLaVA POPE, AMBER, MME, MM-Vet, ScienceQA | [scripts/v1_5/eval](scripts/v1_5/eval)   |
| CHAIR generation and scoring              | [CHAIR-eval](CHAIR-eval)                 |
| Qwen POPE, AMBER, CHAIR, MME, MM-Vet      | [qwen/scripts](qwen/scripts)             |
| Paired POPE confidence intervals          | [benchmarks/pope_ci](benchmarks/pope_ci) |
| Inference-latency comparisons             | [benchmarks/latency](benchmarks/latency) |

The original shell and Slurm launchers contain author-specific interpreter, dataset and checkpoint paths. Adapt those paths before use; they are experiment templates rather than portable launch commands. Upstream training scripts under `llava/train` and `scripts` are retained infrastructure, not a TAVEN training pipeline.

### Current paired-POPE benchmark

The current `benchmarks/pope_ci/worker.py` delegates TAVEN loading to `benchmarks/latency/worker.py`, which replaces the model class at runtime. This path activates TAVEN without the manual LLaVA class switch. Its source lookup expects this checkout to be named `VisionFocus` under the project root, and its environment lookup expects `ENV_ROOT/taven/bin/python`. Other methods require their separate source checkouts and environments.

Inspect the actual interfaces before adapting the experiment:

```bash
python benchmarks/pope_ci/launch.py --help
python benchmarks/pope_ci/bootstrap.py --help
```

The current launcher accepts `--model`, `--images`, `--questions`, `--asset-root`, `--env-root`, `--output`, `--gpus`, `--num-nodes`, `--node-rank`, `--limit`, `--validate`, and `--dry-run`. Its question loader also requires `label` (`yes`/`no`) and `category`. `--dry-run` validates inputs and writes the configuration manifest, but does not launch inference. `--limit` limits questions, not image clusters, and is not equivalent to a statistically valid smoke dataset.

The benchmark defaults to `--sve-logit-mode legacy`; `absolute` selects an additional SVE-logit variant in the current working tree. Record the variant and use a separate output directory when changing the experiment configuration. New benchmark results must not be presented as reproductions of published point estimates without validating the full protocol.

The following appendix preserves the previous local experiment notes verbatim. **Some instructions describe a different implementation state:** the current launcher does not accept `--preflight-only`, `--smoke-images`, `--python`, `--project-root`, `--source-root`, or `--llava-root`; the current bootstrap option is `--resamples`, not `--n-resamples`. Current worker logs are under `OUTPUT/logs/METHOD/nodeN-gpuG.log`. GPU IDs are passed directly to each worker's `CUDA_VISIBLE_DEVICES`; do not assume they are remapped through the parent's visible-device list. Consult the current code and `--help` rather than treating the archived commands or output-layout descriptions as current guarantees.

<details>
<summary>Archived POPE paired-confidence-interval protocol and experiment notes</summary>

## POPE paired confidence intervals (LLaVA-1.5-7B)

Run from this repository. Each command uses eight visible GPUs on **one separate
machine**; do not start these seven commands on the same eight GPUs together.
All machines must share the same `/share/...` model, images, caches and output
directory, with POSIX file locking supported. The scripts default to existing
environments under `~/envs` and sources used by `benchmarks/latency`.

```bash
# One command per machine; default output is shared across all seven methods.
bash benchmarks/pope_ci/run_8gpu.sh --method greedy
bash benchmarks/pope_ci/run_8gpu.sh --method vcd
bash benchmarks/pope_ci/run_8gpu.sh --method agla
bash benchmarks/pope_ci/run_8gpu.sh --method vaf
bash benchmarks/pope_ci/run_8gpu.sh --method memvr
bash benchmarks/pope_ci/run_8gpu.sh --method ott
bash benchmarks/pope_ci/run_8gpu.sh --method taven
```

TAVEN defaults: `vision_weight=1.15`, `sup_para=0.85`, `enh_para=0.25`, layer
indices 9–14. All methods use the same square-padded original images and
`vicuna_v1` questions, FP16, greedy token selection, and at most 512 new tokens.
VCD/AGLA use their native contrastive samplers with multinomial selection replaced
by argmax. OTT reuses the local `pope_fast.py` implementation and resets its state
between questions. These evaluation adaptations are recorded; the new scores
and intervals must not be attached to old manuscript point estimates.

For two machines cooperating on **one method**, run the corresponding command
on each machine. Nodes in one topology must expose the same number of GPUs.

```bash
# Machine 0
bash benchmarks/pope_ci/run_8gpu.sh --method agla --num-nodes 2 --node-rank 0
# Machine 1
bash benchmarks/pope_ci/run_8gpu.sh --method agla --num-nodes 2 --node-rank 1
```

`CUDA_VISIBLE_DEVICES` is honored; otherwise GPUs 0–7 are used. `--gpus 2,3`
selects physical IDs from that visible set. Rerunning skips valid completed IDs;
GPU/node counts can change after stopping the previous topology. Workers fail
the launcher on error; inspect `OUTPUT/runs/METHOD/HOST-PID-TIME/rank*.log`.
Sample locks and atomic writes prevent duplicate records. A changed configuration,
source or environment requires a new output directory.

Use `--preflight-only` to check inputs and freeze the run manifest before loading
a model. Override machine-specific defaults with `--env-root`, `--python`,
`--project-root`, `--source-root`, `--llava-root` (MemVR), `--asset-root`,
`--model`, `--images`, `--questions`, and `--output`; see `--help`.
Native environments must already contain their method dependencies. The shared
asset cache must contain CLIP and, for AGLA, the BLIP/BERT resources used by the
existing latency evaluation. No automatic downloads or environment installs occur.

```bash
# Small real inference check: a separate directory, 18 questions per image.
bash benchmarks/pope_ci/run_8gpu.sh --method taven --gpus 0 --smoke-images 1 \
  --output /share/m2v_intern/huangwenwang03/benchmarks/pope_ci_smoke

# CPU statistics (NumPy required), once selected methods are complete.
~/envs/taven/bin/python benchmarks/pope_ci/bootstrap.py
# Or evaluate a completed pair before other methods finish:
~/envs/taven/bin/python benchmarks/pope_ci/bootstrap.py --methods taven greedy

# CPU regression tests.
~/envs/taven/bin/python -m unittest discover -s benchmarks/pope_ci -v
```

Bootstrap defaults to `--n-resamples 1000 --seed 42`. It jointly resamples 500
image clusters across methods and all three settings, recalculates Acc/F1 and
their macro averages, and reports TAVEN-minus-baseline differences in percentage
points. Outputs under `OUTPUT/statistics/METHOD-LIST/` are `results.json`,
`scores.csv`, `differences.csv`, `scores.tex`, and `differences.tex`. CSV scores
include the old Table 2 scores and their differences from the new experiment.
LaTeX tables require `graphicx` for `\resizebox`.

The 95% percentile intervals are pointwise, without multiplicity correction, and
describe test-image sampling uncertainty conditional on fixed inference seeds.
Smoke statistics require `--allow-smoke` and are explicitly marked unsuitable
for publication. Missing, duplicate or incompatible predictions are rejected.
ResDec/FADE and other model families are excluded. Branch checks and deterministic
repeat checks are saved under `runs/`; they do not alone establish full agreement
with the original baseline papers.

</details>

<a id="acknowledgement"></a>

## 🙏 Acknowledgement

This project builds on [LLaVA](https://github.com/haotian-liu/LLaVA), [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), and [Hugging Face Transformers](https://github.com/huggingface/transformers). We thank their authors and the benchmark maintainers for their open-source contributions. Upstream copyright notices are retained; see [LICENSE](LICENSE) for the repository license. Pretrained models and datasets retain their respective licenses.

<a id="citation"></a>

## 📝 Citation

If you find TAVEN useful in your research, please cite:

```bibtex
@article{huang2026mitigating,
  title={Mitigating hallucinations in Multimodal Large Language Models via Token-Aware Visual Enhancement},
  author={Huang, Wenwang and Chen, Keyu and Wang, Junjie and Rashid, Muhammad and Li, Yulin and Shao, Rui and Tian, Zhuotao},
  journal={Pattern Recognition},
  pages={115143},
  year={2026},
  publisher={Elsevier}
}
```
