# SightSeek-VL

Cold-Start Agentic SFT · Multi-Turn Fatal-Aware GRPO · Visual Tool Use

## 📑 Table of Contents

- [📖 Introduction](#-introduction)
- [🗺️ Overview](#%EF%B8%8F-overview)
- [🍭 Method Overview](#-method-overview)
- [📊 Main Results](#-main-results)
- [🔎 Case Study](#-case-study)
- [📁 Repository Layout](#-repository-layout)
- [🛠️ Prerequisites](#%EF%B8%8F-prerequisites)
- [🏋️ Agentic SFT](#%EF%B8%8F-agentic-sft)
- [🚀 Agentic RL](#-agentic-rl)
- [📊 Inference & Evaluation · SightSeek-VL](#-inference--evaluation--sightseek-vl)
- [🚧 TODO](#-todo)
- [🙌 Acknowledgements](#-acknowledgements)
- [Sources and License](#sources-and-license)

---

## 📖 Introduction

**SightSeek-VL** documents an 8B recipe for training multimodal deep-research agents with agentic reinforcement learning. The agent inspects the image, crops or enhances regions of interest, issues web and image searches, and visits the retrieved pages before writing an answer grounded in the gathered evidence.

The upstream recipe includes three components:

- **Data.** A curation pipeline built on top of the Wikipedia hyperlink graph synthesizes image-grounded multi-hop VQA. *Fuzzy entity rewriting* and *source-anchored visual grounding* are used to suppress shortcut solutions in which a single retrieval step is sufficient. The pipeline yields two open datasets: **SearchVL-SFT-36k** for supervised fine-tuning and **SearchVL-RL-8k** for reinforcement learning.
- **Tools.** A unified visual and retrieval tool environment (`crop`, `layout_parsing`, `text_search`, `image_search`, `web_search`, `visit`, `perspective_correct`, `super_resolution`, `sharpen`, `python_interpreter`) is shared across SFT data generation, RL rollout, and inference. This allows the agent both to recover from imperfect visual inputs and to acquire external knowledge through a consistent interface.
- **Algorithm.** A multi-turn **fatal-aware GRPO** algorithm explicitly handles cascading tool failures during long rollouts. Tokens that follow a fatal step are masked out of the policy gradient, while *one-sided advantage clamping* preserves the credit assigned to valid pre-failure reasoning rather than penalizing the entire trajectory.

---

## 🗺️ Overview

SightSeek-VL's documented workflow covers supervised fine-tuning, reinforcement learning, and evaluation for the 8B model.

| Component | Path | Description |
|-----------|------|-------------|
| **SFT Training** | [`SFT/`](SFT/) | Agentic cold-start with LLaMA-Factory + Ray + ZeRO-3 (full-parameter fine-tune of LLM + ViT + projector) |
| **RL Training** | [`RL/`](RL/) | Asynchronous agentic RLOO/GRPO on top of SFT, built on rLLM + verl + Megatron-LM + sglang |
| **Inference & Evaluation** | [SightSeek-VL inference](opensearch_vl/) | `run_infer.py --model 8b` rollout and GPT-4o judging for BrowseComp-VL, HLE and VDR-Bench |
| **Checkpoint** | [Upstream 8B checkpoint](https://huggingface.co/OpenSearch-VL/OpenSearch-VL-8B) | Released 8B checkpoint |
| **Datasets** | [Upstream dataset collection](https://huggingface.co/OpenSearch-VL) | SearchVL-SFT-36k (cold-start) and SearchVL-RL-8k (RL) |

### Workflow at a Glance

```
   ┌────────────────┐     ┌────────────────┐     ┌────────────────────┐
   │ Qwen3-VL-8B    │ ─── │ Agentic SFT    │ ─── │ Async Agentic RL   │ ───▶ SightSeek-VL workflow
   │ (HF weights)   │     │ (SFT/)         │     │ (RL/)              │
   └────────────────┘     └────────────────┘     └────────────────────┘
                                │                         │
                                ▼                         ▼
                        SearchVL-SFT-36k          SearchVL-RL-8k
                        7-domain tool-use         Vision-DeepResearch-QA
                        cold-start trajectories   (RLOO / GRPO + fatal-aware)
```

### Tool Environment

SightSeek-VL uses a heterogeneous tool set $\mathcal{T} = \mathcal{T}_v \cup \mathcal{T}_r$ shared by SFT, RL, and inference:

| Category | Tools | Purpose |
|---|---|---|
| **Retrieval** ($\mathcal{T}_r$) | `text_search`, `image_search`, `web_search`, `visit` | Acquire external textual / visual evidence and visit pages |
| **Image Enhancement** ($\mathcal{T}_v$) | `sharpen`, `super_resolution`, `perspective_correct` | Repair blurry, low-resolution, or skewed inputs before retrieval |
| **Attention & Parsing** ($\mathcal{T}_v$) | `crop`, `layout_parsing` (OCR) | Localize regions of interest and decode fine-grained content |
| **Computation** | `python_interpreter` | Numerical / programmatic computation on retrieved evidence |

### Quick Links

- **Get started** → [Prerequisites](#-prerequisites)
- **Train your own SFT model** → [Agentic SFT](#%EF%B8%8F-agentic-sft)
- **Run agentic RL** → [Agentic RL](#-agentic-rl)
- **Inference & benchmark** → [Inference & Evaluation](#-inference--evaluation--sightseek-vl)

---

## 🍭 Method Overview

**Data Curation Pipeline.**
Starting from the English Wikipedia hyperlink graph, we sample multi-hop entity paths and convert them into multi-hop VQA instances by (a) extracting canonical question–answer pairs along the path, (b) rewriting each intermediate entity into a fuzzy descriptor while certifying answer invariance and uniqueness, and (c) anchoring the question on a representative image of the **source** node — *not* the answer node — so that single-hop image lookup shortcuts are eliminated. The pipeline finishes with staged tool-demanding filtering and an enhancement subset (random degradations paired with the corresponding restoration tools) before synthesizing multi-turn expert trajectories with answer- and process-level rejection sampling.

**RL Training Pipeline.**
Starting from the SFT-initialized checkpoint, we sample a group of multi-turn trajectories against the real environment $\mathcal{E}$. Each trajectory is scored by a composite reward combining final-task accuracy ($r_{\text{acc}}$), process-level search-query quality ($r_{\text{query}}$), and a multiplicative format gate ($r_{\text{fmt}}$). To preserve valid reasoning when a trajectory eventually triggers cascading tool failures, we apply **fatal-aware token masking** to truncate the sequence at the fatal step $f_i$ and **one-sided advantage clamping** ($\hat{A}_i = \max(\widetilde{r}_i, 0)$ for fatal trajectories) during policy optimization, preventing the suppression of viable early reasoning.

![rl_pipeline](./images/rl_pipeline.png)



---

## 📊 Main Results

The upstream 8B checkpoint was evaluated on seven multimodal benchmarks using Pass@1 with a GPT-4o judge.


**Highlights.**
The upstream paper reports an average score **3.9 points higher** than SenseNova-MARS-8B.

**Fatal-aware GRPO ablation.**
In the upstream 8B ablation, the average score rises from 64.6 with SFT to 67.6 with vanilla GRPO. The Vision-DeepResearch hard-masking baseline reaches 67.7, fatal masking reaches 69.1, and adding one-sided advantage clamping reaches **71.8**.

<div align="center">
  <img src="./images/turn_acc_combined.png" width="65%" alt="turn_acc_combined">
</div>

Fatal-aware GRPO sustains a **higher number of tool-use turns *and* a higher batch accuracy** than vanilla GRPO and the Hard-Mask baseline — encouraging productive exploration rather than prematurely suppressing difficult rollouts.

---

## 🔎 Case Study

The upstream case study asks **“In what year did this bridge open?”** The agent uses visual inspection and retrieval to ground its answer.

<div align="center">
  <img src="./images/case_study.png" width="88%" alt="Upstream visual search case study">
</div>

**Tool-use flow.**
1. **Visual inspection** — The agent identifies the roadside sign as the most useful visual clue.
2. **Crop** — It zooms into the sign to obtain a cleaner local view.
3. **Image search** — The cropped region helps identify the structure as the **Kessock Bridge**.
4. **Text search / verification** — A targeted search verifies the official opening year as **1982**.

The agent combines visual inspection, image retrieval, and textual evidence to identify the bridge and verify its opening year.

---

## 📁 Repository Layout

```
SightSeek-VL/
├── SFT/                           # agentic supervised fine-tuning (LLaMA-Factory fork)
│   ├── examples/agentic_full/      # includes the 8B training YAML
│   ├── examples/deepspeed/        # ZeRO-2 / ZeRO-3 configs
│   ├── data/dataset_info.json     # 7 agentic-SFT datasets (relative paths)
│   ├── src/llamafactory/          # LLaMA-Factory source (trainer, data loader, CLI)
│   └── README.md                  # SFT-specific instructions
│
├── RL/                            # reinforcement learning on the SFT checkpoint
│   ├── rllm/                      # rLLM + verl + vision_deepresearch_async_workflow/
│   ├── Megatron-LM/               # Megatron backend
│   ├── mbridge/                   # HF ↔ Megatron parallelism bridge
│   └── README.md                  # RL-specific instructions
│
└── README.md                      # (this file)
```

See the [SightSeek-VL inference directory](opensearch_vl/) for rollout and evaluation scripts.

---

## 🛠️ Prerequisites

| Component   | Minimum                                                       |
| ----------- | ------------------------------------------------------------- |
| Python      | 3.10+                                                         |
| CUDA        | 12.1+ (12.4 recommended)                                      |
| PyTorch     | ≥ 2.4 with CUDA support                                       |
| GPU         | ≥ 1× H100 / H800 / A100-80GB for 8B inference |
| NCCL / RDMA | InfiniBand / RoCE recommended for multi-node; see `RL/rllm/.env.example` |

The three components share most of their Python dependencies (PyTorch, `transformers`, `transformer_engine`, `flash-attn`, `deepspeed`, `ray`, `qwen-vl-utils`, `sglang`) — we recommend installing each sub-project into its **own virtual environment**.

### External API keys

Set the variables needed by the tools and evaluation runs you use.

| Variable | Used by | Purpose |
| --- | --- | --- |
| `API_GATEWAY_HOST` / `API_GATEWAY_USER` / `API_GATEWAY_KEY` | RL | Optional HMAC-secured gateway that proxies Serper + Jina behind one credential (set on RL workers). |
| `API_HOST` / `API_USER` / `API_KEY` | SightSeek-VL inference | Inference credentials for the same gateway. |
| `SERPER_API_KEY` | RL, SightSeek-VL inference | [Serper.dev](https://serper.dev) text and image search when no gateway is configured. |
| `JINA_API_KEY` | RL, SightSeek-VL inference | [Jina AI](https://jina.ai) reader for page visits and content extraction. |
| `QWEN_API_BASE` / `QWEN_MODEL_NAME` | SightSeek-VL inference | OpenAI-compatible endpoint and served model name for search summarization. |
| `LAYOUT_PARSING_API_URL` / `LAYOUT_PARSING_TOKEN` | RL, SightSeek-VL inference | PP-StructureV3-compatible OCR and layout endpoint. |
| `JUDGE_API_BASE_URL` / `JUDGE_APP_ID` / `JUDGE_APP_KEY` / `JUDGE_MODEL_MARKER` | SightSeek-VL evaluation | OpenAI-compatible GPT-4o judge used by `eval_with_gpt4o.py`. |
| `QWEN3VL_8B_PATH` | SightSeek-VL inference | Path to the local 8B checkpoint. Override it with `--checkpoint`. |
| `FVQA_IMAGE_DIR` | SightSeek-VL inference | Optional fallback directory for images whose benchmark URL is unreachable. |
| `WANDB_API_KEY` | SFT, RL | W&B logging. |

Copy the [RL environment template](RL/rllm/.env.example) or the [SightSeek-VL inference and evaluation template](opensearch_vl/.env.example) and fill in the settings for your run.

---

## 🏋️ Agentic SFT

Cold-starts the base VLM on **7 tool-use datasets** (FVQA, Palace, WebQA, LiveVQA, WikiArt, Wiki-zh, Wiki-en — together forming **SearchVL-SFT-36k**, with an average of 6.3 tool-invocation turns per trajectory). We perform a **full-parameter fine-tune of the LLM + vision tower + projector** with DeepSpeed ZeRO-3, distributed via Ray.

### Install

```bash
cd SFT
pip install -e ".[torch,metrics,deepspeed,ray]"
pip install qwen-vl-utils pillow av decord torchvision flash-attn
```

### Data layout

Download the **SearchVL-SFT-36k** bundle from the [Hugging Face collection](https://huggingface.co/OpenSearch-VL) and place the seven subsets under `SFT/data/` so that the relative `file_name` values in [`dataset_info.json`](SFT/data/dataset_info.json) resolve:

```
SFT/data/
├── dataset_info.json
├── new_fvqa/fvqa_llama_factory_clean.json
├── palace/palace_llama_factory_filtered.json
├── WebQA/webqa_llama_factory_filtered.json
├── new_livevqa/livevqa_llama_factory_filtered.json
├── wikiart/wikiart_llama_factory_filtered.json
├── wiki_en/wiki_en_llama_factory_filtered.json
└── wiki_zh/wiki_zh_llama_factory_filtered.json
```

Each JSON is in **ShareGPT format** with `conversations`, `images`, `system`, and `tools` columns.

### Launch

Run the following from the repository root.

```bash
cd SFT

# Multi-node Ray (16 nodes × 8 GPU by default):
USE_RAY=1 llamafactory-cli train \
    examples/agentic_full/qwen3_vl_full_sft_8b_ray.yaml

# Single-node smoke test:
FORCE_TORCHRUN=1 NNODES=1 NPROC_PER_NODE=8 llamafactory-cli train \
    examples/agentic_full/qwen3_vl_full_sft_8b_ray.yaml
```

### 8B training configuration

Edit `ray_num_workers`, `placement_strategy`, and NCCL / IB vars to match your cluster.

| YAML | Model | # workers |
| ---- | ----- | --------- |
| `qwen3_vl_full_sft_8b_ray.yaml`      | Qwen3-VL-8B-Instruct      | 256 |

### Shared hyper-parameters

| Hyperparameter | Value |
| --- | --- |
| Cutoff length | `32000` |
| Precision | `bf16` |
| Learning rate | `2e-5` (cosine, `warmup_ratio=0.1`) |
| Epochs | `8` |
| Per-device batch | `1` (with `gradient_checkpointing: true`) |
| DeepSpeed | ZeRO-3 (`examples/deepspeed/ds_z3_config.json`) |
| Frozen modules | none (`freeze_vision_tower: false`, `freeze_multi_modal_projector: false`) |

Checkpoints land in `saves/<model>/full/sft_data_v1/` (override via `output_dir` / `ray_storage_path` in the YAML).

> Full details, dataset format, and cluster notes: [SFT README](SFT/README.md).

---

## 🚀 Agentic RL

**Asynchronous agentic RLOO / GRPO / PPO** on top of the SFT checkpoint, using [rLLM](https://github.com/rllm-org/rllm)'s `AgentWorkflowEngine`, [verl](https://github.com/volcengine/verl) as the policy-optimization backend, and [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) + [mbridge](https://github.com/ISEEKYAN/mbridge) for large-scale model parallelism. Trajectories are rolled out by sglang; Megatron handles actor / ref updates.

### Install

```bash
cd RL/rllm         && pip install -e .
cd ../Megatron-LM  && pip install -e .
cd ../mbridge      && pip install -e .
pip install "sglang[all]" transformer_engine flash-attn \
            ray==2.34.* hydra-core omegaconf wandb \
            pillow requests python-dotenv
```

From the repository root, copy the env template:

```bash
cp RL/rllm/.env.example RL/rllm/.env   # edit keys as needed
```

### Data preparation

The workflow expects `rllm.data.DatasetRegistry` to hold a dataset named `Vision-DeepResearch-QA` (i.e. **SearchVL-RL-8k**). Two helpers in `RL/rllm/vision_deepresearch_async_workflow/data_prepare/` handle the conversion:

```bash
cd RL/rllm/vision_deepresearch_async_workflow/data_prepare

# 1) Extract embedded image bytes → PNG + JSONL
DATA_ROOT=./data/Vision-DeepResearch-RL-Data \
    bash convert_parquet2jsonl.sh

# 2) Register it with rLLM as "Vision-DeepResearch-QA" (90 / 10 split)
JSONL_PATH=./data/Vision-DeepResearch-RL-Data/vision-deepresearch_RL_Demo_1k.jsonl \
    bash register_rl_dataset.sh
```

### Launch

All run scripts `cd` into `rllm/`, auto-source `.env`, and call `python -m vision_deepresearch_async_workflow.train_deepresearch_workflow_megatron` with the right Hydra overrides.

```bash
# Primary configuration in the paper: 8B dense, 8 nodes × 8 GPU
bash RL/rllm/vision_deepresearch_async_workflow/run/qwen3-vl-8b-multi-node.sh

# Single-node smoke test:
bash RL/rllm/vision_deepresearch_async_workflow/run/qwen3-vl-8b-single-node.sh    # 1-node smoke test
```

### Key hyper-parameters (8B multi-node)

| Field | Value |
| --- | --- |
| Advantage estimator | `rloo` (set `grpo` / `reinforce_plus_plus` to swap) |
| KL coefficient | `0.001` |
| Clip ratio (high) | `0.28` |
| Train prompt batch | `256` (group size `n_resp_per_prompt=8`, mini-batch `64`) |
| Max prompt / response length | `4096` / `70000` |
| Megatron parallelism | `TP=4 / PP=2 / CP=8` (dense) |
| sglang rollout | `TP=4`, `gpu_memory_utilization=0.85` |
| Reward composition | $r = r_{\text{fmt}} \cdot [\,0.8\, r_{\text{acc}} + 0.2\, r_{\text{query}}\,]$ |
| Fatal threshold $K$ | `3` consecutive tool-execution errors |

Checkpoints go to `checkpoints/${project_name}/${exp_name}/`; trajectories can be dumped to `$TRAJ_DUMP_DIR` (default `./trajectory_dumps/<exp>/`).

### Reproducing the 8B run

| Variant | Script | Cluster |
| --- | --- | --- |
| 8B | [`qwen3-vl-8b-multi-node.sh`](RL/rllm/vision_deepresearch_async_workflow/run/qwen3-vl-8b-multi-node.sh) | 8 × 8 H100 / H800 |

> Full details, environment variables, and cluster notes: [RL README](RL/README.md).

---

## 📊 Inference & Evaluation · SightSeek-VL

Run the following examples from the [SightSeek-VL inference directory](opensearch_vl/). Download the [upstream 8B checkpoint](https://huggingface.co/OpenSearch-VL/OpenSearch-VL-8B) or supply your trained 8B checkpoint.

### Rollout

The 8B runner reads a Parquet file containing questions and images and writes one trajectory JSON per sample.

```bash
cp .env.example ~/.sightseek-vl.env
# Fill in the settings for your run before sourcing the file.
source ~/.sightseek-vl.env

python run_infer.py --model 8b --gpus 0 \
    --checkpoint /path/to/8b-checkpoint \
    --data-path /path/to/bc_vl_level1.parquet \
    --output-dir ./outputs/sightseek_vl_8b/bc_vl_level1 \
    --start 0 --end 1000
```

The [rollout wrapper](opensearch_vl/run_infer.sh) reads settings such as `MODEL=8b`, `GPUS`, `QWEN3VL_8B_PATH`, `DATA_PATH`, and `OUTPUT_DIR` from the environment.

### Benchmark evaluation

[`eval_with_gpt4o.py`](opensearch_vl/eval_with_gpt4o.py) consumes the trajectory directory produced above and calls a GPT-4o-class judge to compute per-sample correctness using the **VDR-Bench evaluation prompt**:

```bash
python eval_with_gpt4o.py \
    --traj_dir ./outputs/sightseek_vl_8b/bc_vl_level1 \
    --benchmark bc_vl \
    --max_workers 20
```

Set `--benchmark` to `bc_vl`, `hle`, or `vdr`. For VDR-Bench, pass the Parquet answer file with `id` and `answer` columns via `--answer_file`.

[The evaluation wrapper](opensearch_vl/run_eval.sh) can evaluate several 8B runs in sequence. Set `TRAJ_BC_VL_LEVEL1`, `TRAJ_BC_VL_LEVEL2`, `TRAJ_HLE`, or `TRAJ_VDR_PRIMARY` for the runs to evaluate. Set `VDR_ANSWER_PARQUET` for VDR-Bench.

```bash
bash run_eval.sh --workers 20
```

---

## 🚧 TODO

- [x] Upstream [8B checkpoint](https://huggingface.co/OpenSearch-VL/OpenSearch-VL-8B) available.
- [x] Release **SearchVL-SFT-36k** and **SearchVL-RL-8k** datasets (full bundle + image assets).
- [ ] Release the **data curation pipeline** (Wikipedia path sampling, fuzzy entity rewriting, source-anchor visual grounding) as a standalone toolkit.
- [ ] Public **demo** for interactive multi-turn deep-research rollouts.

---

## 🙌 Acknowledgements

This repository bundles and builds on several outstanding open-source projects; each sub-directory retains its upstream `LICENSE`:

- [**LLaMA-Factory**](https://github.com/hiyouga/LLaMA-Factory) — SFT trainer and CLI (`SFT/`).
- [**rLLM**](https://github.com/rllm-org/rllm) and [**verl**](https://github.com/volcengine/verl) — agentic RL framework (`RL/rllm/`).
- [**Megatron-LM**](https://github.com/NVIDIA/Megatron-LM) and [**mbridge**](https://github.com/ISEEKYAN/mbridge) — model-parallel backend (`RL/Megatron-LM/`, `RL/mbridge/`).
- [**sglang**](https://github.com/sgl-project/sglang) — async rollout engine.
- [**Qwen-VL**](https://github.com/QwenLM/Qwen3-VL) — base VLM checkpoints.
- We also thank the authors of [Search-R1](https://github.com/PeterGriffinJin/Search-R1) and [Vision-DeepResearch](https://github.com/Alibaba-NLP/Vision-DeepResearch) whose ideas inspired our multi-turn search-augmented RL formulation.

---

## Sources and License

- SightSeek-VL is based on the [OpenSearch-VL repository](https://github.com/shawn0728/OpenSearch-VL), at upstream commit [`1ac26e2`](https://github.com/shawn0728/OpenSearch-VL/commit/1ac26e2c35a3e813e022813c88888db457d88f7d).
- See the [OpenSearch-VL paper](https://arxiv.org/abs/2605.05185), the [8B checkpoint](https://huggingface.co/OpenSearch-VL/OpenSearch-VL-8B), and the [upstream datasets](https://huggingface.co/OpenSearch-VL).

Code covered by the root [LICENSE](LICENSE) is licensed under Apache-2.0. Bundled components, models and datasets are subject to their respective licenses and terms.
