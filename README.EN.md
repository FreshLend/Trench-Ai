# Trench-Ai [RU](README.md) | **EN**

Modular open-source framework in Python and PyTorch for training from scratch, offline knowledge distillation, progressive weight scaling, agentic RL self-training, and zero-copy inference of omni-modal neural networks based on the `LeviathanOmniMoE` architecture. Uses a native `.ltc` (Leviathan Tensor Container) binary format with 64-byte alignment and `mmap` loading.

## Features

- **Hybrid 3:1 Architecture (`LeviathanOmniMoE`)**: Combines strict causal `Gated DeltaNet-2` recurrence (`ShortConv1d`, `NoPE`, exact parallel Chunkwise WY training via triangular solve, `O(1)` step memory, and `LeapQuant` per-window state quantization) with `Sliding Window GQA` layers (`RoPE theta=500000`, optional `Q8_0` KV-cache compression) and `RMSNorm`.
- **Memory and Latent Reasoning**:
  - `EngramMemory`: Deterministic 2-gram and 3-gram hash table with `O(1)` lookup and `auto`, `cpu`, `hybrid` (LFU cache in VRAM), and `gpu` placement modes.
  - `ElasticTitansMemory`: Real-time test-time neural memory with an EMA elastic anchor to retain dialogue facts without overwriting core weights.
  - `Mixture-of-Recursions (MoR)`: Learnable halting gate controller for multi-step vector-space reasoning on complex tokens with progressive depth warmup.
  - `Matryoshka Block Stacking`: Training with mid-depth auxiliary supervision to run lightweight half-depth models (`--submodel half`) without separate training.
  - `BitLinear`: Optional 1.58-bit ternary layers (`--ternary`).
- **8-bit Gram MuonAdamW Optimizer**: 3-step Newton-Schulz orthogonalization via the smaller Gram matrix with an iteration-2 restart and `INT8` blockwise momentum storage.
- **Modular Assembly and Generation Evolution**:
  - Train foundation trunks (`train-base`) with in-memory dataset caching up to 64 MB, or perform offline distillation from precomputed teacher top-K logits (`distill-base`).
  - Scale trained weights from low-end hardware profiles to high-end ones (`upscale`: e.g., `potato` to `ultra`) via width expansion and zero-initialized residual depth stacking.
  - Train isolated skill, language, and omni-modal modules inside `data/<module_name>/` without overwriting the foundation trunk.
  - Merge modules using `moe` (centroid routing), `ties` (`DARE-TIES`), or `hybrid` (`DARE-TIES` trunk + `MoE` slots) with strict `base_id` compatibility checks (`--allow-incompatible`) and promotion into new base generations (`promote-base`).
- **Agentic RLVR (`rl-grpo`)**: `Step-Aware DAPO / Dr. GRPO` with dynamic zero-variance group filtering, multi-language code execution sandbox (`Python`, `Rust`, `HTML/CSS/JS`), agentic tool execution (`<tool>`, `<python>` to `<|tool_result|>`), and anti-hallucination calibration.
- **Distributed Swarm (`Decoupled DiLoCo + RDA`)**: Asynchronous training across heterogeneous devices with `INT4` delta compression, backup master failover (`--urls`), thread and load throttling (`--threads`, `--max-load`), and distributed inference routing.
- **Native `.ltc` Container**: Supports `BF16`, `FP16`, `Q8_0`, `INT4`, `T1_58` (5 trits packed per byte), `UD-Q8`, and `UD-Q4` with zero-copy `mmap` loading and a built-in OpenAI-compatible API server (`/v1/chat/completions`).

## Installation

Requires Python 3.10+ and PyTorch.

```bash
pip install trench-ai
```

For `.parquet` datasets, media preprocessing (`.png`, `.jpg`, `.mp4`), and CPU JIT acceleration:

```bash
pip install "trench-ai[full]"
```

Install from source:

```bash
git clone https://github.com/FreshLend/Trench-Ai.git
cd Trench-Ai
pip install -e .
```

## Quick Start

### Interactive Menu

Run without arguments to open the console control menu:

```bash
trench
```

### Automated Dataset Download and Training

The repository includes a curated dataset manifest (`datasets.json`) and helper scripts for quick setup:

```bash
python scripts/download_data.py --dry-run
python scripts/download_data.py --module base
python scripts/train.py --profile auto
```

### Full CLI Pipeline

1. **Build and lock the vocabulary**:
   Place text files (`.txt`, `.jsonl`, `.jsonl.gz`, `.parquet`) or raw media files (`.wav`, `.png`, `.jpg`, `.mp4`) inside `data/base/`.
   ```bash
   trench --mode build-vocab
   ```

2. **Train the omni-media VQ-VAE codec** (optional, for audio, image, and video generation and perception):
   ```bash
   trench --mode train-codec --steps 300
   ```

3. **Train the foundation trunk**:
   ```bash
   trench --mode train-base --profile low --steps 500
   ```
   Or distill from precomputed teacher logit shards (`.pt` / `.npz` in `data/distill_logits/`):
   ```bash
   trench --mode distill-base --profile low --steps 500
   ```

4. **Train isolated modules**:
   Create any directory inside `data/<module_name>/` (for example, `data/coding/` or `data/math/`):
   ```bash
   trench --mode train-module --profile low --module coding --steps 300
   trench --mode train-module --profile low --module math --steps 300
   ```

5. **Assemble the model**:
   ```bash
   trench --mode assemble --profile low --modules all --merge-mode hybrid
   ```

6. **RLVR optimization for reasoning and honesty**:
   ```bash
   trench --mode rl-grpo --profile low --model artifacts/leviathan_low_hybrid.pt --steps 100
   ```

7. **Independent evaluation (5% Holdout split and external `benchmarks/*.jsonl`)**:
   ```bash
   trench --mode eval --profile low --model artifacts/leviathan_low_hybrid.pt
   ```

8. **Export to `.ltc`, interactive chat, and local API server**:
   ```bash
   trench --mode export --profile low --model artifacts/leviathan_low_hybrid.pt --quant UD-Q4
   trench --mode chat --model artifacts/leviathan_low_ud_q4.ltc
   trench --mode serve --model artifacts/leviathan_low_ud_q4.ltc --port 8080
   ```

## Hardware Profiles

| Profile | Total Parameters | Active / Token | Dimension (`dim`) | Layers | MoE Experts | Context | Target Hardware |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `potato` | `25,293,798` (~25.3M) | `22,639,590` (~22.6M) | 192 | 4 | 4 (top-1) | 256 | Low-end CPUs, fast pipeline smoke tests |
| `very_low` | `101,908,796` (~101.9M) | `80,675,132` (~80.7M) | 384 | 6 | 6 (top-2) | 384 | Multi-core CPUs without dedicated GPU |
| `low` | `218,550,162` (~218.6M) | `143,052,690` (~143.1M) | 512 | 8 | 8 (top-2) | 512 | Entry-level GPUs (4-6 GB VRAM) |
| `medium` | `385,042,802` (~385.0M) | `237,586,802` (~237.6M) | 640 | 10 | 8 (top-2) | 1024 | Mid-range GPUs (8-12 GB VRAM) |
| `high` | `856,338,950` (~856.3M) | `431,665,670` (~431.7M) | 768 | 12 | 12 (top-2) | 2048 | High-performance GPUs (16-24 GB VRAM) |
| `ultra` | `1,266,118,992` (~1.27B) | `591,753,552` (~591.8M) | 896 | 14 | 12 (top-2) | 4096 | Top-tier GPUs and servers (24-32+ GB VRAM) |

## `.ltc` Quantization Formats

| Scheme | Description | Use Case |
| :--- | :--- | :--- |
| `BF16` / `FP16` | Native 16-bit tensors without compression | Maximum precision on GPU and CPU |
| `Q8_0` | Group-wise 8-bit quantization (block size 64) | Fast inference with negligible quality loss |
| `INT4` | Group-wise 4-bit quantization (block size 64) | Maximum compression on constrained hardware |
| `T1_58` | Base-3 packing of 5 trits `{-1, 0, +1}` per byte | Native format for ternary models (`--ternary`) |
| `UD-Q8` | Dynamic mixed-precision 8-bit quantization | Balance between critical layer precision and size |
| `UD-Q4` | Dynamic mixed-precision 4-bit quantization | Recommended format for local deployment |

## Python SDK

```python
from trench import TrenchFactory

factory = TrenchFactory(profile="low", work_dir="./workspace")
factory.build_vocab()
factory.train_base(steps=200)
factory.train_module("coding", steps=150)

assembled = factory.assemble(modules="all", merge_mode="hybrid")
ltc_path = factory.export_ltc(str(assembled), quant="UD-Q4")

runtime = factory.load_runtime(str(ltc_path))
print(runtime.generate_text("Write a Python function to check if a number is prime."))
runtime.close()
```

## Repository Architecture

- `trench/__init__.py` - High-level Python SDK (`TrenchFactory`).
- `trench/cli.py` - Unified CLI and interactive console menu.
- `trench/core/config.py` - Hardware profiles and directory management.
- `trench/core/tokenizer.py` - Omni-modal tokenizer and trainable VQ-VAE codecs.
- `trench/core/data.py` - Streaming data scanner, 95/5 holdout split, and sequence packing.
- `trench/core/model.py` - `LeviathanOmniMoE` architecture, `Engram`, `Titans`, `MoR`, and `MuonAdamW`.
- `trench/core/modular.py` - Base training, distillation, `upscale`, module assembly, and `DAPO / Dr. GRPO`.
- `trench/core/arena.py` - Independent evaluator and multi-language code execution sandbox.
- `trench/core/swarm.py` - Distributed `Decoupled DiLoCo + RDA` training and inference router.
- `trench/core/ltc_format.py` - `.ltc` quantizer, zero-copy `mmap` runtime, and OpenAI API server.
- `datasets.json` - Curated dataset manifest for foundation trunk and skill modules.
- `scripts/download_data.py` - Dataset downloader and normalizer with local archive caching.
- `scripts/train.py` - Continuous training runner for base trunks and isolated modules.

## License

This project is licensed under the **MIT** License.