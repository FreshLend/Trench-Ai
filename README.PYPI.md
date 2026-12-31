# Trench-Ai

Modular AI training, offline distillation, progressive upscaling, RLVR, and zero-copy `.ltc` inference framework for the `LeviathanOmniMoE` architecture.

## Installation

Requires Python 3.10+ and PyTorch.

```bash
pip install trench-ai
```

Optional dependencies for Parquet datasets, media preprocessing (images/video), and CPU JIT acceleration:

```bash
pip install "trench-ai[full]"
```

## CLI Usage

Run without arguments to open the interactive menu:

```bash
trench
```

### Training and Assembly Pipeline

1. **Build and lock vocabulary** (place `.txt`, `.jsonl`, `.jsonl.gz`, `.parquet`, `.wav`, `.png`, `.jpg`, or `.mp4` inside `data/base/`):
   ```bash
   trench --mode build-vocab
   ```

2. **Train VQ-VAE omni-media codec** (optional, for audio, image, and video tokenization):
   ```bash
   trench --mode train-codec --steps 300
   ```

3. **Train foundation trunk**:
   ```bash
   trench --mode train-base --profile low --steps 500
   ```
   Or distill from precomputed teacher top-K logit shards (`.pt` / `.npz` in `data/distill_logits/`):
   ```bash
   trench --mode distill-base --profile low --steps 500
   ```

4. **Train isolated modules** (place domain files inside `data/<module_name>/`):
   ```bash
   trench --mode train-module --profile low --module coding --steps 300
   trench --mode train-module --profile low --module math --steps 300
   ```

5. **Assemble modules** (`moe`, `ties`, or `hybrid`):
   ```bash
   trench --mode assemble --profile low --modules all --merge-mode hybrid
   ```

6. **Optimize reasoning and anti-hallucination via RLVR (`DAPO / Dr. GRPO`)**:
   ```bash
   trench --mode rl-grpo --profile low --model artifacts/leviathan_low_hybrid.pt --steps 100
   ```

7. **Evaluate on holdout split and external `.jsonl` benchmarks**:
   ```bash
   trench --mode eval --profile low --model artifacts/leviathan_low_hybrid.pt
   ```

8. **Export to `.ltc` and launch chat or OpenAI-compatible HTTP API**:
   ```bash
   trench --mode export --profile low --model artifacts/leviathan_low_hybrid.pt --quant UD-Q4
   trench --mode chat --model artifacts/leviathan_low_ud_q4.ltc
   trench --mode serve --model artifacts/leviathan_low_ud_q4.ltc --port 8080
   ```

## Progressive Upscaling

Scale trained weights from a smaller profile to a larger profile while preserving learned representations:

```bash
trench --mode upscale --model artifacts/leviathan_base_potato.pt --target-profile high
```

## Distributed Swarm

Start a master node (`Decoupled DiLoCo + RDA`):

```bash
trench --mode master --profile medium --port 8080 --token your_token
```

Connect worker nodes (`INT4` delta compression, backup master failover, load throttling):

```bash
trench --mode worker --profile medium --urls http://192.168.1.10:8080 --token your_token --threads 4 --max-load 0.75
```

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

Source code and full documentation: [GitHub](https://github.com/FreshLend/Trench-Ai)

## License

MIT