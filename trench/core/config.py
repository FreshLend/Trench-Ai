import os
import sys
import json
from pathlib import Path
import torch

def get_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path.cwd().resolve()

BASE_DIR = get_base_dir()

PRESETS = {
    "potato": {
        "dim": 256,
        "n_layers": 4,
        "max_loop_count": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "num_experts": 4,
        "top_k": 1,
        "mtp_heads": 1,
        "max_seq_len": 256,
        "sliding_window": 256,
        "engram_buckets": 32768,
        "engram_dim": 64,
        "titans_dim": 128,
        "batch_size": 4,
        "lr": 3e-4,
    },
    "very_low": {
        "dim": 384,
        "n_layers": 6,
        "max_loop_count": 2,
        "n_heads": 6,
        "n_kv_heads": 2,
        "num_experts": 6,
        "top_k": 2,
        "mtp_heads": 2,
        "max_seq_len": 512,
        "sliding_window": 512,
        "engram_buckets": 65536,
        "engram_dim": 96,
        "titans_dim": 192,
        "batch_size": 4,
        "lr": 2.5e-4,
    },
    "low": {
        "dim": 512,
        "n_layers": 8,
        "max_loop_count": 3,
        "n_heads": 8,
        "n_kv_heads": 2,
        "num_experts": 8,
        "top_k": 2,
        "mtp_heads": 2,
        "max_seq_len": 1024,
        "sliding_window": 1024,
        "engram_buckets": 131072,
        "engram_dim": 128,
        "titans_dim": 256,
        "batch_size": 8,
        "lr": 2e-4,
    },
    "medium": {
        "dim": 768,
        "n_layers": 12,
        "max_loop_count": 3,
        "n_heads": 12,
        "n_kv_heads": 4,
        "num_experts": 16,
        "top_k": 2,
        "mtp_heads": 3,
        "max_seq_len": 2048,
        "sliding_window": 2048,
        "engram_buckets": 262144,
        "engram_dim": 192,
        "titans_dim": 384,
        "batch_size": 8,
        "lr": 2e-4,
    },
    "high": {
        "dim": 1280,
        "n_layers": 16,
        "max_loop_count": 4,
        "n_heads": 16,
        "n_kv_heads": 4,
        "num_experts": 24,
        "top_k": 4,
        "mtp_heads": 3,
        "max_seq_len": 4096,
        "sliding_window": 4096,
        "engram_buckets": 524288,
        "engram_dim": 256,
        "titans_dim": 512,
        "batch_size": 8,
        "lr": 1.5e-4,
    },
    "ultra": {
        "dim": 2048,
        "n_layers": 24,
        "max_loop_count": 4,
        "n_heads": 16,
        "n_kv_heads": 4,
        "num_experts": 32,
        "top_k": 4,
        "mtp_heads": 3,
        "max_seq_len": 8192,
        "sliding_window": 4096,
        "engram_buckets": 1048576,
        "engram_dim": 384,
        "titans_dim": 768,
        "batch_size": 16,
        "lr": 1.5e-4,
    },
}

class Config:
    def __init__(self, profile: str = "auto", work_dir: str = None, **overrides):
        self.base_dir = Path(work_dir).resolve() if work_dir else get_base_dir()
        self.data_dir = self.base_dir / "data"
        self.base_data_dir = self.data_dir / "base"
        self.distill_dir = self.data_dir / "distill_logits"
        self.benchmarks_dir = self.base_dir / "benchmarks"
        self.artifacts_dir = self.base_dir / "artifacts"
        self.custom_profiles_file = self.base_dir / "profiles.json"
        self.tokenizer_file = self.artifacts_dir / "tokenizer.json"

        self.text_vocab = 32768
        self.audio_vocab = 4096
        self.vision_vocab = 8192
        self.video_vocab = 4096
        self.vocab_size = self.text_vocab + self.audio_vocab + self.vision_vocab + self.video_vocab
        self.pad_token_id = 1
        self.eos_token_id = 0
        self.rope_theta = 500000.0
        self.ternary = False
        self.engram_device = "auto"
        self.kv_quant = "none"
        self.dtype = "auto"

        all_presets = dict(PRESETS)
        if self.custom_profiles_file.exists():
            try:
                with open(self.custom_profiles_file, "r", encoding="utf-8") as f:
                    custom_data = json.load(f)
                if isinstance(custom_data, dict):
                    all_presets.update(custom_data)
            except Exception as e:
                print(f"[Config] Warning: failed to load profiles.json ({e})")

        if profile == "auto":
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                if vram_gb >= 40:
                    profile = "ultra"
                elif vram_gb >= 14:
                    profile = "high"
                elif vram_gb >= 7:
                    profile = "medium"
                else:
                    profile = "low"
            else:
                cpu_cnt = os.cpu_count() or 2
                profile = "very_low" if cpu_cnt >= 4 else "potato"

        self.profile = profile if profile in all_presets else "very_low"
        params = dict(all_presets[self.profile])
        params.update({k: v for k, v in overrides.items() if v is not None})
        for k, v in params.items():
            setattr(self, k, v)

        self.base_ckpt_file = self.artifacts_dir / f"leviathan_base_{self.profile}.pt"
        self.assembled_ckpt_file = self.artifacts_dir / f"leviathan_{self.profile}_assembled.pt"
        self.merged_ckpt_file = self.artifacts_dir / f"leviathan_{self.profile}_merged.pt"
        self.hybrid_ckpt_file = self.artifacts_dir / f"leviathan_{self.profile}_hybrid.pt"

    def ensure_dirs(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.base_data_dir.mkdir(parents=True, exist_ok=True)
        self.distill_dir.mkdir(parents=True, exist_ok=True)
        self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        out = {}
        for k, v in self.__dict__.items():
            if isinstance(v, Path):
                out[k] = str(v)
            else:
                out[k] = v
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        profile = data.get("profile", "very_low")
        ignore = {
            "profile",
            "base_dir",
            "data_dir",
            "base_data_dir",
            "distill_dir",
            "benchmarks_dir",
            "artifacts_dir",
            "custom_profiles_file",
            "tokenizer_file",
            "base_ckpt_file",
            "assembled_ckpt_file",
            "merged_ckpt_file",
            "hybrid_ckpt_file",
        }
        overrides = {k: v for k, v in data.items() if k not in ignore}
        return cls(profile=profile, **overrides)