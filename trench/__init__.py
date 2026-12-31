from pathlib import Path
import torch
from trench.core.config import Config
from trench.core.tokenizer import UnifiedOmniTokenizer
from trench.core.modular import (
    train_base_model,
    distill_base_model,
    upscale_model_weights,
    train_isolated_module,
    assemble_modules,
    finetune_assembled_model,
    run_grpo_rlvr,
    promote_to_new_base,
)
from trench.core.arena import run_full_exam
from trench.core.ltc_format import export_to_ltc, load_model_or_ltc_runtime, serve_openai_api

class TrenchFactory:
    def __init__(
        self,
        profile: str = "auto",
        work_dir: str = None,
        ternary: bool = False,
        engram_device: str = "auto",
        kv_quant: str = "none",
        threads: int = None,
    ):
        if threads and threads > 0:
            torch.set_num_threads(threads)
        self.cfg = Config(
            profile=profile,
            work_dir=work_dir,
            ternary=ternary,
            engram_device=engram_device,
            kv_quant=kv_quant,
        )
        self.cfg.ensure_dirs()
        self.tokenizer = UnifiedOmniTokenizer(self.cfg)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def build_vocab(self, data_dir: str = None, force: bool = False):
        target = Path(data_dir) if data_dir else self.cfg.data_dir
        self.tokenizer.build_vocab(data_root=target, force=force)
        return self.cfg.tokenizer_file

    def train_codec(self, data_dir: str = None, steps: int = 300) -> Path:
        target = Path(data_dir) if data_dir else self.cfg.data_dir
        return self.tokenizer.train_media_codec(data_root=target, steps=steps, device=self.device)

    def train_base(self, data_dir: str = None, steps: int = 200) -> Path:
        self.tokenizer.ensure_loaded()
        target = Path(data_dir) if data_dir else None
        return train_base_model(self.cfg, self.tokenizer, data_dir=target, steps=steps, device=self.device)

    def distill_base(self, teacher_logits_dir: str = None, steps: int = 200, alpha: float = 0.7) -> Path:
        self.tokenizer.ensure_loaded()
        target = Path(teacher_logits_dir) if teacher_logits_dir else None
        return distill_base_model(self.cfg, self.tokenizer, logits_dir=target, steps=steps, alpha=alpha, device=self.device)

    def upscale_model(self, src_model_path: str, target_profile: str) -> Path:
        return upscale_model_weights(Path(src_model_path), target_profile=target_profile, device=self.device)

    def train_module(self, module_name: str, data_dir: str = None, base_model_path: str = None, steps: int = 150) -> Path:
        self.tokenizer.ensure_loaded()
        d_dir = Path(data_dir) if data_dir else None
        b_path = Path(base_model_path) if base_model_path else None
        return train_isolated_module(
            self.cfg,
            self.tokenizer,
            module_name=module_name,
            data_dir=d_dir,
            base_model_path=b_path,
            steps=steps,
            device=self.device,
        )

    def assemble(
        self,
        modules: str = "all",
        merge_mode: str = "hybrid",
        ties_modules: str = None,
        base_model_path: str = None,
        calibrate_steps: int = 0,
    ) -> Path:
        self.tokenizer.ensure_loaded()
        b_path = Path(base_model_path) if base_model_path else None
        return assemble_modules(
            self.cfg,
            self.tokenizer,
            modules_arg=modules,
            merge_mode=merge_mode,
            ties_modules_arg=ties_modules,
            base_model_path=b_path,
            calibrate_steps=calibrate_steps,
            device=self.device,
        )

    def finetune_assembled(self, model_path: str, target_module: str = None, steps: int = 100) -> Path:
        self.tokenizer.ensure_loaded()
        return finetune_assembled_model(
            self.cfg,
            self.tokenizer,
            model_path=Path(model_path),
            target_module=target_module,
            steps=steps,
            device=self.device,
        )

    def run_grpo(self, model_path: str, steps: int = 50, group_size: int = 4) -> Path:
        self.tokenizer.ensure_loaded()
        return run_grpo_rlvr(
            self.cfg,
            self.tokenizer,
            model_path=Path(model_path),
            steps=steps,
            group_size=group_size,
            device=self.device,
        )

    def promote_base(self, model_path: str, generation_name: str = "v2") -> Path:
        return promote_to_new_base(self.cfg, Path(model_path), generation_name=generation_name)

    def evaluate(self, model_path: str, benchmark: str = None) -> dict:
        self.tokenizer.ensure_loaded()
        runtime = load_model_or_ltc_runtime(Path(model_path), self.tokenizer, device=self.device)
        res = run_full_exam(runtime.model, self.tokenizer, self.cfg, device=self.device, benchmark_filter=benchmark)
        runtime.close()
        return res

    def export_ltc(self, model_path: str, quant: str = "UD-Q4", out_path: str = None) -> Path:
        self.tokenizer.ensure_loaded()
        o_path = Path(out_path) if out_path else None
        return export_to_ltc(Path(model_path), self.tokenizer, quant=quant, out_path=o_path)

    def load_runtime(self, model_path: str, half_depth: bool = False):
        self.tokenizer.ensure_loaded()
        return load_model_or_ltc_runtime(Path(model_path), self.tokenizer, device=self.device, half_depth=half_depth)

    def serve(self, model_path: str, host: str = "0.0.0.0", port: int = 8080, half_depth: bool = False):
        rt = self.load_runtime(model_path, half_depth=half_depth)
        serve_openai_api(rt, host=host, port=port)

__all__ = ["TrenchFactory", "Config"]