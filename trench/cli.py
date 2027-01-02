from __future__ import annotations
import sys
import argparse
import multiprocessing
from pathlib import Path

DEFAULT_PORT = 8080
DEFAULT_TOKEN = "trench_swarm_2026"

def resolve_default_model(cfg: Config) -> Path:
    for candidate in (
        cfg.hybrid_ckpt_file,
        cfg.assembled_ckpt_file,
        cfg.merged_ckpt_file,
        cfg.base_ckpt_file,
    ):
        if candidate.exists():
            return candidate
    ltc_files = sorted(cfg.artifacts_dir.glob(f"leviathan_{cfg.profile}_*.ltc"))
    if ltc_files:
        return ltc_files[0]
    return cfg.base_ckpt_file

def run_interactive_chat(cfg: Config, tokenizer: UnifiedOmniTokenizer, model_path: Path, half_depth: bool = False):
    from trench.core.ltc_format import load_model_or_ltc_runtime
    runtime = load_model_or_ltc_runtime(model_path, tokenizer, half_depth=half_depth)
    print("\n[Trench Chat] Type your prompt. Commands: /reset (reset Titans memory), /wav <path>, /exit")
    try:
        while True:
            user_in = input("\nYou: ").strip()
            if not user_in:
                continue
            if user_in.lower() in ("/exit", "exit", "quit"):
                break
            if user_in.lower() == "/reset":
                runtime.model.titans.reset_session()
                print("[Trench Chat] Titans session memory reset.")
                continue
            if user_in.lower().startswith("/wav "):
                wav_p = Path(user_in[5:].strip())
                if wav_p.exists():
                    aud_ids = tokenizer.encode_wav_file(wav_p)
                    user_in = tokenizer.decode(aud_ids, skip_special_tokens=False)
                else:
                    print(f"[Trench Chat] File not found: {wav_p}")
                    continue

            reply = runtime.generate_text(user_in, max_new_tokens=256, temperature=0.65)
            print(f"Leviathan: {reply}")
    except KeyboardInterrupt:
        print("\n[Trench Chat] Exiting chat.")
    finally:
        runtime.close()

def interactive_menu() -> argparse.Namespace:
    print("\n================ TRENCH AI FACTORY (LEVIATHAN) ================")
    print("  1  - Build / Lock Vocabulary (build-vocab)")
    print("  2  - Train Omni Media VQ-VAE Codec (train-codec)")
    print("  3  - Train Foundation Base Model (train-base)")
    print("  4  - Offline Knowledge Distillation Base (distill-base)")
    print("  5  - Upscale Model Profile (upscale: potato -> ultra)")
    print("  6  - Train Isolated Skill/Language/Omni Module (train-module)")
    print("  7  - Assemble Modules (assemble: moe / ties / hybrid)")
    print("  8  - Finetune Assembled Model with Replay Buffer (finetune-assembled)")
    print("  9  - Agentic RLVR Reasoning & Honesty Training (rl-grpo)")
    print("  10 - Promote Assembled Model to New Base Generation (promote-base)")
    print("  11 - Run Holdout & External Benchmark Exam (eval)")
    print("  12 - Export Model to Native .ltc Format (export)")
    print("  13 - Interactive Omni Chat (chat)")
    print("  14 - Start OpenAI-Compatible Local API Server (serve)")
    print("  15 - Start Decoupled DiLoCo Swarm Master (master)")
    print("  16 - Connect as Swarm Training Worker (worker)")
    print("  17 - Start Swarm Inference Router (serve-swarm)")
    print("  18 - Connect as Swarm Inference Worker (inference-worker)")
    print("===============================================================")

    choice = input("Select mode [1-18]: ").strip()
    mode_map = {
        "1": "build-vocab",
        "2": "train-codec",
        "3": "train-base",
        "4": "distill-base",
        "5": "upscale",
        "6": "train-module",
        "7": "assemble",
        "8": "finetune-assembled",
        "9": "rl-grpo",
        "10": "promote-base",
        "11": "eval",
        "12": "export",
        "13": "chat",
        "14": "serve",
        "15": "master",
        "16": "worker",
        "17": "serve-swarm",
        "18": "inference-worker",
    }
    mode = mode_map.get(choice, "chat")
    profile = input("Hardware profile [auto/potato/very_low/low/medium/high/ultra] (Enter=auto): ").strip() or "auto"

    ns = argparse.Namespace(
        mode=mode,
        profile=profile,
        work_dir=None,
        target_profile=None,
        base_model=None,
        teacher_logits=None,
        module=None,
        modules="all",
        data_dir=None,
        merge_mode="hybrid",
        quant="UD-Q4",
        dtype="auto",
        ternary=False,
        engram_device="auto",
        model=None,
        url=None,
        urls=None,
        port=DEFAULT_PORT,
        kv_quant="none",
        submodel="full",
        threads=None,
        max_load=1.0,
        ties_modules=None,
        token=DEFAULT_TOKEN,
        steps=150,
        batch=None,
        name="v2",
        force_vocab=False,
        benchmark=None,
        calibrate_steps=0,
        allow_incompatible=False,
    )

    if mode in ("train-codec", "train-base", "distill-base", "train-module", "finetune-assembled", "rl-grpo"):
        st_in = input("Training steps (Enter=150): ").strip()
        if st_in.isdigit():
            ns.steps = int(st_in)
    if mode == "train-module":
        ns.module = input("Module name (e.g. coding, math, vision): ").strip() or "custom_skill"
        d_in = input("Custom data directory (Enter=default data/<module>): ").strip()
        if d_in:
            ns.data_dir = d_in
    elif mode == "upscale":
        ns.model = input("Source model path (.pt): ").strip()
        ns.target_profile = input("Target profile [low/medium/high/ultra]: ").strip() or "high"
    elif mode == "assemble":
        ns.modules = input("Modules comma-separated or 'all' (Enter=all): ").strip() or "all"
        ns.merge_mode = input("Merge mode [hybrid/moe/ties] (Enter=hybrid): ").strip() or "hybrid"
        allow_q = input("Allow base_id mismatch? [y/N] (Enter=N): ").strip().lower()
        ns.allow_incompatible = allow_q.startswith("y")
    elif mode == "promote-base":
        ns.name = input("New base generation tag (Enter=v2): ").strip() or "v2"
    elif mode == "export":
        ns.quant = input("Quantization [BF16/FP16/Q8_0/INT4/T1_58/UD-Q8/UD-Q4] (Enter=UD-Q4): ").strip() or "UD-Q4"
    elif mode in ("worker", "inference-worker"):
        ns.urls = input("Master URL(s) comma-separated (Enter=http://127.0.0.1:8080): ").strip() or "http://127.0.0.1:8080"
        ns.token = input(f"Swarm auth token (Enter={DEFAULT_TOKEN}): ").strip() or DEFAULT_TOKEN

    return ns

def parse_cli() -> argparse.Namespace:
    if len(sys.argv) == 1:
        return interactive_menu()

    p = argparse.ArgumentParser(description="Trench AI Factory")
    p.add_argument("--mode", required=True, choices=[
        "build-vocab",
        "train-codec",
        "train-base",
        "distill-base",
        "upscale",
        "train-module",
        "assemble",
        "finetune-assembled",
        "rl-grpo",
        "promote-base",
        "eval",
        "info",
        "export",
        "chat",
        "serve",
        "master",
        "worker",
        "serve-swarm",
        "inference-worker",
    ])
    p.add_argument("--profile", type=str, default="auto")
    p.add_argument("--work-dir", type=str, default=None)
    p.add_argument("--target-profile", type=str, default=None)
    p.add_argument("--base-model", type=str, default=None)
    p.add_argument("--teacher-logits", type=str, default=None)
    p.add_argument("--module", type=str, default=None)
    p.add_argument("--modules", type=str, default="all")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--merge-mode", type=str, default="hybrid", choices=["moe", "ties", "hybrid"])
    p.add_argument("--quant", type=str, default="UD-Q4", choices=["BF16", "FP16", "Q8_0", "INT4", "T1_58", "UD-Q8", "UD-Q4"])
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--ternary", action="store_true")
    p.add_argument("--engram-device", type=str, default="auto", choices=["auto", "cpu", "hybrid", "gpu"])
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--url", type=str, default=None)
    p.add_argument("--urls", type=str, default=None)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--kv-quant", type=str, default="none", choices=["none", "q8_0"])
    p.add_argument("--submodel", type=str, default="full", choices=["full", "half"])
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--max-load", type=float, default=1.0)
    p.add_argument("--ties-modules", type=str, default=None)
    p.add_argument("--token", type=str, default=DEFAULT_TOKEN)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--name", type=str, default="v2")
    p.add_argument("--force-vocab", action="store_true")
    p.add_argument("--benchmark", type=str, default=None)
    p.add_argument("--calibrate-steps", type=int, default=0)
    p.add_argument("--allow-incompatible", action="store_true")
    return p.parse_args()

def main():
    multiprocessing.freeze_support()
    args = parse_cli()

    import torch
    from trench.core.config import Config
    from trench.core.lock import acquire_lock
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
    from trench.core.swarm import (
        start_swarm_master,
        start_swarm_worker,
        start_inference_worker,
        start_swarm_inference_router,
    )
    from trench.core.ltc_format import export_to_ltc, load_model_or_ltc_runtime, serve_openai_api

    if args.threads and args.threads > 0:
        torch.set_num_threads(args.threads)

    cfg = Config(
        profile=args.profile,
        work_dir=args.work_dir,
        ternary=args.ternary,
        engram_device=args.engram_device,
        kv_quant=args.kv_quant,
        dtype=args.dtype,
        batch_size=args.batch,
    )
    cfg.ensure_dirs()
    tokenizer = UnifiedOmniTokenizer(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    half_depth = (args.submodel == "half")

    if args.mode == "build-vocab":
        acquire_lock("build_vocab", conflict_names=("train_base", "distill_base"), artifacts_dir=cfg.artifacts_dir)
        d_dir = Path(args.data_dir) if args.data_dir else cfg.data_dir
        tokenizer.build_vocab(data_root=d_dir, force=args.force_vocab)

    elif args.mode == "train-codec":
        acquire_lock("train_codec", artifacts_dir=cfg.artifacts_dir)
        d_dir = Path(args.data_dir) if args.data_dir else cfg.data_dir
        tokenizer.train_media_codec(data_root=d_dir, steps=args.steps, device=device)

    elif args.mode == "train-base":
        acquire_lock("train_base", conflict_names=("master", "worker", "distill_base"), artifacts_dir=cfg.artifacts_dir)
        tokenizer.ensure_loaded()
        d_dir = Path(args.data_dir) if args.data_dir else None
        train_base_model(cfg, tokenizer, data_dir=d_dir, steps=args.steps, device=device)

    elif args.mode == "distill-base":
        acquire_lock("distill_base", conflict_names=("master", "worker", "train_base"), artifacts_dir=cfg.artifacts_dir)
        tokenizer.ensure_loaded()
        t_dir = Path(args.teacher_logits) if args.teacher_logits else None
        distill_base_model(cfg, tokenizer, logits_dir=t_dir, steps=args.steps, device=device)

    elif args.mode == "upscale":
        if not args.model or not args.target_profile:
            raise ValueError("--model and --target-profile are required for upscale mode.")
        upscale_model_weights(Path(args.model), target_profile=args.target_profile, device=device)

    elif args.mode == "train-module":
        if not args.module:
            raise ValueError("--module <name> is required for train-module mode.")
        acquire_lock(f"train_mod_{args.module}", conflict_names=("master",), artifacts_dir=cfg.artifacts_dir)
        tokenizer.ensure_loaded()
        d_dir = Path(args.data_dir) if args.data_dir else None
        b_path = Path(args.base_model) if args.base_model else None
        train_isolated_module(cfg, tokenizer, module_name=args.module, data_dir=d_dir, base_model_path=b_path, steps=args.steps, device=device)

    elif args.mode == "assemble":
        tokenizer.ensure_loaded()
        b_path = Path(args.base_model) if args.base_model else None
        assemble_modules(
            cfg,
            tokenizer,
            modules_arg=args.modules,
            merge_mode=args.merge_mode,
            ties_modules_arg=args.ties_modules,
            base_model_path=b_path,
            calibrate_steps=args.calibrate_steps,
            allow_incompatible=args.allow_incompatible,
            device=device,
        )

    elif args.mode == "finetune-assembled":
        acquire_lock("finetune_assembled", artifacts_dir=cfg.artifacts_dir)
        tokenizer.ensure_loaded()
        m_path = Path(args.model) if args.model else resolve_default_model(cfg)
        finetune_assembled_model(cfg, tokenizer, model_path=m_path, target_module=args.module, steps=args.steps, device=device)

    elif args.mode == "rl-grpo":
        acquire_lock("rl_grpo", artifacts_dir=cfg.artifacts_dir)
        tokenizer.ensure_loaded()
        m_path = Path(args.model) if args.model else resolve_default_model(cfg)
        run_grpo_rlvr(cfg, tokenizer, model_path=m_path, steps=args.steps, device=device)

    elif args.mode == "promote-base":
        m_path = Path(args.model) if args.model else resolve_default_model(cfg)
        promote_to_new_base(cfg, model_path=m_path, generation_name=args.name)

    elif args.mode == "eval":
        tokenizer.ensure_loaded()
        m_path = Path(args.model) if args.model else resolve_default_model(cfg)
        rt = load_model_or_ltc_runtime(m_path, tokenizer, device=device, half_depth=half_depth)
        run_full_exam(rt.model, tokenizer, cfg, device=device, benchmark_filter=args.benchmark)
        rt.close()

    elif args.mode == "info":
        from trench.core.model import LeviathanOmniMoE
        m = LeviathanOmniMoE(cfg)
        p_stats = m.count_parameters_exact()
        print(f"[Info] Profile: {cfg.profile} | dim={cfg.dim}, layers={cfg.n_layers}, experts={cfg.num_experts} (top-{cfg.top_k}), ctx={cfg.max_seq_len}")
        print(f"[Info] Exact Parameters: {p_stats['total']:,} total | {p_stats['active']:,} active per token")

    elif args.mode == "export":
        tokenizer.ensure_loaded()
        m_path = Path(args.model) if args.model else resolve_default_model(cfg)
        export_to_ltc(m_path, tokenizer, quant=args.quant)

    elif args.mode == "chat":
        tokenizer.ensure_loaded()
        m_path = Path(args.model) if args.model else resolve_default_model(cfg)
        run_interactive_chat(cfg, tokenizer, m_path, half_depth=half_depth)

    elif args.mode == "serve":
        tokenizer.ensure_loaded()
        m_path = Path(args.model) if args.model else resolve_default_model(cfg)
        rt = load_model_or_ltc_runtime(m_path, tokenizer, device=device, half_depth=half_depth)
        serve_openai_api(rt, port=args.port)

    elif args.mode == "master":
        acquire_lock("master", conflict_names=("train_base", "distill_base"), artifacts_dir=cfg.artifacts_dir)
        tokenizer.ensure_loaded()
        start_swarm_master(cfg, tokenizer, port=args.port, token=args.token)

    elif args.mode == "worker":
        acquire_lock("worker", conflict_names=("train_base", "distill_base"), artifacts_dir=cfg.artifacts_dir)
        tokenizer.ensure_loaded()
        raw_urls = args.urls or args.url or f"http://127.0.0.1:{DEFAULT_PORT}"
        url_list = [u.strip() for u in raw_urls.split(",") if u.strip()]
        start_swarm_worker(
            cfg,
            tokenizer,
            urls=url_list,
            token=args.token,
            module_name=args.module,
            threads=args.threads,
            max_load=args.max_load,
            batch_override=args.batch,
        )

    elif args.mode == "serve-swarm":
        start_swarm_inference_router(port=args.port, token=args.token)

    elif args.mode == "inference-worker":
        tokenizer.ensure_loaded()
        m_path = Path(args.model) if args.model else resolve_default_model(cfg)
        master_u = (args.urls or args.url or f"http://127.0.0.1:{DEFAULT_PORT}").split(",")[0].strip()
        start_inference_worker(m_path, tokenizer, master_url=master_u, worker_port=args.port + 1, token=args.token)

if __name__ == "__main__":
    main()