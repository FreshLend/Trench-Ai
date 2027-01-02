import time
import math
import uuid
import random
from pathlib import Path
import torch
import torch.nn.functional as F
from trench.core.config import Config
from trench.core.model import LeviathanOmniMoE, MuonAdamW
from trench.core.data import DynamicModuleDataset, BatchLoader, TeacherLogitsStream, discover_all_modules

def generate_base_id() -> str:
    return uuid.uuid4().hex[:16]

def _amp_context(device: str):
    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (is_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    return torch.amp.autocast("cuda", enabled=is_cuda, dtype=amp_dtype)

@torch.no_grad()
def evaluate_val_loss(model: LeviathanOmniMoE, val_loader: BatchLoader, device: str, batches: int = 4, loop_limit: int = None) -> float:
    model.eval()
    total = 0.0
    count = 0
    for _ in range(batches):
        try:
            vx, vy = val_loader.next_batch(device)
            with _amp_context(device):
                _, loss = model(vx, targets=vy, loop_limit=loop_limit)
            if loss is not None and not math.isnan(loss.item()):
                total += loss.item()
                count += 1
        except Exception:
            break
    model.train()
    return (total / count) if count > 0 else float("inf")

def _format_loss_line(model: LeviathanOmniMoE, loss: torch.Tensor) -> str:
    parts = getattr(model, "last_loss_parts", None) or {}
    ce = parts.get("ce", float("nan"))
    mid = parts.get("mid", 0.0)
    mtp = parts.get("mtp", 0.0)
    return f"Total: {loss.item():.4f} | CE: {ce:.4f} | Mid: {mid:.4f} | MTP: {mtp:.4f}"

def train_loop_with_rollback(
    model: LeviathanOmniMoE,
    optimizer: MuonAdamW,
    train_loader: BatchLoader,
    val_loader: BatchLoader,
    device: str,
    steps: int,
    eval_interval: int = 25,
    on_save=None,
    tag: str = "Train",
):
    use_progressive = (tag == "Base")
    switch_point = int(steps * 0.6)
    loop_switched = False

    init_loop_limit = 1 if (use_progressive and steps > 1) else None
    best_val = evaluate_val_loss(model, val_loader, device, batches=6, loop_limit=init_loop_limit)
    ema_val = best_val
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    lr_reduced = False
    last_rollback_step = -100
    recent_batches = []
    cur_step = 0
    cur_loop_limit = init_loop_limit
    step_times = []

    try:
        for step in range(1, steps + 1):
            cur_step = step
            t_step0 = time.perf_counter()

            if use_progressive:
                if step < switch_point:
                    cur_loop_limit = 1
                else:
                    cur_loop_limit = None
                    if not loop_switched:
                        loop_switched = True
                        best_val = evaluate_val_loss(model, val_loader, device, batches=6, loop_limit=None)
                        ema_val = best_val
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        step_times.clear()
                        print(
                            f"[{tag}] Progressive recursion: switched to full depth at step {step} "
                            f"(best_val reset to {best_val:.4f})",
                            flush=True,
                        )

            bx, by = train_loader.next_batch(device)
            recent_batches.append((bx.detach().cpu(), by.detach().cpu()))
            if len(recent_batches) > 8:
                recent_batches.pop(0)

            optimizer.zero_grad()
            with _amp_context(device):
                _, loss = model(bx, targets=by, loop_limit=cur_loop_limit)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            dt = max(1e-4, time.perf_counter() - t_step0)
            step_times.append(dt)
            if len(step_times) > 10:
                step_times.pop(0)

            if step % 2 == 0 or step == 1:
                avg_dt = sum(step_times) / len(step_times)
                tok_per_step = bx.numel()
                tok_sec = tok_per_step / avg_dt
                print(
                    f"[{tag}] Step {step:4d}/{steps} | {_format_loss_line(model, loss)} | "
                    f"BestVal: {best_val:.4f} | {avg_dt:.2f}s/step ({tok_sec:.0f} tok/s)",
                    flush=True,
                )

            if step % eval_interval == 0:
                cur_val = evaluate_val_loss(model, val_loader, device, batches=6, loop_limit=cur_loop_limit)
                ema_val = 0.7 * ema_val + 0.3 * cur_val
                can_rollback = (step > 150) and ((step - last_rollback_step) >= 100)
                if not can_rollback or ema_val <= best_val + 1.6:
                    if cur_val < best_val:
                        best_val = cur_val
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    if lr_reduced:
                        for g, blr in zip(optimizer.param_groups, base_lrs):
                            g["lr"] = blr
                        lr_reduced = False
                    if on_save is not None:
                        on_save(step, best_val)
                else:
                    last_rollback_step = step
                    print(f"[{tag}] Adaptive Rollback triggered at step {step} (EMA Val {ema_val:.4f} > {best_val:.4f} + 1.6)", flush=True)
                    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                    ema_val = best_val
                    for g, blr in zip(optimizer.param_groups, base_lrs):
                        g["lr"] = blr * 0.5
                    lr_reduced = True
                    for rx, ry in recent_batches[-4:]:
                        rx_d, ry_d = rx.to(device), ry.to(device)
                        half_b = max(1, rx_d.size(0) // 2)
                        for s_idx in range(0, rx_d.size(0), half_b):
                            optimizer.zero_grad()
                            with _amp_context(device):
                                _, r_loss = model(
                                    rx_d[s_idx : s_idx + half_b],
                                    targets=ry_d[s_idx : s_idx + half_b],
                                    loop_limit=cur_loop_limit,
                                )
                            r_loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
                            optimizer.step()
                    recent_batches.clear()
                    if str(device).startswith("cuda"):
                        torch.cuda.empty_cache()
    except KeyboardInterrupt:
        print(f"\n[{tag}] Interrupted at step {cur_step}, saving checkpoint...", flush=True)

    if on_save is not None:
        on_save(cur_step, best_val)
    return cur_step, best_val

def train_base_model(cfg: Config, tokenizer, data_dir: Path = None, steps: int = 200, device: str = "cpu"):
    cfg.ensure_dirs()
    target_dir = Path(data_dir) if data_dir is not None else cfg.base_data_dir
    ds = DynamicModuleDataset("base", target_dir, tokenizer)
    train_loader = BatchLoader([ds], cfg.max_seq_len, cfg.batch_size, split="train")
    val_loader = BatchLoader([ds], cfg.max_seq_len, cfg.batch_size, split="holdout")

    model = LeviathanOmniMoE(cfg).to(device)
    p_stats = model.count_parameters_exact()
    print(f"[Base] Model '{cfg.profile}': {p_stats['total']:,} total params | {p_stats['active']:,} active params/token")
    optimizer = MuonAdamW(model.parameters(), lr=cfg.lr, weight_decay=0.1)
    base_id = generate_base_id()
    start_step = 0

    if cfg.base_ckpt_file.exists():
        ckpt = torch.load(cfg.base_ckpt_file, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"], strict=False)
        base_id = ckpt.get("base_id", base_id)
        start_step = ckpt.get("step", 0)
        if "optimizer" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except Exception:
                pass
        print(f"[Base] Resumed {cfg.base_ckpt_file} (step={start_step}, base_id={base_id})")

    def save_fn(st, val_l):
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "config": cfg.to_dict(),
                "base_id": base_id,
                "step": start_step + st,
                "val_loss": val_l,
            },
            cfg.base_ckpt_file,
        )

    train_loop_with_rollback(model, optimizer, train_loader, val_loader, device, steps=steps, on_save=save_fn, tag="Base")
    tokenizer.save_codec()
    print(f"[Base] Saved foundation model to {cfg.base_ckpt_file} (base_id={base_id})")
    return cfg.base_ckpt_file

def distill_base_model(cfg: Config, tokenizer, logits_dir: Path = None, steps: int = 200, alpha: float = 0.7, temp: float = 2.0, device: str = "cpu"):
    cfg.ensure_dirs()
    t_dir = Path(logits_dir) if logits_dir is not None else cfg.distill_dir
    stream = iter(TeacherLogitsStream(t_dir, cfg.max_seq_len, cfg.batch_size))

    model = LeviathanOmniMoE(cfg).to(device)
    optimizer = MuonAdamW(model.parameters(), lr=cfg.lr, weight_decay=0.1)
    base_id = generate_base_id()
    start_step = 0

    if cfg.base_ckpt_file.exists():
        ckpt = torch.load(cfg.base_ckpt_file, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"], strict=False)
        base_id = ckpt.get("base_id", base_id)
        start_step = ckpt.get("step", 0)

    cur_step = 0
    try:
        for step in range(1, steps + 1):
            cur_step = step
            bx, by, t_ids, t_probs = next(stream)
            bx, by = bx.to(device), by.to(device)
            t_ids, t_probs = t_ids.to(device), t_probs.to(device)

            optimizer.zero_grad()
            logits, ce_loss = model(bx, targets=by)
            scaled_logits = logits / temp
            log_probs = F.log_softmax(scaled_logits, dim=-1)
            gathered_lp = log_probs.gather(-1, t_ids.clamp(0, cfg.vocab_size - 1))
            t_norm = t_probs / (t_probs.sum(dim=-1, keepdim=True) + 1e-8)
            kl_loss = -(t_norm * gathered_lp).sum(dim=-1).mean() * (temp * temp)
            total_loss = alpha * kl_loss + (1.0 - alpha) * ce_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step % 10 == 0 or step == 1:
                print(f"[Distill] Step {step:4d}/{steps} | Total: {total_loss.item():.4f} | KL: {kl_loss.item():.4f} | CE: {ce_loss.item():.4f}", flush=True)
    except KeyboardInterrupt:
        print(f"\n[Distill] Interrupted at step {cur_step}, saving...", flush=True)

    torch.save(
        {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "config": cfg.to_dict(),
            "base_id": base_id,
            "step": start_step + cur_step,
        },
        cfg.base_ckpt_file,
    )
    print(f"[Distill] Saved distilled foundation model to {cfg.base_ckpt_file} (base_id={base_id})")
    return cfg.base_ckpt_file

def upscale_model_weights(src_model_path: Path, target_profile: str, device: str = "cpu") -> Path:
    ckpt = torch.load(src_model_path, map_location="cpu", weights_only=True)
    src_cfg = Config.from_dict(ckpt["config"])
    dst_cfg = Config(profile=target_profile)
    dst_cfg.vocab_size = src_cfg.vocab_size
    dst_cfg.ternary = src_cfg.ternary
    dst_cfg.ensure_dirs()

    src_state = ckpt["model"]
    dst_model = LeviathanOmniMoE(dst_cfg)
    dst_ref = dst_model.state_dict()

    def copy_resized(src_t: torch.Tensor, dst_t: torch.Tensor, zero_tail_dim0: bool = False) -> torch.Tensor:
        out = dst_t.clone()
        slices = tuple(slice(0, min(s, d)) for s, d in zip(src_t.shape, dst_t.shape))
        if zero_tail_dim0:
            out.zero_()
        else:
            out.normal_(0.0, 1e-4)
        out[slices] = src_t[slices].to(out.dtype)
        return out

    layer_ratio = max(1, dst_cfg.n_layers // max(1, src_cfg.n_layers))
    new_state = {}
    for k, dst_v in dst_ref.items():
        if k.startswith("blocks."):
            parts = k.split(".")
            dst_idx = int(parts[1])
            src_idx = min(src_cfg.n_layers - 1, dst_idx // layer_ratio)
            is_inserted = (dst_idx % layer_ratio != 0) and (dst_idx // layer_ratio < src_cfg.n_layers)
            src_k = ".".join(["blocks", str(src_idx)] + parts[2:])
            if src_k in src_state:
                zero_init = is_inserted and ("out_proj.weight" in k or ".w2.weight" in k)
                new_state[k] = copy_resized(src_state[src_k], dst_v, zero_tail_dim0=zero_init)
            else:
                new_state[k] = dst_v.clone()
        elif k in src_state:
            new_state[k] = copy_resized(src_state[k], dst_v, zero_tail_dim0=False)
        else:
            new_state[k] = dst_v.clone()

    dst_model.load_state_dict(new_state)
    new_base_id = generate_base_id()
    out_path = dst_cfg.artifacts_dir / f"leviathan_base_{dst_cfg.profile}_upscaled.pt"
    torch.save(
        {
            "model": {k: v.detach().cpu() for k, v in dst_model.state_dict().items()},
            "config": dst_cfg.to_dict(),
            "base_id": new_base_id,
            "step": ckpt.get("step", 0),
            "upscaled_from": str(src_model_path),
        },
        out_path,
    )
    print(f"[Upscale] Scaled {src_cfg.profile} ({src_cfg.dim}d, {src_cfg.n_layers}L) -> {dst_cfg.profile} ({dst_cfg.dim}d, {dst_cfg.n_layers}L) -> {out_path}")
    return out_path

@torch.no_grad()
def compute_module_centroid(model: LeviathanOmniMoE, loader: BatchLoader, device: str, batches: int = 4) -> torch.Tensor:
    model.eval()
    vecs = []
    for _ in range(batches):
        try:
            bx, _ = loader.next_batch(device)
            _, _, hidden, _ = model(bx, return_hidden=True)
            vecs.append(hidden.mean(dim=(0, 1)).detach().cpu())
        except Exception:
            break
    model.train()
    if not vecs:
        return torch.zeros(model.cfg.dim, dtype=torch.float32)
    c = torch.stack(vecs, dim=0).mean(dim=0)
    return F.normalize(c, dim=0)

def train_isolated_module(cfg: Config, tokenizer, module_name: str, data_dir: Path = None, base_model_path: Path = None, steps: int = 150, device: str = "cpu") -> Path:
    cfg.ensure_dirs()
    base_path = Path(base_model_path) if base_model_path is not None else cfg.base_ckpt_file
    if not base_path.exists():
        raise RuntimeError(f"Base model not found at {base_path}. Run --mode train-base or --mode distill-base first.")

    ckpt = torch.load(base_path, map_location=device, weights_only=True)
    parent_base_id = ckpt.get("base_id", "unknown")
    model = LeviathanOmniMoE(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=False)

    mod_dir = Path(data_dir) if data_dir is not None else (cfg.data_dir / module_name)
    ds = DynamicModuleDataset(module_name, mod_dir, tokenizer)
    train_loader = BatchLoader([ds], cfg.max_seq_len, cfg.batch_size, split="train")
    val_loader = BatchLoader([ds], cfg.max_seq_len, cfg.batch_size, split="holdout")

    for p in model.parameters():
        p.requires_grad = False
    for blk in model.blocks:
        for p in blk.moe.experts[0].parameters():
            p.requires_grad = True
        mask = torch.zeros(cfg.num_experts, dtype=torch.bool)
        mask[0] = True
        blk.moe.active_expert_mask = mask

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = MuonAdamW(trainable_params, lr=cfg.lr * 3.0, weight_decay=0.05)

    out_path = cfg.artifacts_dir / f"module_{cfg.profile}_{module_name}.pt"
    if out_path.exists():
        m_ckpt = torch.load(out_path, map_location=device, weights_only=True)
        if m_ckpt.get("parent_base_id") == parent_base_id:
            for bi, blk in enumerate(model.blocks):
                blk.moe.experts[0].load_state_dict(m_ckpt["expert_layers"][bi])
            print(f"[Module:{module_name}] Resumed existing module weights compatible with base_id={parent_base_id}")

    def extract_expert_weights():
        return [{k: v.detach().cpu().clone() for k, v in blk.moe.experts[0].state_dict().items()} for blk in model.blocks]

    def save_fn(st, val_l):
        centroid = compute_module_centroid(model, val_loader, device, batches=2)
        torch.save(
            {
                "module_name": module_name,
                "profile": cfg.profile,
                "parent_base_id": parent_base_id,
                "expert_layers": extract_expert_weights(),
                "centroid": centroid,
                "step": st,
                "val_loss": val_l,
            },
            out_path,
        )

    train_loop_with_rollback(model, optimizer, train_loader, val_loader, device, steps=steps, on_save=save_fn, tag=f"Module:{module_name}")
    tokenizer.save_codec()
    print(f"[Module:{module_name}] Saved isolated module to {out_path}")
    return out_path

def dare_ties_merge_deltas(deltas: list, drop_rate: float = 0.5, trim_density: float = 0.2) -> dict:
    merged = {}
    keys = list(deltas[0].keys())
    for k in keys:
        tensors = [d[k].float() for d in deltas]
        if len(tensors) == 1:
            merged[k] = tensors[0]
            continue
        dare_list = []
        for t in tensors:
            mask = (torch.rand_like(t) > drop_rate).float()
            rescaled = (t * mask) / max(1e-4, 1.0 - drop_rate)
            dare_list.append(rescaled)

        stacked = torch.stack(dare_list, dim=0)
        flat = stacked.view(stacked.size(0), -1)
        k_keep = max(1, int(flat.size(1) * trim_density))
        thresh = torch.topk(flat.abs(), k_keep, dim=1).values[:, -1:].clamp(min=1e-8)
        trimmed = torch.where(flat.abs() >= thresh, flat, torch.zeros_like(flat))

        elected_sign = torch.sign(trimmed.sum(dim=0, keepdim=True))
        aligned = torch.where(torch.sign(trimmed) == elected_sign, trimmed, torch.zeros_like(trimmed))
        count = (aligned != 0).sum(dim=0).clamp(min=1).float()
        merged[k] = (aligned.sum(dim=0) / count).view_as(tensors[0])
    return merged

def assemble_modules(
    cfg: Config,
    tokenizer,
    modules_arg: str = "all",
    merge_mode: str = "hybrid",
    ties_modules_arg: str = None,
    base_model_path: Path = None,
    calibrate_steps: int = 0,
    allow_incompatible: bool = False,
    device: str = "cpu",
) -> Path:
    cfg.ensure_dirs()
    base_path = Path(base_model_path) if base_model_path is not None else cfg.base_ckpt_file
    if not base_path.exists():
        raise RuntimeError(f"Base model not found at {base_path}.")

    ckpt = torch.load(base_path, map_location="cpu", weights_only=True)
    base_id = ckpt.get("base_id", "unknown")

    if modules_arg.strip().lower() == "all":
        mod_files = sorted(cfg.artifacts_dir.glob(f"module_{cfg.profile}_*.pt"))
    else:
        names = [m.strip() for m in modules_arg.split(",") if m.strip()]
        mod_files = [cfg.artifacts_dir / f"module_{cfg.profile}_{n}.pt" for n in names]

    loaded_mods = []
    mismatched = []
    for mf in mod_files:
        if not mf.exists():
            print(f"[Assemble] Warning: module file {mf} not found, skipping.")
            continue
        m_blob = torch.load(mf, map_location="cpu", weights_only=True)
        m_parent = m_blob.get("parent_base_id", "unknown")
        m_name = m_blob.get("module_name", mf.stem)
        if base_id != "unknown" and m_parent != "unknown" and m_parent != base_id:
            mismatched.append((m_name, m_parent, base_id))
        loaded_mods.append(m_blob)

    if mismatched and not allow_incompatible:
        lines = [f"  - module '{n}': parent_base_id={p}, base={b}" for n, p, b in mismatched]
        raise RuntimeError(
            "Refusing to assemble modules trained on a different base generation. "
            "Pass allow_incompatible=True (CLI: --allow-incompatible) to override.\n"
            + "\n".join(lines)
        )
    elif mismatched:
        for n, p, b in mismatched:
            print(f"[Assemble] Warning (allow_incompatible): module '{n}' parent_base_id ({p}) differs from base ({b}).")

    if not loaded_mods:
        raise RuntimeError("No valid module checkpoints found to assemble.")

    model = LeviathanOmniMoE(cfg)
    model.load_state_dict(ckpt["model"], strict=False)

    ties_list = []
    moe_list = []
    if merge_mode == "ties":
        ties_list = loaded_mods
    elif merge_mode == "moe":
        moe_list = loaded_mods
    else:
        if ties_modules_arg:
            wanted_ties = {x.strip() for x in ties_modules_arg.split(",") if x.strip()}
            for m in loaded_mods:
                if m["module_name"] in wanted_ties:
                    ties_list.append(m)
                else:
                    moe_list.append(m)
        else:
            for m in loaded_mods:
                if len(ties_list) < min(4, max(1, len(loaded_mods) // 2)):
                    ties_list.append(m)
                else:
                    moe_list.append(m)

    if len(ties_list) > 5:
        print(f"[Assemble] Warning: merging {len(ties_list)} modules via DARE-TIES into a single trunk may cause weight interference.")

    if ties_list:
        for bi, blk in enumerate(model.blocks):
            shared_sd = blk.moe.shared.state_dict()
            deltas = []
            for m in ties_list:
                exp_sd = m["expert_layers"][bi]
                deltas.append({k: exp_sd[k].float() - shared_sd[k].float() for k in shared_sd})
            merged_delta = dare_ties_merge_deltas(deltas)
            blk.moe.shared.load_state_dict({k: shared_sd[k].float() + 0.5 * merged_delta[k] for k in shared_sd})

    if moe_list:
        while len(moe_list) > cfg.num_experts:
            best_pair = (0, 1)
            best_sim = -2.0
            for i in range(len(moe_list)):
                for j in range(i + 1, len(moe_list)):
                    sim = F.cosine_similarity(moe_list[i]["centroid"], moe_list[j]["centroid"], dim=0).item()
                    if sim > best_sim:
                        best_sim = sim
                        best_pair = (i, j)
            i, j = best_pair
            m1, m2 = moe_list[i], moe_list[j]
            merged_layers = []
            for bi in range(len(model.blocks)):
                d1 = m1["expert_layers"][bi]
                d2 = m2["expert_layers"][bi]
                merged_layers.append({k: 0.5 * (d1[k].float() + d2[k].float()) for k in d1})
            combined = {
                "module_name": f"{m1['module_name']}+{m2['module_name']}",
                "centroid": F.normalize(m1["centroid"] + m2["centroid"], dim=0),
                "expert_layers": merged_layers,
            }
            moe_list = [m for idx, m in enumerate(moe_list) if idx not in (i, j)] + [combined]

        for slot_idx, m in enumerate(moe_list):
            centroid = m["centroid"].float()
            for bi, blk in enumerate(model.blocks):
                blk.moe.experts[slot_idx].load_state_dict(m["expert_layers"][bi])
                with torch.no_grad():
                    blk.moe.router.weight[slot_idx].copy_(centroid)

    model = model.to(device)
    if calibrate_steps > 0:
        all_ds = [DynamicModuleDataset(n, p, tokenizer) for n, p in discover_all_modules(cfg.data_dir).items()]
        if all_ds:
            cal_loader = BatchLoader(all_ds, cfg.max_seq_len, cfg.batch_size, split="train")
            for p in model.parameters():
                p.requires_grad = False
            for blk in model.blocks:
                for p in blk.moe.router.parameters():
                    p.requires_grad = True
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
            for _ in range(calibrate_steps):
                bx, by = cal_loader.next_batch(device)
                opt.zero_grad()
                _, loss = model(bx, targets=by)
                loss.backward()
                opt.step()

    out_path = cfg.hybrid_ckpt_file if merge_mode == "hybrid" else (cfg.merged_ckpt_file if merge_mode == "ties" else cfg.assembled_ckpt_file)
    torch.save(
        {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": cfg.to_dict(),
            "base_id": base_id,
            "merge_mode": merge_mode,
            "modules": [m["module_name"] for m in loaded_mods],
        },
        out_path,
    )
    print(f"[Assemble] Built {merge_mode} model ({[m['module_name'] for m in loaded_mods]}) -> {out_path}")
    return out_path

def finetune_assembled_model(cfg: Config, tokenizer, model_path: Path, target_module: str = None, steps: int = 100, l2_lambda: float = 1e-4, device: str = "cpu") -> Path:
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model = LeviathanOmniMoE(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    anchor_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}

    all_mods = discover_all_modules(cfg.data_dir)
    if target_module and target_module in all_mods:
        primary_ds = [DynamicModuleDataset(target_module, all_mods[target_module], tokenizer)]
        replay_ds = [DynamicModuleDataset(n, p, tokenizer) for n, p in all_mods.items() if n != target_module]
    else:
        primary_ds = [DynamicModuleDataset(n, p, tokenizer) for n, p in all_mods.items()]
        replay_ds = []

    primary_loader = BatchLoader(primary_ds, cfg.max_seq_len, max(1, int(cfg.batch_size * 0.8)) if replay_ds else cfg.batch_size, split="train")
    replay_loader = BatchLoader(replay_ds, cfg.max_seq_len, max(1, cfg.batch_size - primary_loader.batch_size), split="train") if replay_ds else None

    optimizer = MuonAdamW(model.parameters(), lr=cfg.lr * 0.5, weight_decay=0.05)
    for step in range(1, steps + 1):
        px, py = primary_loader.next_batch(device)
        if replay_loader is not None:
            rx, ry = replay_loader.next_batch(device)
            bx = torch.cat([px, rx], dim=0)
            by = torch.cat([py, ry], dim=0)
        else:
            bx, by = px, py

        optimizer.zero_grad()
        _, ce_loss = model(bx, targets=by)
        l2_pen = 0.0
        for name, param in model.named_parameters():
            if param.requires_grad and name in anchor_weights:
                l2_pen = l2_pen + (param - anchor_weights[name]).pow(2).mean()
        loss = ce_loss + l2_lambda * l2_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 10 == 0 or step == 1:
            print(f"[Finetune-Assembled] Step {step:4d}/{steps} | {_format_loss_line(model, loss)}", flush=True)

    ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(ckpt, model_path)
    print(f"[Finetune-Assembled] Updated {model_path}")
    return model_path

def run_grpo_rlvr(cfg: Config, tokenizer, model_path: Path, steps: int = 50, group_size: int = 4, device: str = "cpu") -> Path:
    from trench.core.arena import compute_rlvr_reward, split_prompt_and_reference, synthesize_hallucination_trap, verify_python_code

    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model = LeviathanOmniMoE(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    optimizer = MuonAdamW(model.parameters(), lr=cfg.lr * 0.25, weight_decay=0.01)

    all_mods = discover_all_modules(cfg.data_dir)
    pool = []
    for n, p in all_mods.items():
        ds = DynamicModuleDataset(n, p, tokenizer)
        pool.extend(ds.collect_holdout_texts(max_items=32))
    text_pool = [item["text"] for item in pool if item.get("type") == "text"]
    if not text_pool:
        raise RuntimeError("No text samples available for GRPO rollouts.")

    rollout_cache = {}
    stop_seqs = [tokenizer.encode("</python>"), tokenizer.encode("</tool>")]

    for step in range(1, steps + 1):
        raw = random.choice(text_pool)
        prompt, ref = split_prompt_and_reference(raw)
        is_trap = (random.random() < 0.2)
        if is_trap:
            prompt = synthesize_hallucination_trap(prompt[:200])

        prefix = f"<|user|>{prompt}<|endoftext|><|assistant|>"
        p_ids = torch.tensor([tokenizer.encode(prefix)], dtype=torch.long, device=device)[:, -cfg.max_seq_len :]
        p_len = p_ids.size(1)

        completions = []
        rewards = []
        for g_idx in range(group_size):
            cache_key = (prompt[:96], g_idx)
            if cache_key in rollout_cache and random.random() < 0.3:
                full_ids, reward = rollout_cache[cache_key]
                full_ids = full_ids.to(device)
            else:
                gen_ids = model.generate(p_ids, max_new_tokens=96, temperature=0.85, top_k=40, stop_sequences=stop_seqs, update_titans=False)
                out_txt = tokenizer.decode(gen_ids[0, p_len:], skip_special_tokens=False)
                if "<python>" in out_txt and "</python>" in out_txt:
                    code_snip = out_txt.split("<python>", 1)[1].split("</python>", 1)[0].strip()
                    py_ok = verify_python_code(code_snip)
                    obs = f"<|tool_result|>{{\"status\": \"ok\", \"score\": {py_ok}}}<|endoftext|><|assistant|>"
                    cont_in = torch.cat([gen_ids, torch.tensor([tokenizer.encode(obs)], dtype=torch.long, device=device)], dim=1)[:, -cfg.max_seq_len :]
                    gen_ids = model.generate(cont_in, max_new_tokens=64, temperature=0.75, top_k=40, update_titans=False)
                    out_txt = tokenizer.decode(gen_ids[0, p_len:], skip_special_tokens=False)

                reward = compute_rlvr_reward(prompt, out_txt, reference=ref, is_trap=is_trap)
                len_penalty = 0.001 * max(0, gen_ids.size(1) - p_len - 80)
                reward = reward - len_penalty
                full_ids = gen_ids
                rollout_cache[cache_key] = (full_ids.detach().cpu(), reward)

            completions.append(full_ids)
            rewards.append(reward)

        r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
        if r_tensor.std().item() < 1e-4:
            print(f"[DAPO-GRPO] Step {step:3d}/{steps} | Dynamic skip (zero reward variance: {r_tensor.mean().item():.3f})", flush=True)
            continue

        advs = (r_tensor - r_tensor.mean()) / (r_tensor.std() + 1e-6)
        optimizer.zero_grad()
        total_pg = 0.0
        valid_g = 0
        for f_ids, adv in zip(completions, advs):
            if f_ids.size(1) <= p_len + 1:
                continue
            logits, _ = model(f_ids[:, :-1])
            lp = F.log_softmax(logits[:, p_len - 1 :, :], dim=-1)
            target_toks = f_ids[:, p_len:]
            tok_lp = lp.gather(-1, target_toks.unsqueeze(-1)).squeeze(-1)
            total_pg = total_pg - (tok_lp.sum() / float(cfg.max_seq_len)) * adv
            valid_g += 1

        if valid_g > 0 and isinstance(total_pg, torch.Tensor):
            (total_pg / valid_g).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            print(f"[DAPO-GRPO] Step {step:3d}/{steps} | MeanReward: {r_tensor.mean().item():.3f} | Std: {r_tensor.std().item():.3f}", flush=True)

    ckpt["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(ckpt, model_path)
    print(f"[DAPO-GRPO] Saved RLVR-optimized weights to {model_path}")
    return model_path

def promote_to_new_base(cfg: Config, model_path: Path, generation_name: str = "v2") -> Path:
    cfg.ensure_dirs()
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    new_base_id = generate_base_id()
    out_path = cfg.artifacts_dir / f"leviathan_base_{cfg.profile}_{generation_name}.pt"
    torch.save(
        {
            "model": ckpt["model"],
            "config": ckpt.get("config", cfg.to_dict()),
            "base_id": new_base_id,
            "promoted_from": str(model_path),
            "generation_name": generation_name,
        },
        out_path,
    )
    print(f"[Promote-Base] Promoted {model_path} -> {out_path} (new base_id={new_base_id})")
    return out_path