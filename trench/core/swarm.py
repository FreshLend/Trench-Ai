import io
import os
import json
import time
import socket
import threading
import urllib.request
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import torch
from trench.core.config import Config
from trench.core.model import LeviathanOmniMoE, MuonAdamW
from trench.core.data import DynamicModuleDataset, BatchLoader, discover_all_modules
from trench.core.arena import run_full_exam

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080
DEFAULT_TOKEN = "trench_swarm_2026"
TARGET_ROUND_SEC = 15.0

def quantize_delta_int4(delta_dict: dict, group_size: int = 64) -> dict:
    packed = {}
    for k, tensor in delta_dict.items():
        t = tensor.detach().cpu().float().contiguous()
        orig_shape = list(t.shape)
        flat = t.view(-1)
        numel = flat.numel()
        pad = (group_size - (numel % group_size)) % group_size
        if pad > 0:
            flat = torch.cat([flat, torch.zeros(pad, dtype=torch.float32)])
        grouped = flat.view(-1, group_size)
        scales = grouped.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
        q = torch.round(grouped / scales).clamp(-8, 7).to(torch.int8) + 8
        q_u8 = q.to(torch.uint8)
        lo = q_u8[:, 0::2]
        hi = q_u8[:, 1::2]
        nibbles = (hi << 4) | lo
        packed[k] = {
            "shape": orig_shape,
            "numel": numel,
            "scales": scales.squeeze(1).to(torch.float16),
            "nibbles": nibbles,
        }
    return packed

def dequantize_delta_int4(packed_dict: dict, group_size: int = 64) -> dict:
    out = {}
    for k, entry in packed_dict.items():
        nibbles = entry["nibbles"]
        scales = entry["scales"].float().unsqueeze(1)
        lo = (nibbles & 0x0F).to(torch.int8) - 8
        hi = ((nibbles >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack([lo, hi], dim=2).view(nibbles.size(0), group_size)
        restored = (unpacked.float() * scales).view(-1)[: entry["numel"]]
        out[k] = restored.view(*entry["shape"])
    return out

def apply_rda_diloco_step(model: LeviathanOmniMoE, velocity: dict, delta: dict, alpha: float, outer_lr: float = 0.7, momentum: float = 0.9):
    state = model.state_dict()
    new_state = {}
    for k, w in state.items():
        if k not in delta:
            new_state[k] = w
            continue
        d = delta[k].to(w.device, dtype=torch.float32)
        w_f = w.float()
        w_norm = w_f.norm().clamp(min=1e-6)
        d_norm = d.norm().clamp(min=1e-8)
        direction = d / d_norm
        radial_step = min(d_norm.item(), (0.05 * w_norm).item())
        aligned_grad = direction * (radial_step * alpha)

        if k not in velocity:
            velocity[k] = torch.zeros_like(aligned_grad)
        v_prev = velocity[k]
        v_new = momentum * v_prev + aligned_grad
        velocity[k] = v_new
        nesterov_update = momentum * v_new + aligned_grad
        new_state[k] = (w_f + outer_lr * nesterov_update).to(w.dtype)
    model.load_state_dict(new_state)

def start_swarm_master(cfg: Config, tokenizer, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, token: str = DEFAULT_TOKEN):
    cfg.ensure_dirs()
    model = LeviathanOmniMoE(cfg)
    step = 0
    base_id = "swarm_init"
    if cfg.base_ckpt_file.exists():
        ckpt = torch.load(cfg.base_ckpt_file, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"], strict=False)
        step = ckpt.get("step", 0)
        base_id = ckpt.get("base_id", base_id)
        print(f"[Swarm-Master] Loaded checkpoint {cfg.base_ckpt_file} (step={step}, profile={cfg.profile})")

    all_mods = discover_all_modules(cfg.data_dir)
    ds_list = [DynamicModuleDataset(n, p, tokenizer) for n, p in all_mods.items()]
    val_loader = BatchLoader(ds_list, cfg.max_seq_len, min(4, cfg.batch_size), split="holdout")
    val_x, val_y = val_loader.next_batch("cpu")

    velocity = {}
    lock = threading.Lock()
    exam_running = False

    def background_exam(cur_step: int):
        nonlocal exam_running
        try:
            with lock:
                exam_copy = LeviathanOmniMoE(cfg)
                exam_copy.load_state_dict(model.state_dict())
            run_full_exam(exam_copy, tokenizer, cfg, device="cpu")
        except Exception as e:
            print(f"[Swarm-Master] Background exam warning: {e}")
        finally:
            exam_running = False

    class MasterHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("X-Token") != token:
                self.send_response(403)
                self.end_headers()
                return
            if self.path == "/weights":
                with lock:
                    buf = io.BytesIO()
                    fp16_weights = {k: v.cpu().half() for k, v in model.state_dict().items()}
                    torch.save(
                        {
                            "weights": fp16_weights,
                            "step": step,
                            "profile": cfg.profile,
                            "config": cfg.to_dict(),
                            "base_id": base_id,
                        },
                        buf,
                    )
                    payload = buf.getvalue()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except OSError:
                    pass

        def do_POST(self):
            nonlocal step, exam_running
            if self.headers.get("X-Token") != token:
                self.send_response(403)
                self.end_headers()
                return
            if self.path == "/push_delta":
                length = int(self.headers.get("Content-Length", 0))
                raw_bytes = self.rfile.read(length)
                blob = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
                worker = blob.get("worker", "unknown")
                base_step = blob.get("base_step", step)
                w_steps = int(blob.get("steps", 4))
                lag = max(0, step - base_step)

                if lag > 400:
                    self.send_response(200)
                    self.end_headers()
                    try:
                        self.wfile.write(b"STALE")
                    except OSError:
                        pass
                    return

                delta = dequantize_delta_int4(blob["delta_int4"])
                alpha = 0.25 / (1.0 + lag / 20.0)
                trigger_exam = False

                with lock:
                    model.eval()
                    with torch.no_grad():
                        _, loss_before = model(val_x, targets=val_y)
                    old_state = {k: v.clone() for k, v in model.state_dict().items()}
                    old_vel = {k: v.clone() for k, v in velocity.items()}

                    apply_rda_diloco_step(model, velocity, delta, alpha=alpha)
                    with torch.no_grad():
                        _, loss_after = model(val_x, targets=val_y)

                    if loss_after.item() <= loss_before.item() + 0.15:
                        prev_milestone = step // 50
                        step += w_steps
                        print(f"[Swarm-Master] +{w_steps} steps from {worker} (alpha={alpha:.3f}, lag={lag}) | Step: {step} | ValLoss: {loss_before:.4f} -> {loss_after:.4f}", flush=True)
                        torch.save(
                            {
                                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                                "config": cfg.to_dict(),
                                "base_id": base_id,
                                "step": step,
                            },
                            cfg.base_ckpt_file,
                        )
                        if step // 50 > prev_milestone and not exam_running:
                            exam_running = True
                            trigger_exam = True
                        reply = b"OK"
                    else:
                        model.load_state_dict(old_state)
                        velocity.clear()
                        velocity.update(old_vel)
                        print(f"[Swarm-Master] Rejected noisy delta from {worker} (ValLoss {loss_before:.4f} -> {loss_after:.4f})", flush=True)
                        reply = b"REJECTED"

                self.send_response(200)
                self.end_headers()
                try:
                    self.wfile.write(reply)
                except OSError:
                    pass

                if trigger_exam:
                    threading.Thread(target=background_exam, args=(step,), daemon=True).start()

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer((host, port), MasterHandler)
    print(f"[Swarm-Master] Listening on {host}:{port} | Profile: {cfg.profile}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\n[Swarm-Master] Stopped at step {step}. Saved to {cfg.base_ckpt_file}")
        server.server_close()

def start_swarm_worker(
    cfg: Config,
    tokenizer,
    urls: list,
    token: str = DEFAULT_TOKEN,
    module_name: str = None,
    threads: int = None,
    max_load: float = 1.0,
    batch_override: int = None,
):
    if threads and threads > 0:
        torch.set_num_threads(threads)
    max_load = max(0.05, min(1.0, float(max_load)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    worker_name = socket.gethostname()
    bs = batch_override if batch_override else cfg.batch_size

    if module_name:
        mod_dir = cfg.data_dir / module_name
        ds_list = [DynamicModuleDataset(module_name, mod_dir, tokenizer)]
    else:
        all_mods = discover_all_modules(cfg.data_dir)
        ds_list = [DynamicModuleDataset(n, p, tokenizer) for n, p in all_mods.items()]

    loader = BatchLoader(ds_list, cfg.max_seq_len, bs, split="train")
    model = LeviathanOmniMoE(cfg).to(device)
    local_steps = 4
    url_idx = 0
    clean_urls = [u.strip().rstrip("/") for u in urls if u.strip()]
    if not clean_urls:
        clean_urls = [f"http://127.0.0.1:{DEFAULT_PORT}"]

    print(f"[Swarm-Worker] {worker_name} | Device: {device} | Load: {int(max_load * 100)}% | URLs: {clean_urls}")

    while True:
        master_url = clean_urls[url_idx % len(clean_urls)]
        try:
            req = urllib.request.Request(f"{master_url}/weights", headers={"X-Token": token})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = torch.load(io.BytesIO(resp.read()), map_location=device, weights_only=True)

            base_w = {k: v.float() for k, v in data["weights"].items()}
            base_step = data.get("step", 0)
            model.load_state_dict(base_w, strict=False)

            if module_name:
                for p in model.parameters():
                    p.requires_grad = False
                for blk in model.blocks:
                    for p in blk.moe.experts[0].parameters():
                        p.requires_grad = True
                    mask = torch.zeros(cfg.num_experts, dtype=torch.bool)
                    mask[0] = True
                    blk.moe.active_expert_mask = mask
                trainable = [p for p in model.parameters() if p.requires_grad]
            else:
                for p in model.parameters():
                    p.requires_grad = True
                trainable = list(model.parameters())

            opt = MuonAdamW(trainable, lr=cfg.lr, weight_decay=0.1)
            t_round = time.time()
            last_loss = 0.0

            for s_idx in range(local_steps):
                t_step = time.time()
                bx, by = loader.next_batch(device)
                opt.zero_grad()
                _, loss = model(bx, targets=by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                last_loss = loss.item()
                step_dur = time.time() - t_step
                if max_load < 0.99 and step_dur > 0:
                    sleep_sec = step_dur * ((1.0 - max_load) / max_load)
                    time.sleep(min(5.0, sleep_sec))

            elapsed = max(0.1, time.time() - t_round)
            raw_delta = {}
            cur_sd = model.state_dict()
            for k in base_w:
                if not module_name or "moe.experts" in k:
                    raw_delta[k] = cur_sd[k].detach() - base_w[k]

            packed_delta = quantize_delta_int4(raw_delta)
            buf = io.BytesIO()
            torch.save(
                {
                    "delta_int4": packed_delta,
                    "steps": local_steps,
                    "worker": worker_name,
                    "base_step": base_step,
                },
                buf,
            )

            post = urllib.request.Request(f"{master_url}/push_delta", data=buf.getvalue(), headers={"X-Token": token})
            with urllib.request.urlopen(post, timeout=60) as resp:
                status = resp.read().decode("utf-8", errors="ignore")

            print(f"[{worker_name}] Round {local_steps} steps in {elapsed:.1f}s | Loss: {last_loss:.4f} | Master: {status}", flush=True)
            sec_per_step = elapsed / local_steps
            local_steps = max(2, min(64, int(TARGET_ROUND_SEC / max(0.05, sec_per_step))))

        except KeyboardInterrupt:
            print(f"\n[{worker_name}] Worker stopped by user.")
            break
        except Exception as e:
            print(f"[{worker_name}] Connection error on {master_url} ({e}), switching to backup node...", flush=True)
            url_idx += 1
            try:
                time.sleep(3)
            except KeyboardInterrupt:
                break

def start_inference_worker(model_path: Path, tokenizer, master_url: str, worker_port: int = 8091, token: str = DEFAULT_TOKEN):
    from trench.core.ltc_format import load_model_or_ltc_runtime

    runtime = load_model_or_ltc_runtime(model_path, tokenizer)
    host_ip = socket.gethostbyname(socket.gethostname())
    worker_url = f"http://{host_ip}:{worker_port}"
    active_tasks = 0
    task_lock = threading.Lock()

    class InfWorkerHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal active_tasks
            if self.headers.get("X-Token") != token:
                self.send_response(403)
                self.end_headers()
                return
            if self.path == "/generate":
                length = int(self.headers.get("Content-Length", 0))
                req_json = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = req_json.get("prompt", "")
                max_toks = int(req_json.get("max_tokens", 128))
                temp = float(req_json.get("temperature", 0.65))
                with task_lock:
                    active_tasks += 1
                try:
                    reply = runtime.generate_text(prompt, max_new_tokens=max_toks, temperature=temp)
                    out_bytes = json.dumps({"text": reply}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out_bytes)))
                    self.end_headers()
                    self.wfile.write(out_bytes)
                finally:
                    with task_lock:
                        active_tasks -= 1

        def log_message(self, format, *args):
            pass

    def heartbeat_loop():
        while True:
            try:
                payload = json.dumps({"url": worker_url, "load": active_tasks}).encode("utf-8")
                req = urllib.request.Request(f"{master_url.rstrip('/')}/register_worker", data=payload, headers={"X-Token": token})
                urllib.request.urlopen(req, timeout=5).read()
            except Exception:
                pass
            time.sleep(5)

    threading.Thread(target=heartbeat_loop, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", worker_port), InfWorkerHandler)
    print(f"[Inference-Worker] Running on {worker_url} -> Master {master_url}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()

def start_swarm_inference_router(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, token: str = DEFAULT_TOKEN):
    nodes = {}
    nodes_lock = threading.Lock()

    class RouterHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path == "/register_worker":
                if self.headers.get("X-Token") != token:
                    self.send_response(403)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", 0))
                info = json.loads(self.rfile.read(length).decode("utf-8"))
                with nodes_lock:
                    nodes[info["url"]] = {"load": info.get("load", 0), "last_seen": time.time()}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"REGISTERED")
                return

            if self.path in ("/v1/chat/completions", "/generate"):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if "messages" in body:
                    msgs = body["messages"]
                    prompt = "".join(
                        f"<|user|>{m['content']}<|endoftext|>" if m.get("role") == "user" else f"<|assistant|>{m['content']}<|endoftext|>"
                        for m in msgs
                    ) + "<|assistant|>"
                else:
                    prompt = body.get("prompt", "")

                while True:
                    with nodes_lock:
                        now = time.time()
                        alive = {u: d for u, d in nodes.items() if now - d["last_seen"] < 15.0}
                        nodes.clear()
                        nodes.update(alive)
                        if not alive:
                            chosen = None
                        else:
                            chosen = min(alive.items(), key=lambda item: item[1]["load"])[0]
                            nodes[chosen]["load"] += 1

                    if chosen is None:
                        self.send_response(503)
                        self.end_headers()
                        self.wfile.write(b"{\"error\": \"No active inference workers available\"}")
                        return

                    try:
                        fwd_data = json.dumps({
                            "prompt": prompt,
                            "max_tokens": body.get("max_tokens", 128),
                            "temperature": body.get("temperature", 0.65),
                        }).encode("utf-8")
                        req = urllib.request.Request(f"{chosen}/generate", data=fwd_data, headers={"X-Token": token})
                        with urllib.request.urlopen(req, timeout=120) as resp:
                            res_json = json.loads(resp.read().decode("utf-8"))

                        if self.path == "/v1/chat/completions":
                            oa_resp = {
                                "id": f"chatcmpl-{int(time.time())}",
                                "object": "chat.completion",
                                "model": "leviathan-swarm",
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": res_json["text"]}, "finish_reason": "stop"}],
                            }
                            out_b = json.dumps(oa_resp).encode("utf-8")
                        else:
                            out_b = json.dumps(res_json).encode("utf-8")

                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(out_b)))
                        self.end_headers()
                        self.wfile.write(out_b)
                        return
                    except Exception:
                        with nodes_lock:
                            nodes.pop(chosen, None)

        def log_message(self, format, *args):
            pass

    srv = ThreadingHTTPServer((host, port), RouterHandler)
    print(f"[Swarm-Router] Balancing inference requests on {host}:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()