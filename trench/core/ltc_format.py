import re
import sys
import json
import mmap
import time
import struct
import threading
import subprocess
import tempfile
import warnings
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np
import torch
from trench.core.config import Config
from trench.core.model import LeviathanOmniMoE

LTC_MAGIC = b"LTC1\x00\x00\x00\x00"
ALIGN_BYTES = 64

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

if HAS_NUMBA:
    @njit(fastmath=True)
    def _numba_unpack_t158(packed_u8, numel):
        out = np.empty(numel, dtype=np.float32)
        powers = np.array([1, 3, 9, 27, 81], dtype=np.int32)
        idx = 0
        for b in packed_u8:
            val = int(b)
            for p in range(5):
                if idx >= numel:
                    break
                trit = (val // powers[p]) % 3 - 1
                out[idx] = float(trit)
                idx += 1
        return out

def align_offset(offset: int, align: int = ALIGN_BYTES) -> int:
    rem = offset % align
    return offset if rem == 0 else (offset + (align - rem))

def choose_dynamic_quant(tensor_name: str, tensor: torch.Tensor, profile_quant: str) -> str:
    if profile_quant in ("BF16", "FP16", "Q8_0", "INT4", "T1_58"):
        if tensor.ndim < 2 or tensor.numel() < 256:
            return "FP16"
        return profile_quant
    if tensor.ndim < 2 or tensor.numel() < 256:
        return "FP16"
    low = tensor_name.lower()
    if any(k in low for k in ("tok_emb", "lm_head", "router", "norm", "gate", "log_decay", "engram")):
        return "Q8_0" if profile_quant == "UD-Q8" else "FP16"
    if "moe.shared" in low or "mixer" in low:
        return "Q8_0"
    if "moe.experts" in low:
        return "Q8_0" if profile_quant == "UD-Q8" else "INT4"
    return "Q8_0"

def quantize_tensor_for_ltc(tensor: torch.Tensor, qtype: str, group_size: int = 64):
    t = tensor.detach().cpu().contiguous()
    shape = list(t.shape)
    numel = t.numel()

    if qtype == "BF16":
        raw_u16 = t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
        return raw_u16, b"", shape, numel, "BF16"

    if qtype == "FP16":
        raw_f16 = t.to(torch.float16).numpy().tobytes()
        return raw_f16, b"", shape, numel, "FP16"

    flat = t.float().view(-1)
    if qtype == "T1_58":
        scale = float(flat.abs().mean().clamp(min=1e-6).item())
        trits = torch.round(flat / scale).clamp(-1, 1).to(torch.int32) + 1
        pad = (5 - (numel % 5)) % 5
        if pad > 0:
            trits = torch.cat([trits, torch.ones(pad, dtype=torch.int32)])
        grouped = trits.view(-1, 5).numpy().astype(np.uint8)
        packed = (
            grouped[:, 0]
            + grouped[:, 1] * 3
            + grouped[:, 2] * 9
            + grouped[:, 3] * 27
            + grouped[:, 4] * 81
        ).astype(np.uint8)
        sc_bytes = np.array([scale], dtype=np.float16).tobytes()
        return packed.tobytes(), sc_bytes, shape, numel, "T1_58"

    pad = (group_size - (numel % group_size)) % group_size
    if pad > 0:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.float32)])
    grouped = flat.view(-1, group_size)

    if qtype == "Q8_0":
        scales = grouped.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        q_i8 = torch.round(grouped / scales).clamp(-127, 127).to(torch.int8).numpy()
        sc_f16 = scales.squeeze(1).to(torch.float16).numpy()
        return q_i8.tobytes(), sc_f16.tobytes(), shape, numel, "Q8_0"

    scales = grouped.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
    q_u8 = (torch.round(grouped / scales).clamp(-8, 7).to(torch.int8) + 8).to(torch.uint8)
    nibbles = ((q_u8[:, 1::2] << 4) | q_u8[:, 0::2]).numpy()
    sc_f16 = scales.squeeze(1).to(torch.float16).numpy()
    return nibbles.tobytes(), sc_f16.tobytes(), shape, numel, "INT4"

def dequantize_from_mmap(mm_buf, meta: dict, group_size: int = 64) -> torch.Tensor:
    qtype = meta["quant_type"]
    shape = meta["shape"]
    numel = meta["numel"]
    d_off = meta["data_offset"]
    d_len = meta["data_bytes"]
    s_off = meta["scale_offset"]
    s_len = meta["scale_bytes"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if qtype == "BF16":
            t = torch.frombuffer(mm_buf, dtype=torch.bfloat16, count=numel, offset=d_off)
            return t.float().view(*shape)
        if qtype == "FP16":
            t = torch.frombuffer(mm_buf, dtype=torch.float16, count=numel, offset=d_off)
            return t.float().view(*shape)

    data_view = np.frombuffer(mm_buf, dtype=np.uint8, count=d_len, offset=d_off)

    sc_f16 = np.frombuffer(mm_buf, dtype=np.float16, count=s_len // 2, offset=s_off).astype(np.float32)

    if qtype == "T1_58":
        scale = float(sc_f16[0]) if sc_f16.size > 0 else 1.0
        if HAS_NUMBA:
            arr = _numba_unpack_t158(data_view, numel) * scale
            return torch.from_numpy(arr).view(*shape)
        vals = data_view.astype(np.int32)
        t0 = (vals % 3) - 1
        t1 = ((vals // 3) % 3) - 1
        t2 = ((vals // 9) % 3) - 1
        t3 = ((vals // 27) % 3) - 1
        t4 = ((vals // 81) % 3) - 1
        unpacked = np.stack([t0, t1, t2, t3, t4], axis=1).reshape(-1)[:numel].astype(np.float32) * scale
        return torch.from_numpy(unpacked).view(*shape)

    if qtype == "Q8_0":
        q_i8 = data_view.view(np.int8).reshape(-1, group_size).astype(np.float32)
        restored = (q_i8 * sc_f16[:, None]).reshape(-1)[:numel]
        return torch.from_numpy(restored).view(*shape)

    nib = data_view.reshape(-1, group_size // 2)
    lo = (nib & 0x0F).astype(np.int8) - 8
    hi = ((nib >> 4) & 0x0F).astype(np.int8) - 8
    unpacked = np.stack([lo, hi], axis=2).reshape(-1, group_size).astype(np.float32)
    restored = (unpacked * sc_f16[:, None]).reshape(-1)[:numel]
    return torch.from_numpy(restored).view(*shape)

def export_to_ltc(model_path: Path, tokenizer, quant: str = "UD-Q4", out_path: Path = None) -> Path:
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    cfg_dict = ckpt.get("config", {})
    cfg = Config.from_dict(cfg_dict) if cfg_dict else Config(profile="very_low")
    state = ckpt["model"]

    tokenizer.ensure_loaded()
    tok_json_str = tokenizer.tokenizer_path.read_text(encoding="utf-8") if tokenizer.tokenizer_path.exists() else "{}"

    tensor_blobs = []
    manifest_tensors = []
    cur_offset = 0

    for name, tensor in state.items():
        qtype = choose_dynamic_quant(name, tensor, quant)
        d_bytes, s_bytes, shape, numel, final_q = quantize_tensor_for_ltc(tensor, qtype)

        cur_offset = align_offset(cur_offset, ALIGN_BYTES)
        d_off = cur_offset
        cur_offset += len(d_bytes)

        s_off = 0
        if len(s_bytes) > 0:
            cur_offset = align_offset(cur_offset, ALIGN_BYTES)
            s_off = cur_offset
            cur_offset += len(s_bytes)

        manifest_tensors.append(
            {
                "name": name,
                "shape": shape,
                "numel": numel,
                "quant_type": final_q,
                "data_offset": d_off,
                "data_bytes": len(d_bytes),
                "scale_offset": s_off,
                "scale_bytes": len(s_bytes),
            }
        )
        tensor_blobs.append((d_off, d_bytes, s_off, s_bytes))

    manifest = {
        "format": "LTC1",
        "quant_profile": quant,
        "config": cfg.to_dict(),
        "base_id": ckpt.get("base_id", "unknown"),
        "tokenizer_json": tok_json_str,
        "tensors": manifest_tensors,
        "tensor_count": len(manifest_tensors),
        "total_params": sum(m["numel"] for m in manifest_tensors),
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
    header_size = len(LTC_MAGIC) + 8 + len(manifest_bytes)
    base_data_offset = align_offset(header_size, ALIGN_BYTES)

    for entry in manifest_tensors:
        entry["data_offset"] += base_data_offset
        if entry["scale_bytes"] > 0:
            entry["scale_offset"] += base_data_offset

    manifest["tensors"] = manifest_tensors
    manifest_bytes = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
    while align_offset(len(LTC_MAGIC) + 8 + len(manifest_bytes), ALIGN_BYTES) != base_data_offset:
        manifest_bytes += b" "

    if out_path is None:
        clean_q = quant.lower().replace("-", "_")
        out_path = cfg.artifacts_dir / f"leviathan_{cfg.profile}_{clean_q}.ltc"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "wb") as f:
        f.write(LTC_MAGIC)
        f.write(struct.pack("<Q", len(manifest_bytes)))
        f.write(manifest_bytes)
        if f.tell() < base_data_offset:
            f.write(b"\x00" * (base_data_offset - f.tell()))
        for d_off, d_bytes, s_off, s_bytes in tensor_blobs:
            target_d = base_data_offset + d_off
            if f.tell() < target_d:
                f.write(b"\x00" * (target_d - f.tell()))
            f.write(d_bytes)
            if len(s_bytes) > 0:
                target_s = base_data_offset + s_off
                if f.tell() < target_s:
                    f.write(b"\x00" * (target_s - f.tell()))
                f.write(s_bytes)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[LTC-Export] Exported {model_path} -> {out_path} ({quant}, {size_mb:.2f} MB)")
    return out_path

def execute_agent_tool_call(raw_output: str, custom_tools: dict = None) -> str:
    if "<python>" in raw_output and "</python>" in raw_output:
        code = raw_output.split("<python>", 1)[1].split("</python>", 1)[0].strip()
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                tf.write(code)
                tmp_p = tf.name
            proc = subprocess.run([sys.executable, "-I", tmp_p], capture_output=True, text=True, timeout=5.0)
            Path(tmp_p).unlink(missing_ok=True)
            out_s = (proc.stdout or proc.stderr or "").strip()[:1024]
            return json.dumps({"status": "ok" if proc.returncode == 0 else "error", "output": out_s}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"status": "error", "output": str(e)}, ensure_ascii=False)

    if "<tool>" in raw_output and "</tool>" in raw_output:
        payload = raw_output.split("<tool>", 1)[1].split("</tool>", 1)[0].strip()
        try:
            call = json.loads(payload)
            t_name = str(call.get("name", ""))
            t_args = call.get("args", {})
            if custom_tools and t_name in custom_tools:
                res = custom_tools[t_name](**t_args) if isinstance(t_args, dict) else custom_tools[t_name](t_args)
                return json.dumps({"tool": t_name, "result": res}, ensure_ascii=False)
            return json.dumps({"tool": t_name, "status": "executed", "echo_args": t_args}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"status": "invalid_tool_json", "error": str(e)}, ensure_ascii=False)
    return ""

class TrenchModelRuntime:
    def __init__(self, model: LeviathanOmniMoE, tokenizer, device: str = "cpu", half_depth: bool = False, mmap_handle=None, file_handle=None):
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.half_depth = half_depth
        self._mmap = mmap_handle
        self._file = file_handle
        self.tools = {}

    def register_tool(self, name: str, fn):
        self.tools[name] = fn

    def generate_text(self, user_prompt: str, max_new_tokens: int = 192, temperature: float = 0.65, top_k: int = 40, max_tool_hops: int = 3) -> str:
        self.tokenizer.ensure_loaded()
        stop_seqs = [
            self.tokenizer.encode("</tool>"),
            self.tokenizer.encode("</python>"),
            self.tokenizer.encode("<|user|>"),
        ]
        if "<|assistant|>" in user_prompt:
            context_str = user_prompt
        else:
            context_str = f"<|user|>{user_prompt}<|endoftext|><|assistant|>"

        full_generated = []
        for _ in range(max_tool_hops + 1):
            p_ids = torch.tensor([self.tokenizer.encode(context_str)], dtype=torch.long, device=self.device)
            p_len = p_ids.size(1)

            out_ids = self.model.generate(
                p_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                stop_sequences=stop_seqs,
                half_depth=self.half_depth,
                update_titans=True,
            )
            step_txt = self.tokenizer.decode(out_ids[0, p_len:], skip_special_tokens=False)
            full_generated.append(step_txt)

            if ("</tool>" in step_txt or "</python>" in step_txt) and "<|endoftext|>" not in step_txt and "<|user|>" not in step_txt:
                tool_obs = execute_agent_tool_call(step_txt, custom_tools=self.tools)
                obs_block = f"<|endoftext|><|tool_result|>{tool_obs}<|endoftext|><|assistant|>"
                full_generated.append(obs_block)
                context_str = context_str + step_txt + obs_block
            else:
                break

        cleaned = "".join(full_generated)
        for cut_tag in ("<|user|>", "<|endoftext|>"):
            if cut_tag in cleaned:
                cleaned = cleaned.split(cut_tag, 1)[0]
        return cleaned.replace("<|assistant|>", "").strip()

    def close(self):
        if self._mmap is not None:
            try:
                self._mmap.close()
            except Exception:
                pass
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass

def load_model_or_ltc_runtime(model_path: Path, tokenizer, device: str = None, half_depth: bool = False) -> TrenchModelRuntime:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    if path.suffix.lower() == ".ltc":
        f = open(path, "rb")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        magic = mm[:8]
        if magic != LTC_MAGIC:
            mm.close()
            f.close()
            raise ValueError(f"Invalid LTC magic header in {path}")
        manifest_len = struct.unpack("<Q", mm[8:16])[0]
        manifest = json.loads(mm[16 : 16 + manifest_len].decode("utf-8"))
        for t_meta in manifest.get("tensors", []):
            end_d = t_meta["data_offset"] + t_meta["data_bytes"]
            end_s = (t_meta["scale_offset"] + t_meta["scale_bytes"]) if t_meta.get("scale_bytes", 0) > 0 else end_d
            if max(end_d, end_s) > mm.size():
                mm.close()
                f.close()
                raise ValueError(f"Truncated or corrupted .ltc file: {path}")
        cfg = Config.from_dict(manifest["config"])
        model = LeviathanOmniMoE(cfg)
        state = {}
        for t_meta in manifest["tensors"]:
            state[t_meta["name"]] = dequantize_from_mmap(mm, t_meta)
        model.load_state_dict(state, strict=False)
        print(f"[LTC-Runtime] Zero-copy mapped {path} (quant={manifest.get('quant_profile')}, device={device})")
        return TrenchModelRuntime(model, tokenizer, device=device, half_depth=half_depth, mmap_handle=mm, file_handle=f)

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg_dict = ckpt.get("config", {})
    cfg = Config.from_dict(cfg_dict) if cfg_dict else Config(profile="very_low")
    model = LeviathanOmniMoE(cfg)
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=False)
    elif "expert_layers" in ckpt:
        base_p = cfg.base_ckpt_file
        if base_p.exists():
            b_ckpt = torch.load(base_p, map_location="cpu", weights_only=True)
            model.load_state_dict(b_ckpt["model"], strict=False)
        for bi, blk in enumerate(model.blocks):
            blk.moe.experts[0].load_state_dict(ckpt["expert_layers"][bi])
        mask = torch.zeros(cfg.num_experts, dtype=torch.bool)
        mask[0] = True
        for blk in model.blocks:
            blk.moe.active_expert_mask = mask
    else:
        model.load_state_dict(ckpt, strict=False)

    print(f"[Runtime] Loaded {path} (profile={cfg.profile}, device={device})")
    return TrenchModelRuntime(model, tokenizer, device=device, half_depth=half_depth)

def serve_openai_api(runtime: TrenchModelRuntime, host: str = "0.0.0.0", port: int = 8080):
    lock = threading.Lock()

    class OpenAIHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/v1/models":
                payload = {
                    "object": "list",
                    "data": [{"id": "leviathan-omni", "object": "model", "owned_by": "trench"}],
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = body.get("messages", [])
                stream = bool(body.get("stream", False))
                max_toks = int(body.get("max_tokens", 192))
                temp = float(body.get("temperature", 0.65))

                parts = []
                for m in messages:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if role == "user":
                        parts.append(f"<|user|>{content}<|endoftext|>")
                    elif role == "assistant":
                        parts.append(f"<|assistant|>{content}<|endoftext|>")
                    elif role == "tool":
                        parts.append(f"<|tool_result|>{content}<|endoftext|>")
                    else:
                        parts.append(f"{content}<|endoftext|>")
                prompt_str = "".join(parts) + "<|assistant|>"

                with lock:
                    reply = runtime.generate_text(prompt_str, max_new_tokens=max_toks, temperature=temp)

                cid = f"chatcmpl-{int(time.time())}"
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    words = re.findall(r"\S+\s*", reply) or [reply]
                    for w in words:
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": "leviathan-omni",
                            "choices": [{"index": 0, "delta": {"content": w}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    done_chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": "leviathan-omni",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(done_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                else:
                    resp = {
                        "id": cid,
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": "leviathan-omni",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                    }
                    raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

        def log_message(self, format, *args):
            pass

    srv = ThreadingHTTPServer((host, port), OpenAIHandler)
    print(f"[LTC-Server] OpenAI-compatible API serving on http://{host}:{port}/v1/chat/completions")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()