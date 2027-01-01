import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

if HAS_NUMBA:
    @njit(fastmath=True)
    def _numba_deltanet_step_cpu(q, k, v, b_gate, w_gate, decay, state):
        B, H, D = q.shape
        out = np.zeros((B, H, D), dtype=np.float32)
        for bi in range(B):
            for hi in range(H):
                d_val = decay[hi]
                b_val = b_gate[bi, hi]
                w_val = w_gate[bi, hi]
                for i in range(D):
                    for j in range(D):
                        state[bi, hi, i, j] *= d_val
                for j in range(D):
                    pred = 0.0
                    for i in range(D):
                        pred += state[bi, hi, i, j] * k[bi, hi, i]
                    err = v[bi, hi, j] - b_val * pred
                    for i in range(D):
                        state[bi, hi, i, j] += w_val * k[bi, hi, i] * err
                for j in range(D):
                    acc = 0.0
                    for i in range(D):
                        acc += state[bi, hi, i, j] * q[bi, hi, i]
                    out[bi, hi, j] = acc
        return out

def leapquant_state(state: torch.Tensor) -> torch.Tensor:
    abs_max = state.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    scale = abs_max / 127.0
    q_state = torch.round(state / scale).clamp(-127.0, 127.0)
    return q_state * scale

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

class BitLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * (1.0 / math.sqrt(in_features)))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        scale = w.abs().mean().clamp(min=1e-5)
        w_tern = torch.round(w / scale).clamp(-1.0, 1.0) * scale
        w_eff = w + (w_tern - w).detach()
        x_scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
        x_q = torch.round(x / x_scale).clamp(-127.0, 127.0) * x_scale
        x_eff = x + (x_q - x).detach()
        return F.linear(x_eff, w_eff, self.bias)

def make_linear(in_f: int, out_f: int, bias: bool = False, ternary: bool = False) -> nn.Module:
    if ternary:
        return BitLinear(in_f, out_f, bias=bias)
    return nn.Linear(in_f, out_f, bias=bias)

def zeropower_gram_ns(A: torch.Tensor, steps: int = 3) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = A.dtype
    X = A.float() if A.dtype not in (torch.float32,) else A
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for it in range(steps):
        if it == 2:
            X = X / (X.norm() + 1e-7)
        G = X @ X.T
        B = b * G + c * (G @ G)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(orig_dtype)

class MuonAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 2e-4, weight_decay: float = 0.1, momentum: float = 0.95):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            mom = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                use_muon = p.ndim == 2 and min(p.shape) >= 128 and max(p.shape) <= 8192
                if use_muon:
                    if "buf_q" not in state:
                        state["buf_q"] = torch.zeros(p.shape, dtype=torch.int8, device=p.device)
                        state["buf_scale"] = torch.ones((p.size(0), 1), dtype=torch.float16, device=p.device)
                    buf = state["buf_q"].to(g.dtype) * state["buf_scale"].to(g.dtype)
                    buf.mul_(mom).add_(g)
                    new_scale = buf.abs().amax(dim=1, keepdim=True).clamp(min=1e-7) / 127.0
                    state["buf_q"].copy_(torch.round(buf / new_scale).clamp(-127, 127).to(torch.int8))
                    state["buf_scale"].copy_(new_scale.to(torch.float16))
                    nesterov_g = g.add(buf, alpha=mom)
                    g_orth = zeropower_gram_ns(nesterov_g, steps=3)
                    p.mul_(1.0 - lr * wd)
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    p.add_(g_orth, alpha=-lr * 1.5 * scale)
                else:
                    if "step" not in state:
                        state["step"] = 0
                        state["m"] = torch.zeros_like(g)
                        state["v"] = torch.zeros_like(g)
                    state["step"] += 1
                    m, v = state["m"], state["v"]
                    m.mul_(0.9).add_(g, alpha=0.1)
                    v.mul_(0.95).addcmul_(g, g, value=0.05)
                    mh = m / (1.0 - 0.9 ** state["step"])
                    vh = v / (1.0 - 0.95 ** state["step"])
                    p.mul_(1.0 - lr * wd)
                    eff_lr = (lr * 3.0) if p.ndim == 1 else lr
                    p.addcdiv_(mh, vh.sqrt().add_(1e-8), value=-eff_lr)

class EngramMemory(nn.Module):
    def __init__(self, buckets: int, engram_dim: int, model_dim: int, mode: str = "auto"):
        super().__init__()
        self.buckets = buckets
        self.engram_dim = engram_dim
        self.hot_size = max(1024, buckets // 5)

        if mode == "auto":
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                mode = "gpu" if vram_gb >= 40 else ("hybrid" if vram_gb >= 12 else "cpu")
            else:
                mode = "cpu"
        self.mode = mode

        self.table = nn.Embedding(buckets, engram_dim)
        nn.init.normal_(self.table.weight, 0.0, 0.01)
        if torch.cuda.is_available():
            try:
                self.table.weight.data = self.table.weight.data.pin_memory()
            except Exception:
                pass
        self.register_buffer("lfu_counts", torch.zeros(buckets, dtype=torch.int32), persistent=False)
        self.hot_cache = nn.Embedding(self.hot_size, engram_dim)
        nn.init.zeros_(self.hot_cache.weight)
        self.proj = nn.Linear(engram_dim * 2, model_dim, bias=False)
        self.gate = nn.Linear(model_dim, 1, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def _compute_hashes(self, input_ids: torch.Tensor):
        t = input_ids.size(1)
        prev1 = F.pad(input_ids[:, :-1], (1, 0), value=0) if t > 1 else torch.zeros_like(input_ids)
        prev2 = F.pad(input_ids[:, :-2], (2, 0), value=0) if t > 2 else torch.zeros_like(input_ids)
        h2 = ((input_ids * 1315423911) ^ (prev1 * 2654435761)).remainder(self.buckets)
        h3 = ((h2 * 97531) ^ (prev2 * 192837465)).remainder(self.buckets)
        return h2, h3

    def lookup_with_confidence(self, input_ids: torch.Tensor):
        h2, h3 = self._compute_hashes(input_ids)
        target_dev = input_ids.device

        if self.mode == "cpu" and target_dev.type == "cuda":
            if self.table.weight.device.type != "cpu":
                self.table = self.table.cpu()
            e2 = self.table(h2.cpu()).to(target_dev, non_blocking=True)
            e3 = self.table(h3.cpu()).to(target_dev, non_blocking=True)
        elif self.mode == "hybrid" and target_dev.type == "cuda":
            if self.table.weight.device.type != "cpu":
                self.table = self.table.cpu()
            hot_mask2 = h2 < self.hot_size
            hot_mask3 = h3 < self.hot_size
            e2 = torch.where(
                hot_mask2.unsqueeze(-1),
                self.hot_cache(h2.clamp(0, self.hot_size - 1)),
                self.table(h2.cpu()).to(target_dev, non_blocking=True),
            )
            e3 = torch.where(
                hot_mask3.unsqueeze(-1),
                self.hot_cache(h3.clamp(0, self.hot_size - 1)),
                self.table(h3.cpu()).to(target_dev, non_blocking=True),
            )
        else:
            if self.table.weight.device != target_dev:
                self.table = self.table.to(target_dev)
            e2 = self.table(h2)
            e3 = self.table(h3)

        if self.training:
            with torch.no_grad():
                flat_h = torch.cat([h2.reshape(-1), h3.reshape(-1)]).cpu()
                self.lfu_counts.index_add_(0, flat_h, torch.ones_like(flat_h, dtype=torch.int32))
                if self.mode == "hybrid" and target_dev.type == "cuda":
                    self.hot_cache.weight.data.copy_(self.table.weight.data[: self.hot_size].to(target_dev))

        comb = torch.cat([e2, e3], dim=-1)
        familiarity = comb.norm(dim=-1, keepdim=True)
        return self.proj(comb), familiarity

class ElasticTitansMemory(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        nn.init.normal_(self.w1.weight, 0.0, 0.01)
        nn.init.zeros_(self.w2.weight)
        self.register_buffer("anchor_w1", self.w1.weight.detach().clone(), persistent=False)
        self.register_buffer("anchor_w2", self.w2.weight.detach().clone(), persistent=False)
        self.register_buffer("mom_w1", torch.zeros_like(self.w1.weight), persistent=False)
        self.register_buffer("mom_w2", torch.zeros_like(self.w2.weight), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)))

    @torch.no_grad()
    def test_time_update(self, x: torch.Tensor, target_next: torch.Tensor, lr: float = 1e-3, elastic_lambda: float = 0.05):
        if x.size(1) < 2:
            return
        inp = x[:, :-1, :].detach()
        tgt = target_next[:, 1:, :].detach()
        with torch.enable_grad():
            w1_tmp = self.w1.weight.detach().requires_grad_(True)
            w2_tmp = self.w2.weight.detach().requires_grad_(True)
            pred = F.linear(F.silu(F.linear(inp, w1_tmp)), w2_tmp)
            surprise = F.mse_loss(pred, tgt)
            if surprise.item() > 0.05:
                reg = elastic_lambda * ((w1_tmp - self.anchor_w1).pow(2).mean() + (w2_tmp - self.anchor_w2).pow(2).mean())
                loss = surprise + reg
                g1, g2 = torch.autograd.grad(loss, [w1_tmp, w2_tmp])
                self.mom_w1.mul_(0.9).add_(g1, alpha=0.1)
                self.mom_w2.mul_(0.9).add_(g2, alpha=0.1)
                self.w1.weight.data.add_(self.mom_w1, alpha=-lr)
                self.w2.weight.data.add_(self.mom_w2, alpha=-lr)
                self.anchor_w1.mul_(0.995).add_(self.w1.weight.data, alpha=0.005)
                self.anchor_w2.mul_(0.995).add_(self.w2.weight.data, alpha=0.005)

    @torch.no_grad()
    def reset_session(self):
        self.w1.weight.copy_(self.anchor_w1)
        self.w2.weight.copy_(self.anchor_w2)
        self.mom_w1.zero_()
        self.mom_w2.zero_()

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0) -> torch.Tensor:
    d = x.size(-1)
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    t = x.size(2)
    c = cos[offset : offset + t].unsqueeze(0).unsqueeze(0)
    s = sin[offset : offset + t].unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)

class GatedDeltaNet2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg.dim
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.conv_kernel = 4
        self.short_conv = nn.Conv1d(cfg.dim, cfg.dim, kernel_size=self.conv_kernel, padding=self.conv_kernel - 1, groups=cfg.dim, bias=False)
        self.qkv = make_linear(cfg.dim, cfg.dim * 3, bias=False, ternary=cfg.ternary)
        self.b_proj = nn.Linear(cfg.dim, cfg.n_heads, bias=True)
        self.w_proj = nn.Linear(cfg.dim, cfg.n_heads, bias=True)
        self.log_decay = nn.Parameter(torch.linspace(-1.0, -3.5, cfg.n_heads))
        self.out_gate = make_linear(cfg.dim, cfg.dim, bias=False, ternary=cfg.ternary)
        self.out_proj = make_linear(cfg.dim, cfg.dim, bias=False, ternary=cfg.ternary)

    def _apply_causal_conv(self, x: torch.Tensor, cache: dict = None) -> torch.Tensor:
        B, T, D = x.shape
        xt = x.transpose(1, 2)
        if cache is not None:
            prev = cache.get("conv_buf")
            if prev is None:
                prev = torch.zeros((B, D, self.conv_kernel - 1), dtype=xt.dtype, device=xt.device)
            cat_x = torch.cat([prev, xt], dim=2)
            cache["conv_buf"] = cat_x[:, :, -(self.conv_kernel - 1) :].detach()
            y = F.conv1d(cat_x, self.short_conv.weight, bias=None, padding=0, groups=D)
            return F.silu(y.transpose(1, 2))
        y = self.short_conv(xt)[:, :, :T]
        return F.silu(y.transpose(1, 2))

    def _chunkwise_wy_parallel(self, q, k, v, b_gate, w_gate, decay, chunk_size: int = 64, init_state: torch.Tensor = None):
        B, H, T, D = q.shape
        pad_len = (chunk_size - (T % chunk_size)) % chunk_size
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            b_gate = F.pad(b_gate, (0, pad_len))
            w_gate = F.pad(w_gate, (0, pad_len))

        T_pad = q.size(2)
        num_chunks = T_pad // chunk_size
        qc = q.view(B, H, num_chunks, chunk_size, D)
        kc = k.view(B, H, num_chunks, chunk_size, D)
        vc = v.view(B, H, num_chunks, chunk_size, D)
        bc = b_gate.view(B, H, num_chunks, chunk_size)
        wc = w_gate.view(B, H, num_chunks, chunk_size)

        device = q.device
        idx = torch.arange(chunk_size, device=device, dtype=torch.float32)
        diff = idx[:, None] - idx[None, :]
        decay_h = decay.view(1, H, 1, 1)

        T_exp = (diff - 1).clamp(min=0).view(1, 1, chunk_size, chunk_size)
        T_mask = (diff > 0).float().view(1, 1, chunk_size, chunk_size)
        T_decay = (decay_h ** T_exp) * T_mask

        O_exp = diff.clamp(min=0).view(1, 1, chunk_size, chunk_size)
        O_mask = (diff >= 0).float().view(1, 1, chunk_size, chunk_size)
        O_decay = (decay_h ** O_exp) * O_mask

        d_pow_t = (decay.view(1, H, 1) ** idx.view(1, 1, chunk_size))
        d_pow_t1 = (decay.view(1, H, 1) ** (idx + 1).view(1, 1, chunk_size))
        d_pow_C_minus_r = (decay.view(1, H, 1) ** (chunk_size - 1 - idx).view(1, 1, chunk_size))
        d_pow_C = (decay.view(1, H, 1) ** chunk_size).view(1, H, 1, 1)

        if init_state is not None:
            state = init_state.to(q.dtype)
        else:
            state = torch.zeros((B, H, D, D), dtype=q.dtype, device=device)
        outs = []
        eye = torch.eye(chunk_size, device=device, dtype=q.dtype).view(1, 1, chunk_size, chunk_size)

        for ci in range(num_chunks):
            q_ch = qc[:, :, ci]
            k_ch = kc[:, :, ci]
            v_ch = vc[:, :, ci]
            b_ch = bc[:, :, ci]
            w_ch = wc[:, :, ci]

            KKT = torch.matmul(k_ch, k_ch.transpose(-1, -2))
            QKT = torch.matmul(q_ch, k_ch.transpose(-1, -2))

            T_mat = b_ch.unsqueeze(-1) * w_ch.unsqueeze(-2) * KKT * T_decay
            O_mat = w_ch.unsqueeze(-2) * QKT * O_decay

            A = eye + T_mat
            B_d = b_ch * d_pow_t

            K_state = torch.matmul(k_ch, state)
            RHS = v_ch - B_d.unsqueeze(-1) * K_state

            U = torch.linalg.solve_triangular(A, RHS, upper=False)

            Q_state = torch.matmul(q_ch, state)
            Y = d_pow_t1.unsqueeze(-1) * Q_state + torch.matmul(O_mat, U)
            outs.append(Y)

            weight_vec = d_pow_C_minus_r * w_ch
            weighted_U = weight_vec.unsqueeze(-1) * U
            state = d_pow_C * state + torch.matmul(k_ch.transpose(-1, -2), weighted_U)

        out = torch.cat(outs, dim=2)
        if pad_len > 0:
            out = out[:, :, :T, :]
        return out, state

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: dict = None, offset: int = 0):
        B, T, D = x.shape
        xc = self._apply_causal_conv(x, cache=cache)
        q, k, v = self.qkv(xc).view(B, T, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        v = F.silu(v)

        b_gate = torch.sigmoid(self.b_proj(xc)).transpose(1, 2)
        w_gate = torch.sigmoid(self.w_proj(xc)).transpose(1, 2)
        decay = torch.sigmoid(self.log_decay)

        if cache is not None and T == 1 and "state" in cache:
            state = cache["state"]
            q1 = q[:, :, 0]
            k1 = k[:, :, 0]
            v1 = v[:, :, 0]
            b1 = b_gate[:, :, 0].unsqueeze(-1)
            w1 = w_gate[:, :, 0].unsqueeze(-1)
            d1 = decay.view(1, self.n_heads, 1, 1)
            if HAS_NUMBA and x.device.type == "cpu" and not self.training:
                q_np = q1.contiguous().numpy().astype(np.float32)
                k_np = k1.contiguous().numpy().astype(np.float32)
                v_np = v1.contiguous().numpy().astype(np.float32)
                b_np = b_gate[:, :, 0].contiguous().numpy().astype(np.float32)
                w_np = w_gate[:, :, 0].contiguous().numpy().astype(np.float32)
                d_np = decay.detach().numpy().astype(np.float32)
                s_np = state.numpy().astype(np.float32)
                out_np = _numba_deltanet_step_cpu(q_np, k_np, v_np, b_np, w_np, d_np, s_np)
                state_new = torch.from_numpy(s_np)
                cache["state"] = state_new
                out = torch.from_numpy(out_np).unsqueeze(2)
            else:
                pred = (k1.unsqueeze(-2) @ state).squeeze(-2)
                err = v1 - b1 * pred
                state_new = state * d1 + k1.unsqueeze(-1) * (w1 * err).unsqueeze(-2)
                if not self.training:
                    state_new = leapquant_state(state_new)
                cache["state"] = state_new
                out = (q1.unsqueeze(-2) @ state_new).squeeze(-2).unsqueeze(2)
        else:
            init_state = cache.get("state") if cache is not None else None
            out, final_state = self._chunkwise_wy_parallel(
                q, k, v, b_gate, w_gate, decay,
                chunk_size=min(64, max(8, T)),
                init_state=init_state,
            )
            if cache is not None:
                cache["state"] = final_state if self.training else leapquant_state(final_state)

        merged = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(merged * torch.sigmoid(self.out_gate(xc)))

class SlidingWindowGQA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg.dim
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.window = cfg.sliding_window
        self.kv_quant = cfg.kv_quant

        self.q_proj = make_linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False, ternary=cfg.ternary)
        self.k_proj = make_linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False, ternary=cfg.ternary)
        self.v_proj = make_linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False, ternary=cfg.ternary)
        self.out_proj = make_linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False, ternary=cfg.ternary)

    def _quantize_kv(self, t: torch.Tensor):
        if self.kv_quant != "q8_0":
            return t, None
        sc = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q = torch.round(t / sc).clamp(-127, 127).to(torch.int8)
        return q, sc.to(torch.float16)

    def _dequantize_kv(self, q: torch.Tensor, sc, dtype):
        if sc is None:
            return q
        return q.to(dtype) * sc.to(dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: dict = None, offset: int = 0):
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin, offset=offset)
        k = apply_rope(k, cos, sin, offset=offset)

        if cache is not None:
            if "k" in cache:
                prev_k = self._dequantize_kv(cache["k"], cache.get("k_sc"), q.dtype)
                prev_v = self._dequantize_kv(cache["v"], cache.get("v_sc"), q.dtype)
                k = torch.cat([prev_k, k], dim=2)[:, :, -self.window :, :]
                v = torch.cat([prev_v, v], dim=2)[:, :, -self.window :, :]
            qk, ksc = self._quantize_kv(k)
            qv, vsc = self._quantize_kv(v)
            cache["k"], cache["k_sc"] = qk, ksc
            cache["v"], cache["v_sc"] = qv, vsc

        rep = self.n_heads // self.n_kv_heads
        if rep > 1:
            k_exp = k.repeat_interleave(rep, dim=1)
            v_exp = v.repeat_interleave(rep, dim=1)
        else:
            k_exp, v_exp = k, v

        if T > 1:
            total_k = k_exp.size(2)
            if self.window >= total_k and total_k == T:
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
            else:
                idx_q = torch.arange(total_k - T, total_k, device=x.device).unsqueeze(1)
                idx_k = torch.arange(total_k, device=x.device).unsqueeze(0)
                mask = (idx_k <= idx_q) & ((idx_q - idx_k) < self.window)
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)

        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D))

class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, ternary: bool = False):
        super().__init__()
        self.w1 = make_linear(dim, hidden, bias=False, ternary=ternary)
        self.w2 = make_linear(hidden, dim, bias=False, ternary=ternary)
        self.w3 = make_linear(dim, hidden, bias=False, ternary=ternary)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class FineGrainedMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = int(cfg.dim * 2)
        self.shared = SwiGLU(cfg.dim, hidden, ternary=cfg.ternary)
        self.experts = nn.ModuleList([SwiGLU(cfg.dim, hidden, ternary=cfg.ternary) for _ in range(cfg.num_experts)])
        self.router = nn.Linear(cfg.dim, cfg.num_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(cfg.num_experts), persistent=True)
        self.register_buffer("_step_counts", torch.zeros(cfg.num_experts), persistent=False)
        self._router_steps = 0
        self.top_k = min(cfg.top_k, cfg.num_experts)
        self.active_expert_mask = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        xf = x.view(-1, D)
        N = xf.size(0)
        out = self.shared(xf)
        raw_logits = self.router(xf)
        biased_logits = raw_logits + self.router_bias.unsqueeze(0)
        if self.active_expert_mask is not None:
            amask = self.active_expert_mask.to(biased_logits.device)
            biased_logits = biased_logits.masked_fill(~amask, -1e9)
            raw_logits = raw_logits.masked_fill(~amask, -1e9)

        _, topk_i = torch.topk(biased_logits, self.top_k, dim=-1)
        clean_probs = F.softmax(raw_logits, dim=-1)
        topk_p = clean_probs.gather(-1, topk_i)
        topk_p = topk_p / (topk_p.sum(dim=-1, keepdim=True) + 1e-8)

        if self.training and self.active_expert_mask is None:
            with torch.no_grad():
                self._step_counts.add_(torch.bincount(topk_i.reshape(-1), minlength=len(self.experts)).float())
                self._router_steps += 1
                if self._router_steps >= 16:
                    counts = self._step_counts / float(self._router_steps)
                    target = counts.mean()
                    self.router_bias.add_(torch.sign(target - counts) * 0.002)
                    self.router_bias.clamp_(-0.5, 0.5)
                    self._step_counts.zero_()
                    self._router_steps = 0

        flat_experts = topk_i.reshape(-1)
        flat_weights = topk_p.reshape(-1)
        flat_tokens = torch.arange(N, device=xf.device).repeat_interleave(self.top_k)

        order = flat_experts.argsort()
        se = flat_experts[order]
        st = flat_tokens[order]
        sw = flat_weights[order]
        counts = torch.bincount(se, minlength=len(self.experts)).tolist()

        routed = torch.zeros_like(xf)
        offset = 0
        for eid, exp in enumerate(self.experts):
            c = counts[eid]
            if c == 0:
                continue
            tok = st[offset : offset + c]
            w = sw[offset : offset + c].unsqueeze(-1)
            expert_out = exp(xf[tok])
            routed.index_add_(0, tok, expert_out * w)
            offset += c

        return (out + routed).view(B, T, D)

class LeviathanBlock(nn.Module):
    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.n1 = RMSNorm(cfg.dim)
        self.is_gqa = (layer_idx % 4 == 3)
        self.mixer = SlidingWindowGQA(cfg) if self.is_gqa else GatedDeltaNet2(cfg)
        self.n2 = RMSNorm(cfg.dim)
        self.moe = FineGrainedMoE(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: dict = None, offset: int = 0) -> torch.Tensor:
        x = x + self.mixer(self.n1(x), cos, sin, cache=cache, offset=offset)
        return x + self.moe(self.n2(x))

class LeviathanOmniMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.last_loss_parts = {"ce": 0.0, "mid": 0.0, "mtp": 0.0, "total": 0.0}
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.engram = EngramMemory(cfg.engram_buckets, cfg.engram_dim, cfg.dim, mode=cfg.engram_device)
        self.titans = ElasticTitansMemory(cfg.dim, cfg.titans_dim)
        self.blocks = nn.ModuleList([LeviathanBlock(cfg, i) for i in range(cfg.n_layers)])
        self.loop_norms = nn.ModuleList([RMSNorm(cfg.dim) for _ in range(cfg.max_loop_count)])
        self.halting_gate = nn.Linear(cfg.dim, 1, bias=True)
        nn.init.constant_(self.halting_gate.bias, 1.0)
        self.final_norm = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.mtp = nn.ModuleList([nn.Linear(cfg.dim, cfg.vocab_size, bias=False) for _ in range(cfg.mtp_heads)])

        hd = cfg.dim // cfg.n_heads
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2).float() / hd))
        max_pos = max(cfg.max_seq_len * 2, 16384)
        freqs = torch.outer(torch.arange(max_pos).float(), inv)
        self.register_buffer("freqs_cos", freqs.cos(), persistent=False)
        self.register_buffer("freqs_sin", freqs.sin(), persistent=False)

        self.apply(self._init_w)
        sc = 0.02 / math.sqrt(max(1, 2 * cfg.n_layers * cfg.max_loop_count))
        for b in self.blocks:
            if hasattr(b.mixer.out_proj, "weight"):
                nn.init.normal_(b.mixer.out_proj.weight, 0.0, sc)
            if hasattr(b.moe.shared.w2, "weight"):
                nn.init.normal_(b.moe.shared.w2.weight, 0.0, sc)
            for e in b.moe.experts:
                if hasattr(e.w2, "weight"):
                    nn.init.normal_(e.w2.weight, 0.0, sc)

    def _init_w(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor = None, kv_caches: list = None, offset: int = 0, half_depth: bool = False, return_hidden: bool = False, loop_limit: int = None):
        B, T = input_ids.shape
        x = self.tok_emb(input_ids)
        eng_vec, familiarity = self.engram.lookup_with_confidence(input_ids)
        x = x + torch.sigmoid(self.engram.gate(x)) * eng_vec
        x = x + 0.1 * self.titans(x)

        active_layers = self.blocks[: max(1, len(self.blocks) // 2)] if half_depth else self.blocks
        mid_idx = max(0, len(active_layers) // 2 - 1)
        mid_hidden = None

        max_loops = loop_limit if loop_limit is not None else self.cfg.max_loop_count
        max_loops = max(1, min(max_loops, self.cfg.max_loop_count))
        loops = 1 if kv_caches is not None else max_loops
        halted_prob = torch.zeros((B, T, 1), dtype=x.dtype, device=x.device)
        acc_x = torch.zeros_like(x)

        for l in range(loops):
            h = x
            for bi, blk in enumerate(active_layers):
                c_slot = kv_caches[bi] if kv_caches is not None else None
                h = blk(h, self.freqs_cos, self.freqs_sin, cache=c_slot, offset=offset)
                if l == 0 and bi == mid_idx:
                    mid_hidden = h
            h = self.loop_norms[l](h)
            if l == loops - 1:
                rem = 1.0 - halted_prob
                acc_x = acc_x + rem * h
            else:
                p_halt = torch.sigmoid(self.halting_gate(h))
                step_w = (1.0 - halted_prob) * p_halt
                acc_x = acc_x + step_w * h
                halted_prob = halted_prob + step_w
            x = h

        final_h = self.final_norm(acc_x)
        logits = self.lm_head(final_h)

        loss = None
        if targets is not None:
            ce = F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size), targets.reshape(-1), ignore_index=self.cfg.pad_token_id)
            total = ce
            parts = {"ce": float(ce.detach().item()), "mid": 0.0, "mtp": 0.0, "total": 0.0}
            if mid_hidden is not None and not half_depth:
                mid_logits = self.lm_head(self.final_norm(mid_hidden))
                mid_ce = F.cross_entropy(mid_logits.reshape(-1, self.cfg.vocab_size), targets.reshape(-1), ignore_index=self.cfg.pad_token_id)
                total = total + 0.3 * mid_ce
                parts["mid"] = float(mid_ce.detach().item())
            mtp_sum = 0.0
            for s, head in enumerate(self.mtp, start=1):
                if T > s:
                    ml = head(final_h[:, :-s, :])
                    mtp_ce = F.cross_entropy(ml.reshape(-1, self.cfg.vocab_size), targets[:, s:].reshape(-1), ignore_index=self.cfg.pad_token_id)
                    total = total + 0.2 * mtp_ce
                    mtp_sum += float(mtp_ce.detach().item())
            parts["mtp"] = mtp_sum
            parts["total"] = float(total.detach().item())
            self.last_loss_parts = parts
            loss = total

        if return_hidden:
            return logits, loss, final_h, familiarity
        return logits, loss

    def _sample_next_token(self, raw_logits: torch.Tensor, hist_ids: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
        nl = raw_logits.clone()
        nl[0, self.cfg.pad_token_id] = -float("Inf")
        if temperature <= 1e-5:
            return torch.argmax(nl, dim=-1, keepdim=True)
        for p in set(hist_ids[0, -48:].tolist()):
            if p == self.cfg.pad_token_id:
                continue
            nl[0, p] = nl[0, p] / 1.35 if nl[0, p] > 0 else nl[0, p] * 1.35
        if top_k > 0:
            v, _ = torch.topk(nl, min(top_k, nl.size(-1)))
            nl[nl < v[:, [-1]]] = -float("Inf")
        probs = F.softmax(nl / temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int = 128, temperature: float = 0.65, top_k: int = 40, stop_sequences: list = None, half_depth: bool = False, update_titans: bool = True):
        was_training = self.training
        self.eval()
        try:
            ids = prompt_ids.clone()
            n_layers = max(1, len(self.blocks) // 2) if half_depth else len(self.blocks)
            caches = [{} for _ in range(n_layers)]
            logits, _, hidden, _ = self(ids, kv_caches=caches, offset=0, half_depth=half_depth, return_hidden=True)
            if update_titans and hidden.size(1) > 2:
                self.titans.test_time_update(hidden, hidden)

            generated = []
            cur_offset = ids.size(1)
            last_h = hidden[:, -1:, :]
            use_speculative = (len(self.mtp) > 0 and temperature <= 1e-5 and max_new_tokens >= 4)

            while len(generated) < max_new_tokens:
                if use_speculative and len(generated) + 1 + len(self.mtp) <= max_new_tokens:
                    t0 = self._sample_next_token(logits[:, -1, :], ids, temperature=0.0, top_k=1)
                    if t0.item() == self.cfg.eos_token_id:
                        ids = torch.cat([ids, t0], dim=1)
                        generated.append(t0.item())
                        break
                    draft_toks = [t0]
                    confident = True
                    for head in self.mtp:
                        d_logits = head(last_h[:, -1, :])
                        d_probs = F.softmax(d_logits, dim=-1)
                        if d_probs.max().item() < 0.45:
                            confident = False
                            break
                        draft_toks.append(self._sample_next_token(d_logits, ids, temperature=0.0, top_k=1))

                    if confident and len(draft_toks) > 1:
                        ids_before = ids.clone()
                        gen_len_before = len(generated)
                        draft_seq = torch.cat(draft_toks, dim=1)
                        snap_caches = [{k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in c.items()} for c in caches]
                        ver_logits, _, ver_h, _ = self(draft_seq, kv_caches=caches, offset=cur_offset, half_depth=half_depth, return_hidden=True)

                        accepted = 0
                        broke_on_eos = False
                        for di in range(draft_seq.size(1)):
                            tok_val = draft_seq[0, di].item()
                            ids = torch.cat([ids, draft_seq[:, di : di + 1]], dim=1)
                            generated.append(tok_val)
                            accepted += 1
                            if tok_val == self.cfg.eos_token_id:
                                broke_on_eos = True
                                break
                            if stop_sequences and any(len(generated) >= len(seq) and generated[-len(seq):] == seq for seq in stop_sequences):
                                broke_on_eos = True
                                break
                            if di + 1 < draft_seq.size(1):
                                pred_next = self._sample_next_token(ver_logits[:, di, :], ids, temperature=0.0, top_k=1).item()
                                if pred_next != draft_seq[0, di + 1].item():
                                    break

                        if broke_on_eos:
                            return ids

                        if accepted < draft_seq.size(1):
                            ids = ids_before
                            del generated[gen_len_before:]
                            ids = torch.cat([ids, draft_seq[:, :accepted]], dim=1)
                            for di in range(accepted):
                                generated.append(draft_seq[0, di].item())
                            caches = snap_caches
                            accepted_slice = draft_seq[:, :accepted]
                            logits, _, last_h, _ = self(accepted_slice, kv_caches=caches, offset=cur_offset, half_depth=half_depth, return_hidden=True)
                        else:
                            logits = ver_logits[:, -1:, :]
                            last_h = ver_h[:, -1:, :]
                        cur_offset += accepted
                        continue

                tok = self._sample_next_token(logits[:, -1, :], ids, temperature=temperature, top_k=top_k)
                tid = tok.item()
                ids = torch.cat([ids, tok], dim=1)
                generated.append(tid)
                if tid == self.cfg.eos_token_id:
                    break
                if stop_sequences and any(len(generated) >= len(seq) and generated[-len(seq):] == seq for seq in stop_sequences):
                    break

                logits, _, last_h, _ = self(tok, kv_caches=caches, offset=cur_offset, half_depth=half_depth, return_hidden=True)
                cur_offset += 1
                if update_titans and cur_offset % 16 == 0 and ids.size(1) >= 16:
                    self.titans.test_time_update(last_h.repeat(1, 2, 1), last_h.repeat(1, 2, 1))

            return ids
        finally:
            self.train(was_training)