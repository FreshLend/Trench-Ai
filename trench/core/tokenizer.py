import os
import wave
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool_result|>",
    "<think>",
    "</think>",
    "<python>",
    "</python>",
    "<tool>",
    "</tool>",
    "<image>",
    "</image>",
    "<audio>",
    "</audio>",
    "<video>",
    "</video>",
]

class VectorQuantizerCodebook(nn.Module):
    def __init__(self, num_codes: int, code_dim: int):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.codebook = nn.Parameter(torch.randn(num_codes, code_dim) * (1.0 / math.sqrt(code_dim)))

    def forward(self, x: torch.Tensor):
        flat = x.reshape(-1, self.code_dim)
        dist = (
            flat.pow(2).sum(dim=1, keepdim=True)
            - 2.0 * flat @ self.codebook.t()
            + self.codebook.pow(2).sum(dim=1).unsqueeze(0)
        )
        indices = torch.argmin(dist, dim=-1).view(*x.shape[:-1])
        quantized = F.embedding(indices, self.codebook)
        vq_loss = F.mse_loss(quantized.detach(), x) + 0.25 * F.mse_loss(quantized, x.detach())
        quantized_st = x + (quantized - x).detach()
        return quantized_st, indices, vq_loss

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        _, indices, _ = self.forward(x)
        return indices

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        clamped = indices.clamp(0, self.num_codes - 1)
        return F.embedding(clamped, self.codebook)

class OmniMediaCodec(nn.Module):
    def __init__(self, audio_vocab: int = 4096, vision_vocab: int = 8192, video_vocab: int = 4096):
        super().__init__()
        self.audio_hop = 320
        self.audio_dim = 64
        self.vision_patch = 16
        self.vision_dim = 128
        self.video_patch = 16
        self.video_dim = 128

        self.audio_in = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=8, padding=7),
            nn.GELU(),
            nn.Conv1d(32, self.audio_dim, kernel_size=15, stride=40, padding=7),
        )
        self.audio_vq = VectorQuantizerCodebook(audio_vocab, self.audio_dim)
        self.audio_out = nn.Sequential(
            nn.ConvTranspose1d(self.audio_dim, 32, kernel_size=40, stride=40),
            nn.GELU(),
            nn.ConvTranspose1d(32, 1, kernel_size=8, stride=8),
            nn.Tanh(),
        )

        self.vision_in = nn.Conv2d(3, self.vision_dim, kernel_size=self.vision_patch, stride=self.vision_patch)
        self.vision_vq = VectorQuantizerCodebook(vision_vocab, self.vision_dim)
        self.vision_out = nn.Sequential(
            nn.ConvTranspose2d(self.vision_dim, 3, kernel_size=self.vision_patch, stride=self.vision_patch),
            nn.Sigmoid(),
        )

        self.video_in = nn.Conv3d(
            3,
            self.video_dim,
            kernel_size=(2, self.video_patch, self.video_patch),
            stride=(2, self.video_patch, self.video_patch),
        )
        self.video_vq = VectorQuantizerCodebook(video_vocab, self.video_dim)
        self.video_out = nn.Sequential(
            nn.ConvTranspose3d(
                self.video_dim,
                3,
                kernel_size=(2, self.video_patch, self.video_patch),
                stride=(2, self.video_patch, self.video_patch),
            ),
            nn.Sigmoid(),
        )

    @torch.no_grad()
    def encode_audio_tensor(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.ndim == 1:
            wav = wav.unsqueeze(0).unsqueeze(0)
        elif wav.ndim == 2:
            wav = wav.unsqueeze(1)
        feat = self.audio_in(wav).transpose(1, 2)
        return self.audio_vq.encode(feat)

    @torch.no_grad()
    def decode_audio_tensor(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.ndim == 1:
            codes = codes.unsqueeze(0)
        feat = self.audio_vq.decode(codes).transpose(1, 2)
        return self.audio_out(feat).squeeze(1)

    @torch.no_grad()
    def encode_image_tensor(self, img: torch.Tensor) -> torch.Tensor:
        if img.ndim == 3:
            img = img.unsqueeze(0)
        feat = self.vision_in(img)
        b, c, h, w = feat.shape
        feat = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        return self.vision_vq.encode(feat)

    @torch.no_grad()
    def decode_image_tensor(self, codes: torch.Tensor, grid_h: int = 8, grid_w: int = 8) -> torch.Tensor:
        if codes.ndim == 1:
            codes = codes.unsqueeze(0)
        b, n = codes.shape
        if grid_h * grid_w != n:
            side = max(1, int(math.sqrt(n)))
            grid_h, grid_w = side, max(1, n // side)
            codes = codes[:, : grid_h * grid_w]
        feat = self.vision_vq.decode(codes).view(b, grid_h, grid_w, self.vision_dim).permute(0, 3, 1, 2)
        return self.vision_out(feat)

    @torch.no_grad()
    def encode_video_tensor(self, vid: torch.Tensor) -> torch.Tensor:
        if vid.ndim == 4:
            vid = vid.unsqueeze(0)
        feat = self.video_in(vid)
        b, c, t, h, w = feat.shape
        feat = feat.permute(0, 2, 3, 4, 1).reshape(b, t * h * w, c)
        return self.video_vq.encode(feat)

    @torch.no_grad()
    def decode_video_tensor(self, codes: torch.Tensor, grid_t: int = 4, grid_h: int = 4, grid_w: int = 4) -> torch.Tensor:
        if codes.ndim == 1:
            codes = codes.unsqueeze(0)
        b, n = codes.shape
        if grid_t * grid_h * grid_w != n:
            grid_t = max(1, n // 16)
            grid_h, grid_w = 4, 4
            needed = grid_t * grid_h * grid_w
            if n < needed:
                pad = torch.zeros((b, needed - n), dtype=codes.dtype, device=codes.device)
                codes = torch.cat([codes, pad], dim=1)
            else:
                codes = codes[:, :needed]
        feat = self.video_vq.decode(codes).view(b, grid_t, grid_h, grid_w, self.video_dim).permute(0, 4, 1, 2, 3)
        return self.video_out(feat)

class UnifiedOmniTokenizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.text_vocab = cfg.text_vocab
        self.audio_vocab = cfg.audio_vocab
        self.vision_vocab = cfg.vision_vocab
        self.video_vocab = cfg.video_vocab

        self.audio_offset = self.text_vocab
        self.vision_offset = self.audio_offset + self.audio_vocab
        self.video_offset = self.vision_offset + self.vision_vocab
        self.total_vocab = self.video_offset + self.video_vocab

        self.tokenizer_path = Path(cfg.tokenizer_file)
        self.codec_path = Path(cfg.artifacts_dir) / "omni_media_codec.pt"
        self.text_tok = None
        self.special_to_id = {}
        self.id_to_special = {}
        self.media_codec = OmniMediaCodec(self.audio_vocab, self.vision_vocab, self.video_vocab)

        if self.codec_path.exists():
            try:
                state = torch.load(self.codec_path, map_location="cpu", weights_only=True)
                self.media_codec.load_state_dict(state)
            except Exception:
                pass

        if self.tokenizer_path.exists():
            self.load(self.tokenizer_path)

    def _build_pre_tokenizer(self):
        return pre_tokenizers.Sequence([
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ])

    def build_vocab(self, data_root: Path = None, force: bool = False):
        if self.tokenizer_path.exists() and not force:
            print(f"[Tokenizer] Vocabulary already exists at {self.tokenizer_path}. Use --force-vocab to rebuild.")
            self.load(self.tokenizer_path)
            return

        self.tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
        root = Path(data_root) if data_root is not None else Path(self.cfg.data_dir)
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = self._build_pre_tokenizer()
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=self.text_vocab,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )

        def text_iterator():
            yield " ".join(SPECIAL_TOKENS)
            if not root.exists():
                return
            for fp in root.rglob("*"):
                if not fp.is_file():
                    continue
                suf = fp.suffix.lower()
                if suf == ".txt":
                    try:
                        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                            for line in f:
                                s = line.strip()
                                if s:
                                    yield s[:8192]
                    except Exception:
                        pass
                elif suf in (".jsonl", ".json"):
                    try:
                        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                            for line in f:
                                s = line.strip()
                                if s:
                                    yield s[:8192]
                    except Exception:
                        pass

        print(f"[Tokenizer] Building Byte-Level BPE + Individual Digits vocabulary ({self.text_vocab} tokens)...")
        tok.train_from_iterator(text_iterator(), trainer=trainer)
        tok.save(str(self.tokenizer_path))
        torch.save(self.media_codec.state_dict(), self.codec_path)
        self.load(self.tokenizer_path)
        print(f"[Tokenizer] Saved vocabulary to {self.tokenizer_path} (total omni vocab: {self.total_vocab})")

    def train_media_codec(self, data_root: Path = None, steps: int = 300, lr: float = 1e-3, device: str = "cpu"):
        from trench.core.data import load_raw_image_chw, load_raw_video_cthw

        root = Path(data_root) if data_root is not None else Path(self.cfg.data_dir)
        wav_files = sorted(root.rglob("*.wav")) if root.exists() else []
        img_files = sorted([p for p in root.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")]) if root.exists() else []
        vid_files = sorted(root.rglob("*.mp4")) if root.exists() else []

        if not wav_files and not img_files and not vid_files:
            print(f"[Codec] No .wav, .png, .jpg, or .mp4 files found in {root}.")
            return self.codec_path

        codec = self.media_codec.to(device)
        codec.train()
        opt = torch.optim.AdamW(codec.parameters(), lr=lr, weight_decay=1e-4)

        for step in range(1, steps + 1):
            opt.zero_grad()
            total_loss = 0.0
            active = 0

            if wav_files:
                wp = wav_files[(step - 1) % len(wav_files)]
                try:
                    with wave.open(str(wp), "rb") as wf:
                        n_ch = wf.getnchannels()
                        sw = wf.getsampwidth()
                        frames = wf.readframes(wf.getnframes())
                    if sw == 2:
                        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                    elif sw == 1:
                        arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                    else:
                        arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
                    if n_ch > 1:
                        arr = arr.reshape(-1, n_ch).mean(axis=1)
                    if arr.size >= 640:
                        chunk_len = min(32000, (arr.size // 320) * 320)
                        wav_t = torch.from_numpy(arr[:chunk_len]).view(1, 1, chunk_len).to(device)
                        z = codec.audio_in(wav_t).transpose(1, 2)
                        zq, _, vq_l = codec.audio_vq(z)
                        rec = codec.audio_out(zq.transpose(1, 2))
                        min_l = min(wav_t.size(-1), rec.size(-1))
                        loss_a = F.l1_loss(rec[..., :min_l], wav_t[..., :min_l]) + vq_l
                        total_loss = total_loss + loss_a
                        active += 1
                except Exception:
                    pass

            if img_files:
                ip = img_files[(step - 1) % len(img_files)]
                img_t = torch.from_numpy(load_raw_image_chw(ip, size=128)).unsqueeze(0).to(device)
                feat = codec.vision_in(img_t)
                b, c, h, w = feat.shape
                z = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
                zq, _, vq_l = codec.vision_vq(z)
                rec = codec.vision_out(zq.view(b, h, w, c).permute(0, 3, 1, 2))
                loss_v = F.mse_loss(rec, img_t) + F.l1_loss(rec, img_t) + vq_l
                total_loss = total_loss + loss_v
                active += 1

            if vid_files:
                vp = vid_files[(step - 1) % len(vid_files)]
                vid_t = torch.from_numpy(load_raw_video_cthw(vp, frames=8, size=64)).unsqueeze(0).to(device)
                feat = codec.video_in(vid_t)
                b, c, t, h, w = feat.shape
                z = feat.permute(0, 2, 3, 4, 1).reshape(b, t * h * w, c)
                zq, _, vq_l = codec.video_vq(z)
                rec = codec.video_out(zq.view(b, t, h, w, c).permute(0, 4, 1, 2, 3))
                loss_vid = F.mse_loss(rec, vid_t) + vq_l
                total_loss = total_loss + loss_vid
                active += 1

            if active > 0 and isinstance(total_loss, torch.Tensor):
                (total_loss / active).backward()
                torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
                opt.step()
                if step % 25 == 0 or step == 1:
                    print(f"[Codec] Step {step:4d}/{steps} | Recon+VQ Loss: {(total_loss / active).item():.4f}", flush=True)

        codec.eval()
        self.media_codec = codec.cpu()
        self.save_codec()
        print(f"[Codec] Saved trained VQ-VAE media codec to {self.codec_path}")
        return self.codec_path

    def load(self, path: Path):
        self.text_tok = Tokenizer.from_file(str(path))
        self.special_to_id = {}
        self.id_to_special = {}
        for sp in SPECIAL_TOKENS:
            tid = self.text_tok.token_to_id(sp)
            if tid is not None:
                self.special_to_id[sp] = tid
                self.id_to_special[tid] = sp

    def ensure_loaded(self):
        if self.text_tok is None:
            if self.tokenizer_path.exists():
                self.load(self.tokenizer_path)
            else:
                self.build_vocab(force=False)

    @property
    def eos_id(self) -> int:
        return self.special_to_id.get("<|endoftext|>", 0)

    @property
    def pad_id(self) -> int:
        return self.special_to_id.get("<|pad|>", 1)

    def token_to_id(self, token: str) -> int:
        self.ensure_loaded()
        if token in self.special_to_id:
            return self.special_to_id[token]
        tid = self.text_tok.token_to_id(token)
        return tid if tid is not None else self.eos_id

    def encode(self, text: str, add_eos: bool = False) -> list:
        self.ensure_loaded()
        ids = self.text_tok.encode(text).ids
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        self.ensure_loaded()
        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]

        out_parts = []
        text_buf = []

        def flush_text():
            if text_buf:
                out_parts.append(self.text_tok.decode(text_buf, skip_special_tokens=skip_special_tokens))
                text_buf.clear()

        for tid in ids:
            tid = int(tid)
            if 0 <= tid < self.text_vocab:
                if skip_special_tokens and tid in self.id_to_special:
                    continue
                text_buf.append(tid)
            elif self.audio_offset <= tid < self.vision_offset:
                flush_text()
                if not skip_special_tokens:
                    out_parts.append(f"<aud:{tid - self.audio_offset}>")
            elif self.vision_offset <= tid < self.video_offset:
                flush_text()
                if not skip_special_tokens:
                    out_parts.append(f"<vis:{tid - self.vision_offset}>")
            elif self.video_offset <= tid < self.total_vocab:
                flush_text()
                if not skip_special_tokens:
                    out_parts.append(f"<vid:{tid - self.video_offset}>")

        flush_text()
        return "".join(out_parts)

    def encode_wav_file(self, wav_path: Path) -> list:
        self.ensure_loaded()
        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        if n_channels > 1:
            arr = arr.reshape(-1, n_channels).mean(axis=1)
        if arr.size == 0:
            return []
        wav_t = torch.from_numpy(arr[:160000])
        codes = self.media_codec.encode_audio_tensor(wav_t).view(-1).tolist()
        return [self.special_to_id["<audio>"]] + [self.audio_offset + int(c) for c in codes] + [self.special_to_id["</audio>"]]

    def decode_audio_ids(self, ids: list, out_wav_path: Path = None) -> np.ndarray:
        local_codes = [int(i) - self.audio_offset for i in ids if self.audio_offset <= int(i) < self.vision_offset]
        if not local_codes:
            return np.zeros(0, dtype=np.float32)
        wav_t = self.media_codec.decode_audio_tensor(torch.tensor(local_codes, dtype=torch.long)).view(-1).numpy()
        if out_wav_path is not None:
            pcm = np.clip(wav_t * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(str(out_wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm.tobytes())
        return wav_t

    def encode_image_array(self, img_chw: np.ndarray) -> list:
        self.ensure_loaded()
        t = torch.from_numpy(img_chw.astype(np.float32))
        if t.max() > 1.0:
            t = t / 255.0
        codes = self.media_codec.encode_image_tensor(t).view(-1).tolist()
        return [self.special_to_id["<image>"]] + [self.vision_offset + int(c) for c in codes] + [self.special_to_id["</image>"]]

    def decode_image_ids(self, ids: list, grid_h: int = 8, grid_w: int = 8) -> np.ndarray:
        local_codes = [int(i) - self.vision_offset for i in ids if self.vision_offset <= int(i) < self.video_offset]
        if not local_codes:
            return np.zeros((3, grid_h * 16, grid_w * 16), dtype=np.float32)
        img_t = self.media_codec.decode_image_tensor(torch.tensor(local_codes, dtype=torch.long), grid_h, grid_w).squeeze(0).numpy()
        return img_t

    def encode_video_array(self, vid_cthw: np.ndarray) -> list:
        self.ensure_loaded()
        t = torch.from_numpy(vid_cthw.astype(np.float32))
        if t.max() > 1.0:
            t = t / 255.0
        codes = self.media_codec.encode_video_tensor(t).view(-1).tolist()
        return [self.special_to_id["<video>"]] + [self.video_offset + int(c) for c in codes] + [self.special_to_id["</video>"]]

    def decode_video_ids(self, ids: list, grid_t: int = 4, grid_h: int = 4, grid_w: int = 4) -> np.ndarray:
        local_codes = [int(i) - self.video_offset for i in ids if self.video_offset <= int(i) < self.total_vocab]
        if not local_codes:
            return np.zeros((3, grid_t * 2, grid_h * 16, grid_w * 16), dtype=np.float32)
        vid_t = self.media_codec.decode_video_tensor(torch.tensor(local_codes, dtype=torch.long), grid_t, grid_h, grid_w).squeeze(0).numpy()
        return vid_t

    def save_codec(self):
        self.codec_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.media_codec.state_dict(), self.codec_path)

    def __len__(self) -> int:
        return self.total_vocab