import os
import gzip
import json
import random
import hashlib
from pathlib import Path
import numpy as np
import torch

def is_holdout_sample(key: str, holdout_ratio: float = 0.05) -> bool:
    digest = hashlib.blake2b(key.encode("utf-8", errors="ignore"), digest_size=8).digest()
    val = int.from_bytes(digest, "little") / float(1 << 64)
    return val < holdout_ratio

def format_record_to_text(obj) -> str:
    if isinstance(obj, str):
        return obj.strip()
    if not isinstance(obj, dict):
        return ""
    if "messages" in obj and isinstance(obj["messages"], list):
        parts = []
        for m in obj["messages"]:
            role = str(m.get("role", "user")).lower()
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            if role == "user":
                parts.append(f"<|user|>{content}<|endoftext|>")
            elif role == "assistant":
                parts.append(f"<|assistant|>{content}<|endoftext|>")
            elif role in ("tool", "tool_result"):
                parts.append(f"<|tool_result|>{content}<|endoftext|>")
            else:
                parts.append(f"{content}<|endoftext|>")
        return "".join(parts)
    if "prompt" in obj and ("response" in obj or "reference" in obj or "output" in obj):
        p = str(obj["prompt"]).strip()
        r = str(obj.get("response") or obj.get("reference") or obj.get("output") or "").strip()
        if p and r:
            return f"<|user|>{p}<|endoftext|><|assistant|>{r}<|endoftext|>"
    if "instruction" in obj and "output" in obj:
        inst = str(obj["instruction"]).strip()
        inp = str(obj.get("input", "")).strip()
        out = str(obj["output"]).strip()
        prompt = f"{inst}\n{inp}".strip() if inp else inst
        if prompt and out:
            return f"<|user|>{prompt}<|endoftext|><|assistant|>{out}<|endoftext|>"
    for key in ("text", "content", "code", "body", "document"):
        if key in obj and isinstance(obj[key], str) and obj[key].strip():
            return obj[key].strip()
    return ""

def load_raw_image_chw(path: Path, size: int = 128) -> np.ndarray:
    try:
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("RGB").resize((size, size))
            arr = np.asarray(im, dtype=np.float32) / 255.0
            return np.transpose(arr, (2, 0, 1))
    except Exception:
        rng = np.random.default_rng(abs(hash(str(path))) % (2 ** 32))
        return rng.uniform(0.0, 1.0, size=(3, size, size)).astype(np.float32)

def load_raw_video_cthw(path: Path, frames: int = 8, size: int = 64) -> np.ndarray:
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        buf = []
        while len(buf) < frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)
            buf.append(np.transpose(frame.astype(np.float32) / 255.0, (2, 0, 1)))
        cap.release()
        if buf:
            while len(buf) < frames:
                buf.append(buf[-1])
            return np.stack(buf[:frames], axis=1)
    except Exception:
        pass
    rng = np.random.default_rng(abs(hash(str(path))) % (2 ** 32))
    return rng.uniform(0.0, 1.0, size=(3, frames, size, size)).astype(np.float32)

class DynamicModuleDataset:
    def __init__(self, module_name: str, data_path: Path, tokenizer, holdout_ratio: float = 0.05):
        self.module_name = module_name
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.holdout_ratio = holdout_ratio

    def discover_files(self) -> list:
        if not self.data_path.exists():
            self.data_path.mkdir(parents=True, exist_ok=True)
            print(f"[Data] Created empty module directory: {self.data_path}. Place .txt, .jsonl, .parquet, .wav, .png, or .mp4 files inside.")
            return []
        supported = {".txt", ".jsonl", ".jsonl.gz", ".gz", ".parquet", ".wav", ".png", ".jpg", ".jpeg", ".mp4"}
        files = []
        for fp in sorted(self.data_path.rglob("*")):
            if fp.is_file():
                name_low = fp.name.lower()
                if name_low.endswith(".jsonl.gz") or fp.suffix.lower() in supported:
                    files.append(fp)
        return files

    def _encode_media_file(self, fp: Path) -> list:
        suf = fp.suffix.lower()
        caption_file = fp.with_suffix(".txt")
        caption = caption_file.read_text(encoding="utf-8", errors="ignore").strip() if caption_file.exists() else fp.stem
        if suf == ".wav":
            media_ids = self.tokenizer.encode_wav_file(fp)
        elif suf in (".png", ".jpg", ".jpeg"):
            media_ids = self.tokenizer.encode_image_array(load_raw_image_chw(fp))
        elif suf == ".mp4":
            media_ids = self.tokenizer.encode_video_array(load_raw_video_cthw(fp))
        else:
            return []
        if not media_ids:
            return []
        u_ids = self.tokenizer.encode(f"<|user|>{caption}<|endoftext|><|assistant|>")
        return u_ids + media_ids + [self.tokenizer.eos_id]

    def iter_samples(self, split: str = "train", shuffle: bool = True):
        files = self.discover_files()
        if not files:
            return
        if shuffle:
            files = list(files)
            random.shuffle(files)

        want_holdout = (split == "holdout")
        for fp in files:
            name_low = fp.name.lower()
            suf = fp.suffix.lower()
            if suf in (".wav", ".png", ".jpg", ".jpeg", ".mp4"):
                if is_holdout_sample(str(fp), self.holdout_ratio) == want_holdout:
                    ids = self._encode_media_file(fp)
                    if len(ids) >= 4:
                        yield ids
                continue

            if suf == ".parquet":
                try:
                    import pyarrow.parquet as pq
                    pf = pq.ParquetFile(fp)
                    for batch in pf.iter_batches(batch_size=512):
                        rows = batch.to_pylist()
                        if shuffle:
                            random.shuffle(rows)
                        for idx, row in enumerate(rows):
                            txt = format_record_to_text(row)
                            if not txt:
                                continue
                            key = f"{fp}:{idx}:{txt[:128]}"
                            if is_holdout_sample(key, self.holdout_ratio) == want_holdout:
                                ids = self.tokenizer.encode(txt, add_eos=True)
                                if len(ids) >= 4:
                                    yield ids
                except Exception as e:
                    print(f"[Data] Warning: skipping parquet {fp} ({e})")
                continue

            opener = gzip.open if (name_low.endswith(".jsonl.gz") or suf == ".gz") else open
            try:
                with opener(fp, "rt", encoding="utf-8", errors="ignore") as f:
                    chunk = []
                    for line_idx, line in enumerate(f):
                        s = line.strip()
                        if not s:
                            continue
                        if name_low.endswith(".jsonl") or name_low.endswith(".jsonl.gz") or s.startswith("{"):
                            try:
                                txt = format_record_to_text(json.loads(s))
                            except Exception:
                                txt = s
                        else:
                            txt = s
                        if not txt:
                            continue
                        key = f"{fp}:{line_idx}:{txt[:128]}"
                        if is_holdout_sample(key, self.holdout_ratio) == want_holdout:
                            chunk.append(txt)
                            if len(chunk) >= 256:
                                if shuffle:
                                    random.shuffle(chunk)
                                for item in chunk:
                                    ids = self.tokenizer.encode(item, add_eos=True)
                                    if len(ids) >= 4:
                                        yield ids
                                chunk.clear()
                    if chunk:
                        if shuffle:
                            random.shuffle(chunk)
                        for item in chunk:
                            ids = self.tokenizer.encode(item, add_eos=True)
                            if len(ids) >= 4:
                                yield ids
            except Exception as e:
                print(f"[Data] Warning: error reading {fp} ({e})")

    def collect_holdout_texts(self, max_items: int = 64) -> list:
        files = self.discover_files()
        out = []
        for fp in files:
            if len(out) >= max_items:
                break
            name_low = fp.name.lower()
            suf = fp.suffix.lower()
            if suf in (".wav", ".png", ".jpg", ".jpeg", ".mp4"):
                if is_holdout_sample(str(fp), self.holdout_ratio):
                    out.append({"type": "media", "path": str(fp), "module": self.module_name})
                continue
            if suf == ".parquet":
                try:
                    import pyarrow.parquet as pq
                    pf = pq.ParquetFile(fp)
                    for batch in pf.iter_batches(batch_size=256):
                        for idx, row in enumerate(batch.to_pylist()):
                            txt = format_record_to_text(row)
                            if txt and is_holdout_sample(f"{fp}:{idx}:{txt[:128]}", self.holdout_ratio):
                                out.append({"type": "text", "text": txt, "module": self.module_name})
                                if len(out) >= max_items:
                                    break
                        if len(out) >= max_items:
                            break
                except Exception:
                    pass
                continue
            opener = gzip.open if (name_low.endswith(".jsonl.gz") or suf == ".gz") else open
            try:
                with opener(fp, "rt", encoding="utf-8", errors="ignore") as f:
                    for line_idx, line in enumerate(f):
                        s = line.strip()
                        if not s:
                            continue
                        if name_low.endswith(".jsonl") or name_low.endswith(".jsonl.gz") or s.startswith("{"):
                            try:
                                txt = format_record_to_text(json.loads(s))
                            except Exception:
                                txt = s
                        else:
                            txt = s
                        if txt and is_holdout_sample(f"{fp}:{line_idx}:{txt[:128]}", self.holdout_ratio):
                            out.append({"type": "text", "text": txt, "module": self.module_name})
                            if len(out) >= max_items:
                                break
            except Exception:
                pass
        return out

class SequencePackedStream:
    def __init__(self, datasets: list, seq_len: int, split: str = "train"):
        self.datasets = datasets
        self.seq_len = seq_len
        self.split = split

    def __iter__(self):
        buf = []
        while True:
            yielded_any = False
            ds_order = list(self.datasets)
            if self.split == "train":
                random.shuffle(ds_order)
            for ds in ds_order:
                for ids in ds.iter_samples(split=self.split, shuffle=(self.split == "train")):
                    yielded_any = True
                    buf.extend(ids)
                    while len(buf) >= self.seq_len + 1:
                        chunk = torch.tensor(buf[: self.seq_len + 1], dtype=torch.long)
                        buf = buf[self.seq_len :]
                        yield chunk[:-1], chunk[1:]
            if not yielded_any:
                raise RuntimeError(f"No valid training samples found for split='{self.split}'. Add files to data/ directory.")

class BatchLoader:
    def __init__(self, datasets: list, seq_len: int, batch_size: int, split: str = "train"):
        self.stream = iter(SequencePackedStream(datasets, seq_len, split=split))
        self.batch_size = batch_size

    def next_batch(self, device: str):
        xs, ys = [], []
        for _ in range(self.batch_size):
            x, y = next(self.stream)
            xs.append(x)
            ys.append(y)
        return torch.stack(xs, dim=0).to(device), torch.stack(ys, dim=0).to(device)

class TeacherLogitsStream:
    def __init__(self, logits_dir: Path, seq_len: int, batch_size: int):
        self.logits_dir = Path(logits_dir)
        self.seq_len = seq_len
        self.batch_size = batch_size

    def discover_shards(self) -> list:
        if not self.logits_dir.exists():
            self.logits_dir.mkdir(parents=True, exist_ok=True)
            return []
        return sorted([p for p in self.logits_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".pt", ".npz")])

    def __iter__(self):
        while True:
            shards = self.discover_shards()
            if not shards:
                raise RuntimeError(f"No teacher logit shards (.pt or .npz) found in {self.logits_dir}")
            random.shuffle(shards)
            for sp in shards:
                if sp.suffix.lower() == ".pt":
                    blob = torch.load(sp, map_location="cpu", weights_only=True)
                    input_ids = blob["input_ids"].long()
                    topk_ids = blob["topk_ids"].long()
                    topk_probs = blob["topk_probs"].float()
                else:
                    arr = np.load(sp)
                    input_ids = torch.from_numpy(arr["input_ids"]).long()
                    topk_ids = torch.from_numpy(arr["topk_ids"]).long()
                    topk_probs = torch.from_numpy(arr["topk_probs"]).float()

                n = input_ids.size(0)
                perm = torch.randperm(n)
                for start in range(0, n, self.batch_size):
                    idx = perm[start : start + self.batch_size]
                    if idx.numel() == 0:
                        continue
                    x = input_ids[idx, : self.seq_len]
                    y = input_ids[idx, 1 : self.seq_len + 1]
                    if y.size(1) < x.size(1):
                        x = x[:, : y.size(1)]
                    t_ids = topk_ids[idx, : x.size(1)]
                    t_probs = topk_probs[idx, : x.size(1)]
                    yield x, y, t_ids, t_probs

def discover_all_modules(data_root: Path, exclude=("distill_logits",)) -> dict:
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    modules = {}
    for entry in sorted(root.iterdir()):
        if entry.is_dir() and entry.name not in exclude and not entry.name.startswith("."):
            modules[entry.name] = entry
    return modules