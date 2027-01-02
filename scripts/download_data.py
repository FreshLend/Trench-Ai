import json
import argparse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CACHE_DIR = ROOT / "raw_datasets"

class RedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return urllib.request.Request(newurl, headers=req.headers)

def download_bytes(urls: list, timeout: int = 180) -> bytes:
    opener = urllib.request.build_opener(RedirectHandler)
    for url in urls:
        if not url:
            continue
        try:
            print(f"[Download] Requesting {url} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with opener.open(req, timeout=timeout) as resp:
                data = resp.read()
            if data and len(data) > 1024:
                print(f"[Download] Completed ({len(data) / (1024 * 1024):.2f} MB)", flush=True)
                return data
        except Exception as e:
            print(f"[Download] Failed ({e}), trying fallback...", flush=True)
    return b""

def normalize_record(row: dict):
    if "messages" in row and isinstance(row["messages"], list):
        clean_msgs = []
        for m in row["messages"][:6]:
            role = "user" if str(m.get("role", "")).lower() == "user" else "assistant"
            content = str(m.get("content", "")).strip()
            if content:
                clean_msgs.append({"role": role, "content": content})
        if len(clean_msgs) >= 2:
            return {"messages": clean_msgs}
        return None
    if "prompt" in row and ("response" in row or "reference" in row or "output" in row):
        p = str(row["prompt"]).strip()
        r = str(row.get("response") or row.get("reference") or row.get("output") or "").strip()
        if p and r:
            return {"prompt": p, "response": r}
        return None
    if "question" in row and "answer" in row:
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        if q and a:
            return {"prompt": q, "response": a}
        return None
    if "instruction" in row and "output" in row:
        inst = str(row["instruction"]).strip()
        inp = str(row.get("input", "")).strip()
        p = f"{inst}\n{inp}".strip() if inp else inst
        r = str(row["output"]).strip()
        if p and r:
            return {"prompt": p, "response": r}
        return None
    if "text" in row and isinstance(row["text"], str):
        t = row["text"].strip()
        if len(t) >= 32:
            return {"text": t[:8192]}
    return None

def get_or_download_raw(module_name: str, entry: dict) -> Path:
    name = entry["name"]
    fmt = entry.get("format", "jsonl")
    mod_cache = RAW_CACHE_DIR / module_name
    mod_cache.mkdir(parents=True, exist_ok=True)
    raw_file = mod_cache / f"{name}.{fmt}"
    if raw_file.exists() and raw_file.stat().st_size > 1024:
        print(f"[Cache] Using saved archive: {raw_file} ({raw_file.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
        return raw_file

    rel_path = entry.get("path", "")
    urls = [
        entry.get("url"),
        entry.get("mirror_url"),
        (entry["host"] + rel_path) if entry.get("host") else None,
        (entry["mirror"] + rel_path) if entry.get("mirror") else None,
    ]
    data = download_bytes(urls)
    if not data:
        return None
    raw_file.write_bytes(data)
    return raw_file

def process_entry(module_name: str, entry: dict, out_dir: Path, dry_run: bool = False, full: bool = False):
    name = entry["name"]
    out_file = out_dir / f"{name}.jsonl"
    raw_rec = 0 if full else int(entry.get("max_records", 5000))
    raw_mb = 0.0 if full else float(entry.get("max_mb", 16))
    max_records = raw_rec if raw_rec > 0 else 10**12
    max_bytes = int(raw_mb * 1024 * 1024) if raw_mb > 0 else 10**15
    fmt = entry.get("format", "jsonl")

    if dry_run:
        lim_txt = "unlimited (full)" if (raw_rec == 0 and raw_mb == 0) else f"{max_records} records, {raw_mb} MB"
        print(f"[Dry-Run] Module '{module_name}' -> {out_file.name} (limit: {lim_txt})")
        return

    if out_file.exists():
        print(f"[Dataset] Already exists: {out_file}, skipping.")
        return

    raw_file = get_or_download_raw(module_name, entry)
    if raw_file is None or not raw_file.exists():
        print(f"[Dataset] Warning: could not download {name}.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    written_bytes = 0

    if fmt == "jsonl.zst":
        import zstandard as zstd
        txt = zstd.ZstdDecompressor().decompress(raw_file.read_bytes(), max_output_size=256 * 1024 * 1024).decode("utf-8", errors="ignore")
        with open(out_file, "w", encoding="utf-8") as f:
            for line in txt.splitlines():
                if not line.strip():
                    continue
                rec = normalize_record(json.loads(line))
                if rec:
                    rec_str = json.dumps(rec, ensure_ascii=False) + "\n"
                    b_len = len(rec_str.encode("utf-8"))
                    if written_bytes + b_len > max_bytes:
                        break
                    f.write(rec_str)
                    written_bytes += b_len
                    saved += 1
                    if saved >= max_records:
                        break
    elif fmt == "parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(raw_file)
        try:
            with open(out_file, "w", encoding="utf-8") as f:
                for batch in pf.iter_batches(batch_size=512):
                    for row in batch.to_pylist():
                        rec = normalize_record(row)
                        if rec:
                            rec_str = json.dumps(rec, ensure_ascii=False) + "\n"
                            b_len = len(rec_str.encode("utf-8"))
                            if written_bytes + b_len > max_bytes:
                                break
                            f.write(rec_str)
                            written_bytes += b_len
                            saved += 1
                            if saved >= max_records:
                                break
                    if saved >= max_records or written_bytes >= max_bytes:
                        break
        finally:
            del pf

    print(f"[Dataset] Saved {saved} records ({written_bytes / (1024 * 1024):.2f} MB) -> {out_file}", flush=True)

def main():
    p = argparse.ArgumentParser(description="Trench Dataset Downloader")
    p.add_argument("--datasets", type=str, default=str(ROOT / "datasets.json"))
    p.add_argument("--module", type=str, default="all")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--full", action="store_true", help="Download and extract full datasets without record/size limits")
    args = p.parse_args()

    cfg_path = Path(args.datasets)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {cfg_path}")

    manifest = json.loads(cfg_path.read_text(encoding="utf-8"))
    for mod_name, entries in manifest.items():
        if args.module != "all" and mod_name != args.module:
            continue
        mod_dir = ROOT / "data" / mod_name
        for entry in entries:
            if not entry.get("enabled", True):
                continue
            process_entry(mod_name, entry, mod_dir, dry_run=args.dry_run)

if __name__ == "__main__":
    main()