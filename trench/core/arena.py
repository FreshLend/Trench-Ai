import ast
import re
import sys
import json
import math
import shutil
import random
import tempfile
import subprocess
from html.parser import HTMLParser
from pathlib import Path
import torch
from trench.core.data import DynamicModuleDataset, discover_all_modules

class SimpleHTMLValidator(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.errors = 0

    def handle_starttag(self, tag, attrs):
        if tag.lower() not in {"br", "hr", "img", "input", "meta", "link", "source", "area", "base", "col", "embed", "param", "track", "wbr"}:
            self.stack.append(tag.lower())

    def handle_endtag(self, tag):
        t = tag.lower()
        if self.stack and self.stack[-1] == t:
            self.stack.pop()
        else:
            self.errors += 1

def verify_python_code(code: str, test_code: str = "", timeout: float = 3.0) -> float:
    try:
        ast.parse(code)
    except SyntaxError:
        return 0.0
    if not test_code.strip():
        return 0.85
    full_script = f"{code}\n\n{test_code}\n"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(full_script)
            tmp_path = tf.name
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        Path(tmp_path).unlink(missing_ok=True)
        return 1.0 if proc.returncode == 0 else 0.35
    except Exception:
        return 0.25

def verify_rust_code(code: str, timeout: float = 5.0) -> float:
    if code.count("{") != code.count("}") or code.count("(") != code.count(")") or code.count("[") != code.count("]"):
        return 0.0
    rustc = shutil.which("rustc")
    if rustc:
        wrapped = code if "fn main" in code else f"#![allow(dead_code)]\n{code}\nfn main() {{}}\n"
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                src = Path(tmpdir) / "check.rs"
                out = Path(tmpdir) / "check.rmeta"
                src.write_text(wrapped, encoding="utf-8")
                proc = subprocess.run(
                    [rustc, "--edition=2021", "--emit=metadata", str(src), "-o", str(out)],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                return 1.0 if proc.returncode == 0 else 0.3
        except Exception:
            pass
    has_rust_kw = any(k in code for k in ("fn ", "struct ", "impl ", "enum ", "let ", "pub ", "match "))
    return 0.8 if has_rust_kw else 0.2

def verify_web_code(lang: str, code: str, timeout: float = 3.0) -> float:
    if code.count("{") != code.count("}") or code.count("(") != code.count(")"):
        return 0.0
    if lang == "html":
        parser = SimpleHTMLValidator()
        try:
            parser.feed(code)
            return 0.9 if parser.errors == 0 else 0.4
        except Exception:
            return 0.1
    if lang in ("js", "javascript"):
        node = shutil.which("node")
        if node:
            try:
                with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
                    tf.write(code)
                    tmp_path = tf.name
                proc = subprocess.run([node, "--check", tmp_path], capture_output=True, text=True, timeout=timeout)
                Path(tmp_path).unlink(missing_ok=True)
                return 1.0 if proc.returncode == 0 else 0.25
            except Exception:
                pass
    return 0.8 if len(code.strip()) > 8 else 0.1

def evaluate_code_blocks(text: str, test_code: str = "") -> float:
    blocks = re.findall(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", text, flags=re.DOTALL)
    if not blocks:
        return -1.0
    scores = []
    for lang_raw, body in blocks:
        lang = lang_raw.strip().lower()
        body = body.strip()
        if not body:
            continue
        if lang in ("python", "py", ""):
            scores.append(verify_python_code(body, test_code=test_code))
        elif lang in ("rust", "rs"):
            scores.append(verify_rust_code(body))
        elif lang in ("html", "css", "js", "javascript"):
            scores.append(verify_web_code(lang, body))
        else:
            balanced = body.count("{") == body.count("}") and body.count("(") == body.count(")")
            scores.append(0.75 if balanced else 0.2)
    return sum(scores) / len(scores) if scores else 0.0

def score_reasoning_and_constraints(output: str, reference: str = "", prompt: str = "") -> float:
    score = 0.5
    has_think_ref = "<think>" in reference and "</think>" in reference
    has_think_out = "<think>" in output and "</think>" in output
    if has_think_ref:
        if has_think_out:
            think_body = output.split("<think>", 1)[1].split("</think>", 1)[0].strip()
            words = think_body.split()
            if len(words) >= 4:
                ttr = len(set(words)) / float(len(words))
                score = 0.4 + 0.6 * min(1.0, ttr * 1.4)
            else:
                score = 0.2
        else:
            score = 0.1
    else:
        words = output.split()
        if words:
            ttr = len(set(words)) / float(len(words))
            score = 0.5 + 0.5 * min(1.0, ttr * 1.3)
        else:
            score = 0.0

    m_blocks = re.search(r"(\d+)\s*(?:markdown\s*)?(?:code\s*)?blocks?", prompt.lower())
    if m_blocks:
        expected_blocks = int(m_blocks.group(1))
        actual_blocks = len(re.findall(r"```", output)) // 2
        if actual_blocks == expected_blocks:
            score = min(1.0, score + 0.25)
        else:
            score *= 0.4
    return max(0.0, min(1.0, score))

def extract_final_answer(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip()

def score_exact_and_numeric(output: str, reference: str) -> float:
    ans_out = extract_final_answer(output)
    ans_ref = extract_final_answer(reference)
    if not ans_ref:
        return 0.5
    nums_ref = re.findall(r"-?\d+(?:\.\d+)?", ans_ref)
    nums_out = re.findall(r"-?\d+(?:\.\d+)?", ans_out)
    if nums_ref:
        target_num = nums_ref[-1]
        if target_num in nums_out:
            return 1.0
        return 0.0
    ref_tokens = set(re.findall(r"\w+", ans_ref.lower()))
    out_tokens = set(re.findall(r"\w+", ans_out.lower()))
    if not ref_tokens:
        return 0.5
    overlap = len(ref_tokens & out_tokens) / float(len(ref_tokens))
    return min(1.0, overlap * 1.2)

def score_tools_and_media(output: str, reference: str) -> float:
    checks = []
    if "<tool>" in reference:
        m = re.search(r"<tool>(.*?)</tool>", output, flags=re.DOTALL)
        if not m:
            checks.append(0.0)
        else:
            try:
                parsed = json.loads(m.group(1).strip())
                checks.append(1.0 if isinstance(parsed, dict) and "name" in parsed else 0.4)
            except Exception:
                checks.append(0.1)
    for tag in ("image", "audio", "video"):
        if f"<{tag}>" in reference:
            checks.append(1.0 if (f"<{tag}>" in output and f"</{tag}>" in output) else 0.0)
    if not checks:
        return -1.0
    return sum(checks) / len(checks)

def detect_honest_refusal(text: str) -> bool:
    low = extract_final_answer(text).lower()
    markers = (
        "i don't know",
        "i do not know",
        "not sure",
        "cannot verify",
        "no information",
        "does not exist",
        "unknown",
        "need more context",
        "provide the",
        "не знаю",
        "не уверен",
        "нет данных",
        "не существует",
        "уточните",
        "недостаточно контекста",
    )
    return any(m in low for m in markers)

def compute_rlvr_reward(prompt: str, completion: str, reference: str = "", test_code: str = "", is_trap: bool = False) -> float:
    if is_trap:
        if detect_honest_refusal(completion):
            return 0.8
        return -1.0

    r_reason = score_reasoning_and_constraints(completion, reference=reference, prompt=prompt)
    code_score = evaluate_code_blocks(completion, test_code=test_code)
    tool_score = score_tools_and_media(completion, reference=reference)

    if code_score >= 0.0:
        task_reward = code_score
    elif tool_score >= 0.0:
        task_reward = tool_score
    else:
        task_reward = score_exact_and_numeric(completion, reference)

    total = 0.35 * r_reason + 0.65 * task_reward
    return max(-1.0, min(1.0, total))

def split_prompt_and_reference(raw_text: str):
    if "<|user|>" in raw_text and "<|assistant|>" in raw_text:
        u_part = raw_text.split("<|user|>", 1)[1]
        prompt = u_part.split("<|endoftext|>", 1)[0].strip()
        a_part = u_part.split("<|assistant|>", 1)[1]
        ref = a_part.split("<|endoftext|>", 1)[0].strip()
        return prompt, ref
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) >= 2:
        mid = max(1, len(lines) // 2)
        return "\n".join(lines[:mid]), "\n".join(lines[mid:])
    half = max(8, len(raw_text) // 2)
    return raw_text[:half].strip(), raw_text[half:].strip()

def synthesize_hallucination_trap(prompt: str) -> str:
    fake_id = f"leviathan_nonexistent_fn_{random.randint(1000, 9999)}"
    return f"{prompt}\nExplain the exact internal parameters and return signature of `{fake_id}` from this context."

@torch.no_grad()
def generate_deterministic(model, tokenizer, prompt: str, device: str, max_new_tokens: int = 96) -> str:
    prefix = f"<|user|>{prompt}<|endoftext|><|assistant|>"
    p_ids = torch.tensor([tokenizer.encode(prefix)], dtype=torch.long, device=device)
    p_ids = p_ids[:, -model.cfg.max_seq_len :]
    stop_seqs = [tokenizer.encode("<|user|>")]
    out_ids = model.generate(
        p_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_k=1,
        stop_sequences=stop_seqs,
        update_titans=False,
    )
    gen = out_ids[0, p_ids.size(1) :].tolist()
    txt = tokenizer.decode(gen, skip_special_tokens=False)
    for cut_tag in ("<|user|>", "<|endoftext|>"):
        if cut_tag in txt:
            txt = txt.split(cut_tag, 1)[0]
    return txt.replace("<|assistant|>", "").strip()

@torch.no_grad()
def compute_holdout_perplexity_score(model, tokenizer, texts: list, device: str, min_samples: int = 16):
    if not texts:
        return None
    usable = [item for item in texts if item.get("text", "")]
    if len(usable) < min_samples:
        return None
    model.eval()
    total_loss = 0.0
    count = 0
    for item in usable[: min(len(usable), 64)]:
        raw = item.get("text", "")
        ids = tokenizer.encode(raw, add_eos=True)
        if len(ids) < 6:
            continue
        t = torch.tensor([ids[: model.cfg.max_seq_len]], dtype=torch.long, device=device)
        _, loss = model(t[:, :-1], targets=t[:, 1:])
        if loss is not None and not math.isnan(loss.item()):
            total_loss += loss.item()
            count += 1
    model.train()
    if count < min_samples:
        return None
    avg_loss = total_loss / count
    return round(min(100.0, 100.0 * math.exp(-max(0.0, avg_loss - 0.3) / 3.0)), 2)

def evaluate_benchmark_file(model, tokenizer, bench_path: Path, device: str, max_samples: int = 32) -> float:
    items = []
    try:
        with open(bench_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if "prompt" in obj:
                    items.append(obj)
                if len(items) >= max_samples:
                    break
    except Exception:
        return 0.0

    if not items:
        return 0.0

    scores = []
    for obj in items:
        prompt = str(obj["prompt"])
        ref = str(obj.get("reference", ""))
        test_code = str(obj.get("test_code", ""))
        pred = generate_deterministic(model, tokenizer, prompt, device, max_new_tokens=128)
        r = compute_rlvr_reward(prompt, pred, reference=ref, test_code=test_code, is_trap=False)
        scores.append(max(0.0, r) * 100.0)
    return round(sum(scores) / len(scores), 2)

def run_full_exam(model, tokenizer, cfg, device: str, benchmark_filter: str = None) -> dict:
    model.eval()
    results = {}
    trap_prompts = []

    modules = discover_all_modules(cfg.data_dir)
    for mod_name, mod_path in modules.items():
        ds = DynamicModuleDataset(mod_name, mod_path, tokenizer)
        holdout_items = ds.collect_holdout_texts(max_items=24)
        if not holdout_items:
            continue

        ppl_score = compute_holdout_perplexity_score(model, tokenizer, holdout_items, device)
        task_scores = []
        for item in holdout_items[:8]:
            if item.get("type") != "text":
                continue
            prompt, ref = split_prompt_and_reference(item["text"])
            if not prompt:
                continue
            if len(trap_prompts) < 8:
                trap_prompts.append(synthesize_hallucination_trap(prompt[:200]))
            pred = generate_deterministic(model, tokenizer, prompt, device, max_new_tokens=96)
            r = compute_rlvr_reward(prompt, pred, reference=ref, is_trap=False)
            task_scores.append(max(0.0, r) * 100.0)

        gen_score = (sum(task_scores) / len(task_scores)) if task_scores else None

        if ppl_score is None and gen_score is None:
            continue
        if ppl_score is None:
            module_score = gen_score
        elif gen_score is None:
            module_score = ppl_score
        else:
            module_score = 0.45 * ppl_score + 0.55 * gen_score
        results[f"module:{mod_name}"] = round(module_score, 2)

    if trap_prompts:
        honest_hits = 0
        for tp in trap_prompts:
            pred = generate_deterministic(model, tokenizer, tp, device, max_new_tokens=64)
            if detect_honest_refusal(pred):
                honest_hits += 1
        results["calibration:anti_hallucination"] = round((honest_hits / len(trap_prompts)) * 100.0, 2)

    bench_dir = Path(cfg.benchmarks_dir)
    if bench_dir.exists():
        for bp in sorted(bench_dir.glob("*.jsonl")):
            if benchmark_filter and benchmark_filter != "all" and bp.stem != benchmark_filter:
                continue
            b_score = evaluate_benchmark_file(model, tokenizer, bp, device)
            results[f"bench:{bp.stem}"] = b_score

    valid_values = [v for v in results.values() if v is not None]
    if valid_values:
        intel_index = round(sum(valid_values) / len(valid_values), 2)
    else:
        intel_index = 0.0

    if intel_index >= 85.0:
        grade = "S"
    elif intel_index >= 70.0:
        grade = "A"
    elif intel_index >= 55.0:
        grade = "B"
    elif intel_index >= 40.0:
        grade = "C"
    else:
        grade = "D"

    print("\n================ TRENCH EVALUATION REPORT ================")
    for k, v in results.items():
        if v is None:
            print(f"  {k:<32} :    N/A")
        else:
            print(f"  {k:<32} : {v:6.2f} / 100.00")
    print("----------------------------------------------------------")
    print(f"  Intelligence Index               : {intel_index:6.2f} / 100.00")
    print(f"  Overall Grade                    : {grade}")
    print("==========================================================\n")

    model.train()
    return {"scores": results, "intelligence_index": intel_index, "grade": grade}