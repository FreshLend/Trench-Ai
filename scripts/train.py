import sys
import argparse
import os
import sys
import time
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def main():
    p = argparse.ArgumentParser(description="Continuous Training Runner for Trench")
    p.add_argument("--mode", type=str, default="train-base", choices=["train-base", "train-module"])
    p.add_argument("--module", type=str, default=None)
    p.add_argument("--profile", type=str, default="auto")
    p.add_argument("--steps-per-cycle", type=int, default=600)
    p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = p.parse_args()

    tok_file = ROOT / "artifacts" / "tokenizer.json"
    if not tok_file.exists():
        print("[Runner] Building vocabulary first...", flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", "trench.cli", "--mode", "build-vocab", "--profile", args.profile],
            cwd=str(ROOT),
            check=True,
        )

    cycle = 1
    print(f"[Runner] Starting continuous {args.mode} (profile={args.profile}, threads={args.threads}). Press Ctrl+C to stop.", flush=True)
    try:
        while True:
            print(f"\n=== Cycle #{cycle} (+{args.steps_per_cycle} steps) ===", flush=True)
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "trench.cli",
                "--mode",
                args.mode,
                "--profile",
                args.profile,
                "--steps",
                str(args.steps_per_cycle),
                "--threads",
                str(args.threads),
            ]
            if args.mode == "train-module" and args.module:
                cmd.extend(["--module", args.module])

            proc = subprocess.run(cmd, cwd=str(ROOT))
            if proc.returncode != 0:
                print(f"[Runner] Exited with code {proc.returncode}, retrying in 10s...", flush=True)
                time.sleep(10)
            else:
                cycle += 1
    except KeyboardInterrupt:
        print("\n[Runner] Stopped by user. Checkpoint saved in artifacts/.", flush=True)

if __name__ == "__main__":
    main()