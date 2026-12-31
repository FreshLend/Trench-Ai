import os
import sys
import atexit
from pathlib import Path
from trench.core.config import BASE_DIR

def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        exit_code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        kernel32.CloseHandle(handle)
        return exit_code.value == 259
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

def acquire_lock(lock_name: str, conflict_names=(), artifacts_dir: Path = None):
    lock_dir = Path(artifacts_dir) if artifacts_dir is not None else (BASE_DIR / "artifacts")
    lock_dir.mkdir(parents=True, exist_ok=True)

    for name in (lock_name, *conflict_names):
        path = lock_dir / f"{name}.lock"
        if path.exists():
            try:
                old_pid = int(path.read_text(encoding="utf-8").strip())
                if is_pid_alive(old_pid):
                    print(f"[Lock] Cannot start '{lock_name}': process '{name}' is already running (PID {old_pid}).")
                    sys.exit(1)
            except ValueError:
                pass
            except OSError:
                pass

    my_path = lock_dir / f"{lock_name}.lock"
    my_path.write_text(str(os.getpid()), encoding="utf-8")

    def release():
        if my_path.exists():
            try:
                current_pid = int(my_path.read_text(encoding="utf-8").strip())
                if current_pid == os.getpid():
                    my_path.unlink()
            except Exception:
                pass

    atexit.register(release)
    return my_path