import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scoremax.vm import sh


def kg(*args, timeout=60):
    try:
        return subprocess.run([str(HERE / "kg.sh"), *args], capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired as error:
        return (error.stdout or b"").decode(errors="replace") if isinstance(error.stdout, bytes) else (error.stdout or "")


def kernel(slug, lines=3):
    status = kg("kernels", "status", f"vumenira/{slug}").strip().splitlines()
    print(f"== {slug}: {status[-1].split('status')[-1].strip() if status else '?'}")
    log = kg("kernels", "logs", "-f", f"vumenira/{slug}", timeout=20)
    keep = [l for l in log.splitlines() if "[gpu" in l or "Error" in l or "Traceback" in l or "KERNEL DONE" in l]
    for line in keep[-lines:]:
        print("  ", line[:230])


if __name__ == "__main__":
    print(time.strftime("%H:%M UTC", time.gmtime()))
    for arg in sys.argv[1:]:
        if ":" in arg:
            account, session, command = arg.split(":", 2)
            print(f"== vm {account}/{session}")
            print("  ", "\n   ".join(sh(account, session, command).strip().splitlines()[-6:]))
        else:
            kernel(arg)
    subs = kg("competitions", "submissions", "-c", "cats-and-dogs").splitlines()[2:4]
    for line in subs:
        parts = line.split()
        print("sub:", parts[1], parts[-2] if "COMPLETE" not in parts[-1] else "", parts[-1])
