import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scoremax.common import OUT
from scoremax.vm import sh

if __name__ == "__main__":
    account, session, run = sys.argv[1:4]
    skip = sys.argv[4:] or ["_emb.npy"]
    names = [n for n in sh(account, session, f"ls /content/out/{run}").split() if "." in n]
    target = OUT / run
    target.mkdir(parents=True, exist_ok=True)
    done = {n.split("_")[0] for n in names if n.endswith("_log.json")}
    got = 0
    for name in names:
        if name.split("_")[0] not in done and name != "args.json":
            continue
        if any(s in name for s in skip) or (target / name).exists():
            continue
        r = subprocess.run(
            [str(HERE / "colabx.sh"), account, "download", "-s", session, f"/content/out/{run}/{name}", str(target / name)],
            capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL,
        )
        got += (target / name).exists()
        if not (target / name).exists():
            print("FAILED", name, r.stdout[-200:], r.stderr[-200:])
    print(f"{run}: folds done {sorted(done)}, downloaded {got} new files, local files {len(list(target.iterdir()))}")
