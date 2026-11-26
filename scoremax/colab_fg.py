import base64
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from scoremax.colab_run import SETUP, creds, upload_bundle
from scoremax.common import OUT

LOCAL = OUT / "logs"
CODE = """import base64, subprocess
subprocess.run(base64.b64decode("{cmd}").decode(), shell=True, cwd="/content")
print("FOREGROUND_DONE")
"""


def colab(account, *args, timeout=600):
    return subprocess.run([str(HERE / "colabx.sh"), account, *args], capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)


def start(account, session, commands):
    c = creds()
    setup = base64.b64encode(SETUP.encode()).decode()
    script = (
        f"export KAGGLE_USERNAME={c['KAGGLE_USERNAME']} KAGGLE_KEY={c['KAGGLE_KEY']} DATA_DIR=/content/data OUT_DIR=/content/out; "
        f"mkdir -p /content/logs; echo {setup} | base64 -d > /content/setup.sh; bash /content/setup.sh > /content/logs/setup.log 2>&1; cd /content/repo; "
        + "; ".join(f"{cmd} >> /content/logs/job.log 2>&1" for cmd in commands)
    )
    code = CODE.format(cmd=base64.b64encode(script.encode()).decode())
    LOCAL.mkdir(parents=True, exist_ok=True)
    source = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    source.write(code)
    source.close()
    log = open(LOCAL / f"colab_{session}.out", "w")
    p = subprocess.Popen(
        [str(HERE / "colabx.sh"), account, "exec", "-s", session, "-f", source.name, "--timeout", "0"],
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
    )
    return p.pid


def fetch(account, session, remote, local):
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    r = colab(account, "download", "-s", session, remote, str(local))
    return local.exists(), (r.stdout + r.stderr)[-300:]


def log(account, session, name="job", lines=4):
    target = LOCAL / f"{session}_{name}.log"
    if target.exists():
        target.unlink()
    ok, message = fetch(account, session, f"/content/logs/{name}.log", target)
    if not ok:
        return f"[no {name}.log] {message.strip()[-200:]}"
    keep = [l for l in target.read_text(errors="replace").splitlines() if any(k in l for k in ("fold", "DONE", "Error", "Traceback", "OutOfMemory", "skip"))]
    return "\n".join(l[:260] for l in keep[-lines:]) or "(no fold lines yet)"


def pull(account, session, run):
    listing = colab(account, "ls", "-s", session, f"/content/out/{run}").stdout
    names = [t for t in listing.replace("\n", " ").split() if t.endswith((".npy", ".json", ".npz"))]
    names = [n.split("/")[-1] for n in names]
    done = {n.split("_")[0] for n in names if n.endswith("_log.json")}
    target = OUT / run
    got = 0
    for name in names:
        if name.split("_")[0] not in done and name != "args.json":
            continue
        if "_emb" in name or (target / name).exists():
            continue
        ok, _ = fetch(account, session, f"/content/out/{run}/{name}", target / name)
        got += ok
    return f"{run}@{session}: folds done {sorted(done)}, downloaded {got}"


if __name__ == "__main__":
    mode, account, session = sys.argv[1:4]
    if mode == "start":
        print(upload_bundle(account, session).strip()[-120:])
        print("local pid", start(account, session, sys.argv[4:]))
    elif mode == "log":
        print(log(account, session, *(sys.argv[4:5] or ["job"])))
    elif mode == "pull":
        print(pull(account, session, sys.argv[4]))
