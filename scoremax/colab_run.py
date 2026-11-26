import base64
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from scoremax.kaggle_job import bundle
from scoremax.vm import bg, sh

ENV = "DATA_DIR=/content/data OUT_DIR=/content/out"
SETUP = """set -e
mkdir -p /content/repo /content/data /content/out /content/logs
tar -xzf /content/bundle.tar.gz -C /content/repo
pip install -q -U timm kaggle >/dev/null 2>&1 || true
if [ ! -f /content/data/test.csv ]; then
  kaggle competitions download -c cats-and-dogs -p /content/data
  unzip -q -o /content/data/cats-and-dogs.zip -d /content/data && rm /content/data/cats-and-dogs.zip
fi
cd /content/repo && DATA_DIR=/content/data python -c "from scoremax.common import build_cache; [print(build_cache(s), flush=True) for s in ('train', 'test')]"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p
echo SETUP_DONE
"""


def creds():
    env = {}
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("KAGGLE_"):
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip("'\"")
    return env


def upload_bundle(account, session):
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as f:
        f.write(base64.b64decode(bundle()))
    r = subprocess.run(
        [str(HERE / "colabx.sh"), account, "upload", "-s", session, f.name, "/content/bundle.tar.gz"],
        capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL,
    )
    return (r.stdout + r.stderr)[-300:]


if __name__ == "__main__":
    mode, account, session = sys.argv[1:4]
    if mode == "setup":
        print(upload_bundle(account, session))
        c = creds()
        script = base64.b64encode(SETUP.encode()).decode()
        print(bg(account, session, "setup", f"export KAGGLE_USERNAME={c['KAGGLE_USERNAME']} KAGGLE_KEY={c['KAGGLE_KEY']}; echo {script} | base64 -d > /content/setup.sh; bash /content/setup.sh"))
    elif mode == "refresh":
        print(upload_bundle(account, session))
        print(sh(account, session, "tar -xzf /content/bundle.tar.gz -C /content/repo && echo refreshed"))
    elif mode == "job":
        name, command = sys.argv[4:6]
        print(bg(account, session, name, f"cd /content/repo && {ENV} {command}"))
