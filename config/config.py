#!/usr/bin/env python3
"""config.py: reads config/config.yaml (or the file named in $CONFIG).

Python:  from config import CFG, ROOT, RES          CFG["server"]["port"]
Bash:    eval "$(python config/config.py)"         $SERVER_PORT, "${EXPERIMENTS_SHARING_TRACES}" (lists become words)
"""
import os, shlex, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))            # repository root
CFG = yaml.safe_load(open(os.environ.get("CONFIG") or f"{ROOT}/config/config.yaml"))
RES = f"{ROOT}/results/{CFG['tag']}"
URL = f"http://localhost:{CFG['server']['port']}"
MODEL = CFG["model"]["id"]
path = lambda p: os.path.normpath(os.path.join(ROOT, p))                      # config paths are relative to ROOT


def shell(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict): shell(v, f"{prefix}{k}_")
        else: print(f"{prefix}{k}".upper() + "=" + shlex.quote(" ".join(map(str, v)) if isinstance(v, list) else "" if v is None else str(v)))


if __name__ == "__main__":
    shell(CFG)
