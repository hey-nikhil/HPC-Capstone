# Sends reload-trace requests one at a time; torch profiler on only around one cached hit and one CPU reload.
import json, time, urllib.request, sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../config"))   # config/
from config import URL as U, MODEL as M
R = [json.loads(l) for l in open(sys.argv[1])]
def post(path, body=None):
    q = urllib.request.Request(U + path, data=json.dumps(body).encode() if body else b"", method="POST", headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(q, timeout=300)
def send(r):
    t = time.perf_counter(); out = post("/v1/completions", dict(model=M, prompt=r["prompt"], max_tokens=1, temperature=0)).read()
    u = json.loads(out)["usage"]; return (time.perf_counter() - t) * 1e3, (u.get("prompt_tokens_details") or {}).get("cached_tokens"), u["prompt_tokens"]
def group(n):   # first group with this prefix length: warm, hit, flush..., probe
    g = next(r["group"] for r in R if r["n_prefix"] == n); return [r for r in R if r["group"] == g]
post("/reset_prefix_cache")
for r in group(128)[:2]: send(r)                                     # warm the engine
a = group(1024); print("warm 1024:", send(a[0]))
post("/start_profile"); print("HIT 1024 (profiled):", send(a[1])); post("/stop_profile")
b = group(3072); print("warm 3072:", send(b[0]))
for r in b[2:-1]: send(r)                                            # flush: evicts the prefix from the GPU
post("/start_profile"); print("PROBE 3072 (profiled, reload):", send(b[-1])); post("/stop_profile")
