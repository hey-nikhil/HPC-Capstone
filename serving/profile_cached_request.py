"""One profiled batch of cached requests: warm, then torch profiler (vLLM /start_profile) around 3 requests.
Server must run with --profiler-config '{"profiler":"torch","torch_profiler_dir":DIR}'. Usage: serving/profile_cached_request.py [prefix] [new]"""
import json, random, sys, time, urllib.request
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../config"))   # config/
from config import URL as U, MODEL as M
P = int(sys.argv[1]) if len(sys.argv) > 1 else 1024; N = int(sys.argv[2]) if len(sys.argv) > 2 else 170
def post(path, body=None):
    q = urllib.request.Request(U + path, data=json.dumps(body).encode() if body else b"", method="POST", headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(q, timeout=300).read()
rng = random.Random(3); pre = [rng.randrange(1000, 30000) for _ in range(P)]
def send():
    t = time.perf_counter(); post("/v1/completions", dict(model=M, prompt=pre + [rng.randrange(1000, 30000) for _ in range(N)], max_tokens=1, temperature=0))
    return (time.perf_counter() - t) * 1e3
post("/reset_prefix_cache"); send()
print("warm:", [round(send(), 1) for _ in range(15)])
post("/start_profile"); print("profiled:", [round(send(), 1) for _ in range(3)]); post("/stop_profile")
