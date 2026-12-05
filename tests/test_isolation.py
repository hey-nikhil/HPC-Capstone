"""test_isolation.py: per-tenant cache_salt must stop cross-tenant prefix-cache hits. Runs only against our own
local vLLM server (prefix caching on, --enable-prompt-tokens-details); skipped if none is up.

    ../.venv/bin/python -m pytest -q tests/test_isolation.py

Evidence per request: usage.prompt_tokens_details.cached_tokens in the response (tokens served from the prefix cache).
The prompt is a KV-Bench iso-t04 prompt (~1,821 tokens, 28 full 64-token blocks), so a hit is unmistakable.
"""
import json, os, sys, time, urllib.request
import pytest

for d in ("config", "analysis"): sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d))
from config import CFG, MODEL, URL, path

TRACE = path(CFG["paths"]["data"]) + "/v1/iso-t04.jsonl"


def up():
    try: return urllib.request.urlopen(URL + "/health", timeout=2).status == 200
    except Exception: return False


def cached(prompt, salt=None):
    body = dict(model=MODEL, prompt=prompt, max_tokens=1, temperature=0)
    if salt: body["cache_salt"] = salt
    req = urllib.request.Request(URL + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    u = json.load(urllib.request.urlopen(req, timeout=60))["usage"]
    return (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, u["prompt_tokens"]


@pytest.mark.skipif(not up(), reason="no local vLLM server")
def test_salt_isolates_tenants():
    urllib.request.urlopen(urllib.request.Request(URL + "/reset_prefix_cache", data=b"", method="POST"))
    p = f"isolation test {time.time()} " + json.loads(open(TRACE).readline())["prompt"]   # unique: no earlier run can hit
    a1, n = cached(p, "tenant-A")
    a2, _ = cached(p, "tenant-A")
    b, _ = cached(p, "tenant-B")
    g, _ = cached(p)
    print(f"prompt {n} tokens; cached: A first {a1}, A again {a2}, B {b}, no salt {g}")
    assert a1 == 0                       # cold
    assert a2 >= n - 64                  # same tenant: every full block but the last partial one is reused
    assert b == 0                        # other tenant: no hit on A's blocks
    assert g == 0                        # unsalted request: no hit on salted blocks either


def reload_bytes():   # bytes copied CPU tier -> GPU so far (0 or absent without a tier)
    for line in urllib.request.urlopen(URL + "/metrics").read().decode().splitlines():
        if line.startswith("vllm:kv_offload_total_bytes_total") and 'transfer_type="CPU_to_GPU"' in line:
            return float(line.split()[-1])
    return None


@pytest.mark.skipif(not up() or reload_bytes() is None, reason="no local vLLM server with a CPU tier (--offload)")
def test_salt_isolates_tenants_in_cpu_tier():
    # A's blocks are pushed out of the GPU pool (14,976 tokens) by 12 unique ~1.8K-token prompts, so they live only in
    # the CPU tier. B and an unsalted request must still miss; A must hit, and that hit must be a CPU -> GPU reload.
    urllib.request.urlopen(urllib.request.Request(URL + "/reset_prefix_cache", data=b"", method="POST"))
    p = f"tier isolation test {time.time()} " + json.loads(open(TRACE).readline())["prompt"]
    a1, n = cached(p, "tenant-A")
    for i in range(12): cached(f"flood {i} {time.time()} " + p)
    r0 = reload_bytes()
    b, _ = cached(p, "tenant-B")
    g, _ = cached(p)
    r1 = reload_bytes()
    a2, _ = cached(p, "tenant-A")
    r2 = reload_bytes()
    print(f"prompt {n} tokens; cached: A first {a1}, B {b}, no salt {g}, A after flood {a2}; "
          f"reload MB during B+unsalted {(r1 - r0) / 1e6:.1f}, during A {(r2 - r1) / 1e6:.1f}")
    assert a1 == 0
    assert b == 0 and g == 0 and r1 == r0     # other tenants: no hit and nothing reloaded for them
    assert a2 >= n - 64 and r2 > r1           # same tenant: full hit served from the CPU tier
