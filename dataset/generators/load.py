#!/usr/bin/env python3
"""Verify KV-Bench v1, print stats, export one trace as ready-to-send requests.

    python load.py verify
    python load.py stats
    python load.py export --trace iso-t16 --rate 2 --policy tenant --out runs/iso_t16_tenant.jsonl
    python load.py export --trace reload --pool-tokens 13000 --out runs/reload.jsonl

Only three things are chosen at export time (everything else is frozen in the trace):
  --rate         requests/s: arrival_s = arrival_unit / rate   (ignored for mode=sequential records)
  --policy       tenant -> adds "cache_salt": "tenant-<id>" (vLLM isolates the prefix cache per salt);
                 global / off -> no salt (off = also start the server without prefix caching)
  --pool-tokens  KV pool size from the server log; sets the size of the flush between warm and probe
Slice a trace with head/tail on the output, e.g. `head -n 600`.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.normpath(os.path.join(HERE, "..", "data", "v1"))   # dataset/data/v1
FLUSH_CHUNK_TOKENS = 2048
CHARS_PER_TOKEN = 4.0   # conservative for English prose with the Qwen tokenizer (~4.4): flush slightly OVER-sized


def sha256_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def manifest():
    return json.load(open(os.path.join(V1, "manifest.json")))


def verify():
    m = manifest()
    bad = [k for k, v in m["files"].items() if sha256_file(os.path.join(V1, k)) != v]
    if bad:
        sys.exit(f"MISMATCH: {bad}")
    print(f"ok: {len(m['files'])} files match manifest, fingerprint {m['fingerprint']}")


def stats():
    m = manifest()
    print(f"fingerprint {m['fingerprint']}  tokenizer {m['tokenizer']}")
    print(f"{'trace':18s} {'records':>7s} {'tok min':>8s} {'median':>7s} {'max':>6s}  max_tokens")
    for k, s in m["traces"].items():
        print(f"{k:18s} {s['records']:7d} {s['prompt_tokens_min']:8d} {s['prompt_tokens_median']:7d} "
              f"{s['prompt_tokens_max']:6d}  {s['max_tokens']}")


def export(trace, rate, policy, pool_tokens, out):
    filler = open(os.path.join(V1, "filler.txt"), encoding="utf-8").read()
    chunk_chars = int(FLUSH_CHUNK_TOKENS * CHARS_PER_TOKEN)
    n_out, fl = 0, 0
    with open(os.path.join(V1, trace + ".jsonl"), encoding="utf-8") as src, open(out, "w", encoding="utf-8") as dst:
        for line in src:
            d = json.loads(line)
            reqs = [d]
            if d["kind"] == "flush":        # expand into unique filler requests totalling flush_x * pool
                if not pool_tokens:
                    sys.exit("this trace needs --pool-tokens (the 'GPU KV cache size' line from the server log)")
                n_chunks = -(-int(d["flush_x"] * pool_tokens) // FLUSH_CHUNK_TOKENS)
                reqs = []
                for c in range(n_chunks):
                    start = (fl * 7919 + c * chunk_chars) % (len(filler) - chunk_chars)
                    reqs.append(dict(d, kind="request", phase="flush", max_tokens=1, prompt_tokens=None,
                                     req_id=f"{d['req_id']}-f{c:04d}",
                                     prompt=f"[filler {fl}-{c}] " + filler[start:start + chunk_chars]))
                fl += 1
            for r in reqs:
                body = dict(r, min_tokens=r["max_tokens"], ignore_eos=True, temperature=0,
                            arrival_s=0.0 if r.get("mode") == "sequential" else round(r["arrival_unit"] / rate, 6),
                            policy=policy, dataset_fingerprint=manifest()["fingerprint"])
                if policy == "tenant":
                    body["cache_salt"] = f"tenant-{r['tenant']}"
                dst.write(json.dumps(body, ensure_ascii=False, separators=(",", ":")) + "\n")
                n_out += 1
    print(f"wrote {n_out} requests to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["verify", "stats", "export"])
    ap.add_argument("--trace")
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--policy", choices=["off", "global", "tenant"], default="global")
    ap.add_argument("--pool-tokens", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "verify": verify()
    elif a.cmd == "stats": stats()
    else:
        if not (a.trace and a.out): ap.error("export needs --trace and --out")
        export(a.trace, a.rate, a.policy, a.pool_tokens, a.out)
