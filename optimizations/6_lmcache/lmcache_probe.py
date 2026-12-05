#!/usr/bin/env python3
"""lmcache_probe.py: TTFT of a reload from LMCache's CPU tier, use_layerwise on vs off (server started by lmcache_server.sh).

Each repeat: (1) cold request with a fresh random prefix (TTFT = recompute), which LMCache stores; (2) drop the GPU prefix
cache; (3) reload request = same prefix + a *different* suffix (TTFT = reload), so exactly n tokens must come from LMCache.
A short primer (150 tokens, under the 256-token chunk, so never stored) runs before each timed request to keep the GPU clock up.
Rows where cached != n are kept with ok=0 and excluded from summaries. The token ids depend on (session, n, new, rep) only,
so both modes send identical prompts. Output: results/mha/lmcache/<mode>_s<session>.csv

  python optimizations/6_lmcache/lmcache_probe.py run --mode off --session 1 [--reps 12] [--quick]
  python optimizations/6_lmcache/lmcache_probe.py summary
"""
import argparse, csv, glob, http.client, json, os, random, statistics as st, time
M = os.environ.get("MODEL", "Qwen/Qwen1.5-0.5B-Chat")      # the box run sets MODEL
NS, NEWS, OUT = [512, 1024, 2048, 3072], [24, 170, 512], "results/mha/lmcache"


def post(path):
    c = http.client.HTTPConnection("localhost", 8000, timeout=300); c.request("POST", path, b""); r = c.getresponse(); r.read(); assert r.status == 200, (path, r.status)


class Conn:                               # one keep-alive connection; TTFT = first byte of the streamed body
    def __init__(self): self.c = http.client.HTTPConnection("localhost", 8000, timeout=300)

    def send(self, prompt, max_tokens=1):
        body = json.dumps(dict(model=M, prompt=prompt, max_tokens=max_tokens, temperature=0, stream=True, ignore_eos=True,
                               stream_options={"include_usage": True})).encode()
        t0 = time.monotonic_ns(); self.c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        r = self.c.getresponse(); t1 = time.monotonic_ns(); first = cached = None; buf = b""
        while chunk := r.read1(65536):
            if first is None: first = time.monotonic_ns()
            buf += chunk
        for line in buf.split(b"\n"):
            if line.startswith(b"data: {") and b'"usage"' in line:
                d = (json.loads(line[6:]).get("usage") or {}).get("prompt_tokens_details") or {}; cached = d.get("cached_tokens") or cached
        return t0, t1, first, time.monotonic_ns(), cached


def ids(tag, k):
    r = random.Random(tag); return [r.randrange(1000, 150000) for _ in range(k)]


def run(a):
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{'quick_' if a.quick else ''}{a.mode}_s{a.session}.csv"
    pts = [(1024, 170)] if a.quick else [(n, w) for n in NS for w in NEWS]
    order = random.Random(a.session).sample(pts, len(pts))
    c = Conn(); rows = []
    prime = lambda k: c.send(ids(f"prime{k}", 150), max_tokens=16)
    def ttft(p):
        t0, _, first, _, cached = c.send(p); return (first - t0) / 1e6, cached or 0
    for n, new in order:
        for r in range(-2, a.reps):                                   # 2 warm-up repeats are dropped
            tag = f"{a.session}-{n}-{new}-{r}"; pre = ids("p" + tag, n)
            prime(f"c{tag}"); cold, cc = ttft(pre + ids("a" + tag, new))
            time.sleep(0.4); post("/reset_prefix_cache")
            prime(f"r{tag}"); rel, rc = ttft(pre + ids("b" + tag, new))
            prime(f"h{tag}"); hit, hc = ttft(pre + ids("c" + tag, new))          # prefix now on the GPU: engine floor, no load
            if r >= 0:
                rows.append(dict(mode=a.mode, session=a.session, n=n, new=new, rep=r, kind="cold", ttft_ms=cold, cached=cc, ok=int(cc == 0)))
                rows.append(dict(mode=a.mode, session=a.session, n=n, new=new, rep=r, kind="reload", ttft_ms=rel, cached=rc, ok=int(rc == n)))
                rows.append(dict(mode=a.mode, session=a.session, n=n, new=new, rep=r, kind="hit", ttft_ms=hit, cached=hc, ok=int(hc == n)))
        print(f"n={n} new={new}: reload ok {sum(x['ok'] for x in rows if x['n'] == n and x['new'] == new and x['kind'] == 'reload')}/{a.reps}", flush=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", path)


def summary(a):
    rows = [r for p in sorted(glob.glob(f"{OUT}/o[nf]*_s*.csv")) for r in csv.DictReader(open(p))]
    med = lambda mode, n, new, kind, s: st.median(float(r["ttft_ms"]) for r in rows if (r["mode"], int(r["n"]), int(r["new"]), r["kind"], int(r["session"]), r["ok"]) == (mode, n, new, kind, s, "1"))
    sess = sorted({int(r["session"]) for r in rows}); out = []
    for n in NS:
        for new in NEWS:
            off, on, cold = ([med(m, n, new, k, s) for s in sess] for m, k in (("off", "reload"), ("on", "reload"), ("off", "cold")))
            out.append(dict(n=n, new=new, cold_ms=round(st.median(cold), 1), off_ms=round(st.median(off), 1), off_min=round(min(off), 1), off_max=round(max(off), 1),
                            on_ms=round(st.median(on), 1), on_min=round(min(on), 1), on_max=round(max(on), 1),
                            saving_ms=round(st.median(off) - st.median(on), 1), speedup=round(st.median(off) / st.median(on), 2)))
    w = csv.DictWriter(open(f"{OUT}/summary.csv", "w", newline=""), fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    bad = [r for r in rows if r["ok"] != "1"]; print("sessions", sess, "rows", len(rows), "not-ok", len(bad))
    for r in out: print(*r.values(), sep="\t")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "summary"]); p.add_argument("--mode", choices=["off", "on", "native", "plain"]); p.add_argument("--session", type=int)
    p.add_argument("--ns"); p.add_argument("--news"); p.add_argument("--out", default=OUT)   # e.g. --ns 1024,6144 --news 24,600
    p.add_argument("--reps", type=int, default=12); p.add_argument("--quick", action="store_true")
    a = p.parse_args(); OUT = a.out
    if a.ns: NS = [int(x) for x in a.ns.split(",")]
    if a.news: NEWS = [int(x) for x in a.news.split(",")]
    {"run": run, "summary": summary}[a.cmd](a)
