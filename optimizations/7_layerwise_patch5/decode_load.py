#!/usr/bin/env python3
"""decode_load.py: reload TTFT and the stall of other users while D background requests decode (server from lmcache_server.sh).

One round: 6 cold requests store their prefixes in the CPU tier; GPU prefix cache is reset; D background streams start decoding;
then each prefix is reloaded once with a new suffix (one at a time, 0.5 s apart), so exactly n tokens must come from the CPU tier.
Per reload: TTFT, cached tokens, and stall = the longest gap between two tokens of any background stream that overlaps [send, first token].
Outside those windows the same gaps give the normal ITL. Rows with cached != n get ok=0 (off mode: cached != 0). Output: results/mha/decode_load/<mode>_s<session>.csv

  python optimizations/7_layerwise_patch5/decode_load.py --mode native --session 1 [--rounds 3] [--ds 0,2,4,8] [--points 3072:170,3072:600] [--quick]
"""
import argparse, csv, http.client, json, os, statistics as st, threading, time
from lmcache_probe import Conn, M, ids, post

PREFIXES = 6


class Bg(threading.Thread):                       # one background user: decodes 400 tokens, then starts again, until stopped
    def __init__(self, k): super().__init__(daemon=True); self.k, self.go, self.t = k, True, []   # self.t = (t_prev, t_token) per token gap
    def run(self):
        i = 0
        while self.go:
            c = http.client.HTTPConnection("localhost", 8000, timeout=300)
            body = json.dumps(dict(model=M, prompt=ids(f"bg{self.k}-{i}", 32), max_tokens=400, temperature=0, stream=True, ignore_eos=True)).encode()
            c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"}); r = c.getresponse(); last = None; i += 1
            while self.go and (line := r.readline()):
                if line.startswith(b"data: {"):
                    now = time.monotonic()
                    if last is not None: self.t.append((last, now))
                    last = now
            c.close()                                  # closing aborts the rest of the request


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True); ap.add_argument("--session", type=int, required=True); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ds", default="0,2,4,8"); ap.add_argument("--points", default="3072:170,3072:600"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--out", default="results/mha/decode_load"); ap.add_argument("--k", type=int, default=1, help="reloads sent at the same instant; >1 uses 6 prefixes as bursts of k")
    a = ap.parse_args(); out = a.out; os.makedirs(out, exist_ok=True)
    c = Conn(); rows = []; norm = []
    for n, new in [tuple(map(int, p.split(":"))) for p in a.points.split(",")]:
        for D in map(int, a.ds.split(",")):
            gaps_out, n_ok = [], 0
            for rnd in range(-1 if not a.quick else 0, a.rounds):            # round -1 is warm-up
                tag = f"{a.session}-{n}-{new}-{D}-{rnd}"
                pre = [ids(f"p{tag}-{i}", n) for i in range(PREFIXES)]
                for i, p in enumerate(pre): c.send(p + ids(f"a{tag}-{i}", new)); time.sleep(0.4)
                post("/reset_prefix_cache")
                bg = [Bg(f"{tag}-{i}") for i in range(D)]
                for b in bg: b.start()
                time.sleep(1.0)                                              # decodes reach steady state
                win = []
                for j in range(0, PREFIXES, a.k):                            # bursts of k simultaneous reloads
                    c.send(ids(f"prime{tag}-{j}", 150), max_tokens=16)
                    res = [None] * a.k; go = threading.Event()
                    def one(i, p=None):
                        cc = Conn(); cc.c.connect(); go.wait(); t0m = time.monotonic(); t0, _, first, _, cached = cc.send(pre[j + i] + ids(f"b{tag}-{j + i}", new))
                        res[i] = (t0m, t0m + (first - t0) / 1e9, (first - t0) / 1e6, cached or 0)
                    th = [threading.Thread(target=one, args=(i,)) for i in range(a.k)]; [t.start() for t in th]; time.sleep(0.05); go.set(); [t.join() for t in th]
                    win += res; time.sleep(0.5)
                for b in bg: b.go = False
                for b in bg: b.join(timeout=10)
                all_gaps = [g for b in bg for g in b.t]
                for i, (t0m, t1m, ttft, cached) in enumerate(win):
                    inside = [(e - s) * 1e3 for s, e in all_gaps if e > t0m and s < t1m]
                    if rnd >= 0:
                        ok = int(cached == (0 if a.mode.startswith('off') else n)); n_ok += ok      # off: no CPU tier, so a correct reload is a full recompute
                        rows.append(dict(mode=a.mode, session=a.session, k=a.k, n=n, new=new, D=D, rnd=rnd, i=i, ttft_ms=round(ttft, 2), cached=cached, ok=ok,
                                         stall_ms=round(max(inside), 2) if inside else ""))
                if rnd >= 0: gaps_out += [(e - s) * 1e3 for s, e in all_gaps if not any(e > w[0] and s < w[1] for w in win)]
            if gaps_out:
                q = sorted(gaps_out); norm.append(dict(mode=a.mode, session=a.session, k=a.k, n=n, new=new, D=D, itl_p50=round(st.median(q), 2), itl_p99=round(q[int(.99 * len(q))], 2), tokens=len(q)))
            print(f"n={n} new={new} D={D}: reload ok {n_ok}/{a.rounds * PREFIXES}", flush=True)
    for name, data in (("", rows), ("itl_", norm)):
        if data:
            with open(f"{out}/{'quick_' if a.quick else ''}{name}{a.mode}_s{a.session}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print("wrote", out)


if __name__ == "__main__":
    main()
