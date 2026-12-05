"""Closed-loop TTFT client for the fixed-cost investigation (one request in flight, keep-alive connection).

Every request = a cached prefix of P tokens + M fresh tokens. Timestamps are time.monotonic_ns() (same clock as the server
probe, so rows join with $HOL_PROBE_DIR stamps). TTFT is measured at the first byte of the response body of a streamed
completion (max_tokens=1), plus total time.

  python optimizations/1_clock_floor/ttft_client.py --out DIR --prefix 1024 --new 1,16,64,170,512 --reps 30 [--as ids|text] [--gap-ms 0]
Rows -> DIR/client.csv: label,rep,prefix,new,as,gap_ms,cached,t_send_ns,t_hdr_ns,t_first_ns,t_end_ns
"""
import argparse, csv, http.client, json, os, random, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../config"))   # config/
from config import CFG, MODEL as M
PORT = CFG["server"]["port"]


def tokenizer():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(M)


def post(path, body=b""):
    c = http.client.HTTPConnection("localhost", PORT, timeout=300); c.request("POST", path, body); c.getresponse().read(); c.close()


class Conn:
    def __init__(self): self.c = http.client.HTTPConnection("localhost", PORT, timeout=300)

    def send(self, prompt, stream=True, max_tokens=1):
        body = json.dumps(dict(model=M, prompt=prompt, max_tokens=max_tokens, temperature=0, stream=stream,
                               stream_options=None if not stream else {"include_usage": True})).encode()
        t0 = time.monotonic_ns()
        self.c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        r = self.c.getresponse(); t1 = time.monotonic_ns()
        first = None; cached = None; buf = b""
        while True:
            chunk = r.read1(65536) if stream else r.read()
            if first is None: first = time.monotonic_ns()
            if not chunk: break
            buf += chunk
            if not stream: break
        t2 = time.monotonic_ns()
        for line in buf.split(b"\n"):                       # last JSON with usage carries cached_tokens
            if line.startswith(b"data: {") and b"cached_tokens" in line:
                cached = (json.loads(line[6:]).get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        if not stream:
            cached = (json.loads(buf).get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        return t0, t1, first, t2, cached


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--prefix", default="1024"); ap.add_argument("--new", default="170")
    ap.add_argument("--reps", type=int, default=30); ap.add_argument("--as", dest="mode", default="ids", choices=["ids", "text"])
    ap.add_argument("--gap-ms", type=float, default=0.0); ap.add_argument("--label", default="run")
    ap.add_argument("--nonstream", action="store_true"); ap.add_argument("--newconn", action="store_true")
    ap.add_argument("--poisson", action="store_true", help="gap-ms is the mean of an exponential gap (open-loop-like arrivals)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    tok = tokenizer(); rng = random.Random(7)
    vocab = [i for i in range(1000, 30000)]
    path = os.path.join(a.out, "client.csv"); new_file = not os.path.exists(path)
    f = open(path, "a", newline=""); w = csv.writer(f)
    if new_file: w.writerow("label rep prefix new as gap_ms cached t_send_ns t_hdr_ns t_first_ns t_end_ns".split())
    conn = Conn()
    for P in map(int, a.prefix.split(",")):
        for m in map(int, a.new.split(",")):
            post("/reset_prefix_cache")
            prefix = [rng.choice(vocab) for _ in range(P)]
            def prompt(suffix):
                ids = prefix + suffix
                return ids if a.mode == "ids" else tok.decode(ids)
            conn.send(prompt([rng.choice(vocab) for _ in range(m)]), not a.nonstream)      # warm: fills the prefix cache
            for rep in range(a.reps):
                if a.gap_ms: time.sleep((rng.expovariate(1 / a.gap_ms) if a.poisson else a.gap_ms) / 1e3)
                if a.newconn: conn = Conn()
                t0, t1, tf, t2, cached = conn.send(prompt([rng.choice(vocab) for _ in range(m)]), not a.nonstream)
                w.writerow([a.label, rep, P, m, a.mode, a.gap_ms, cached, t0, t1, tf, t2]); f.flush()
            print(f"{a.label}: prefix {P} new {m}: last cached={cached}", flush=True)


main()
