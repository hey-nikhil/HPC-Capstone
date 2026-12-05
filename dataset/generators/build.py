#!/usr/bin/env python3
"""Build KV-Bench v1: the one fixed workload for "Reload or Recompute?".

    python build.py            # writes ../data/v1/*.jsonl + manifest.json
    python build.py --check    # rebuilds into a temp dir and compares hashes

Design (why it looks like this):
  * Prompt lengths are in TOKENS, exact for the Qwen tokenizer (Qwen1.5 and Qwen2.5 share it).
    Each record stores the measured `prompt_tokens`, so plots never rely on a words->tokens guess.
  * Text is public-domain prose (pinned Gutenberg zip). Every request has a unique id in its text,
    so two requests share a cached prefix ONLY where the trace says so.
  * Arrival times are stored as unit-rate gaps (`arrival_unit`); load.py divides by the chosen rate.
  * Same seed + same zip + same tokenizer = same bytes.
"""
import argparse, hashlib, json, math, os, random, re, sys, tempfile, unicodedata, zipfile

SEED = 766
TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"
ZIP_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
ZIP_SHA = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
PROSE = ["austen-emma", "austen-persuasion", "austen-sense", "bryant-stories", "burgess-busterbrown",
         "carroll-alice", "chesterton-ball", "chesterton-brown", "chesterton-thursday",
         "edgeworth-parents", "melville-moby_dick"]
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data"))   # dataset/data: sources/ in, v1/ out

# ---- sizes (the whole experiment design is in this block) ------------------------------------
RELOAD_N = [128, 256, 512, 1024, 2048, 3072]   # prefix tokens; 3072 is the "near max-model-len" corner
RELOAD_REPS = 5                                # distinct prefixes per n
SHARE_TOTAL, SHARE_F, SHARE_N = 1536, [0, 50, 95], 100
LEC_PREFIX, LEC_N = 1000, 100                  # the lecture's shared ~1000-token system prompt
PRESS_PREFIX = 1300                            # tokens per distinct prefix
PRESS_K = [2, 4, 8, 16, 32, 64, 256]           # requests = 100 + 4k so every prefix is reused several times
CYC_K = [8, 16, 64]                            # cyclic scan: the worst case for LRU
LAT_N = 600                                    # slice per rate point / repeat with head/tail
ISO_T, ISO_N = [1, 4, 16, 64], 600
ISO_SYS, ISO_DOC, DOCS_PER_TENANT = 800, 1000, 2
OUT = 64                                       # default output tokens (fixed: min_tokens = max_tokens)


def rng(*key):
    h = hashlib.sha256("|".join(map(str, (SEED,) + key)).encode()).digest()
    r = random.Random(int.from_bytes(h[:8], "big"))
    r.int = lambda lo, hi: lo + int(r.random() * (hi - lo + 1))   # inclusive
    return r


def norm(t):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t)).strip()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class Text:
    """Corpus as token ids; cuts exact-length text windows."""
    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(TOKENIZER)
        zp = os.path.join(DATA, "sources", "gutenberg.zip")
        if not os.path.exists(zp):   # NLTK's Gutenberg corpus; the hash check below proves it is the same file
            import urllib.request
            os.makedirs(os.path.dirname(zp), exist_ok=True)
            urllib.request.urlretrieve(ZIP_URL, zp)
        if sha256_file(zp) != ZIP_SHA:
            sys.exit("gutenberg.zip does not match the pinned hash")
        z, paras = zipfile.ZipFile(zp), []
        for name in PROSE:
            for p in re.split(r"\n\s*\n", z.read(f"gutenberg/{name}.txt").decode("latin-1")):
                p = norm(p)
                if len(p.split()) >= 12 and not p.startswith("[") and not p.isupper():
                    paras.append(p)
        self.corpus = "\n".join(paras)
        self.ids = self.tok.encode(self.corpus)
        self.vocab = sorted({w.lower() for w in re.findall(r"[A-Za-z]{6,}", self.corpus[:3_000_000])})
        self.cache = {}

    def n(self, text):
        return len(self.tok.encode(text))

    def exact(self, ids, start, n):
        """Decode a window so that re-encoding gives exactly n tokens (decode/encode is not always 1:1)."""
        for _ in range(200):
            for m in (n, n + 1, n - 1, n + 2, n - 2, n + 3):
                if 1 <= m and start + m <= len(ids):
                    t = self.tok.decode(ids[start:start + m])
                    if self.n(t) == n:
                        return t
            start += 1
        raise RuntimeError(f"cannot cut {n} tokens")

    def text(self, n, *key):
        if key not in self.cache:
            self.cache[key] = self.exact(self.ids, rng(*key).int(0, len(self.ids) - n - 300), n)
        return self.cache[key]

    def question(self, r):
        a, b = choice(r, self.vocab), choice(r, self.vocab)
        return choice(r, ["What does the passage say about {a}?", "Summarise what is said about {a} and {b}.",
                         "Explain why {a} matters here.", "List everything that relates {a} to {b}."]).format(a=a, b=b)


def choice(r, seq):
    return seq[int(r.random() * len(seq))]




def poisson(r, n):
    t, out = 0.0, []
    for _ in range(n):
        t += -math.log(1.0 - r.random())
        out.append(round(t, 6))
    return out


def lognorm(r, median, sigma, lo, hi):
    z = math.sqrt(-2 * math.log(1 - r.random())) * math.cos(2 * math.pi * r.random())
    return max(lo, min(hi, int(median * math.exp(sigma * z))))


# ---- trace builders: each returns a list of request dicts ------------------------------------
def rec(T, trace, i, prompt, out=OUT, arr=0.0, tenant=0, **extra):
    d = dict(req_id=f"{trace}-{i:05d}", trace=trace, kind="request", prompt=prompt,
             prompt_tokens=T.n(prompt), max_tokens=out, arrival_unit=arr, tenant=tenant)
    d.update(extra)
    return d


def tail(T, r, rid):
    return f"\n\n[req {rid}] Question: {T.question(r)}"


def t_smoke(T):
    return [rec(T, "smoke", i, f"[req smoke-{i}] " + T.text(128, "smoke", i), 16, float(i)) for i in range(20)]


def t_reload(T):
    """Per (n, rep): warm -> hit -> flush -> probe, sent one at a time. max_tokens=1 so TTFT is the whole latency."""
    out, g = [], 0
    for n in RELOAD_N:
        for rep in range(RELOAD_REPS):
            prefix = T.text(n, "reload", n, rep)
            r = rng("reload-q", n, rep)
            for phase in ("warm", "hit", "flush", "probe"):
                i = len(out)
                if phase == "flush":
                    out.append(dict(req_id=f"reload-{i:05d}", trace="reload", kind="flush", flush_x=1.2,
                                    group=g, phase=phase, mode="sequential", n_prefix=n, arrival_unit=float(i), tenant=0))
                else:
                    out.append(rec(T, "reload", i, prefix + tail(T, r, f"reload-{n}-{rep}-{phase}"), 1, float(i),
                                   group=g, phase=phase, mode="sequential", n_prefix=n, prefix_id=g))
            g += 1
    return out


def t_share(T, name, shared, total, n, out_tokens=OUT):
    r, arr, out = rng(name), poisson(rng(name, "arr"), n), []
    prefix = T.text(shared, name, "prefix") if shared else ""
    for i in range(n):
        body = T.text(total - shared - 14, name, i)
        out.append(rec(T, name, i, (prefix + "\n\n" if prefix else "") + f"[req {name}-{i}] " + body,
                       out_tokens, arr[i], shared_tokens=shared, prefix_id=0 if shared else None))
    return out


def t_press(T, name, k, n, pick):
    r, arr = rng(name), poisson(rng(name, "arr"), n)
    out = []
    for i in range(n):
        pid = pick(r, i, k)
        out.append(rec(T, name, i, T.text(PRESS_PREFIX, "press", pid) + tail(T, r, f"{name}-{i}"), OUT, arr[i],
                       prefix_id=pid, k=k, shared_tokens=PRESS_PREFIX))
    return out


def pick_uniform(r, i, k): return r.int(0, k - 1)
def pick_cyclic(r, i, k): return i % k
def pick_zipf(r, i, k):
    w = [1 / (j + 1) for j in range(k)]
    u, acc = r.random() * sum(w), 0
    for j, x in enumerate(w):
        acc += x
        if u <= acc: return j
    return k - 1


def t_lat(T, name, n_in, n_out, n):
    arr = poisson(rng(name, "arr"), n)
    return [rec(T, name, i, f"[req {name}-{i}] " + T.text(n_in - 12, name, i), n_out, arr[i]) for i in range(n)]


def t_mix(T):
    r, arr, out = rng("mix"), poisson(rng("mix", "arr"), 400), []
    for i in range(400):
        n_in = lognorm(r, 600, 0.9, 64, 3500)
        n_out = lognorm(r, 64, 0.8, 8, 512)
        out.append(rec(T, "mix", i, f"[req mix-{i}] " + T.text(n_in, "mix", i), min(n_out, 4000 - n_in - 20), arr[i]))
    return out


def iso_prompt(T, r, t, j, rid):
    return T.text(ISO_SYS, "isosys") + "\n\n" + T.text(ISO_DOC, "isodoc", t, j) + tail(T, r, rid)


def t_iso(T, name, tenants, n):
    r, arr = rng(name), poisson(rng(name, "arr"), n)
    out = []
    for i in range(n):
        t, j = r.int(0, tenants - 1), r.int(0, DOCS_PER_TENANT - 1)
        out.append(rec(T, name, i, iso_prompt(T, r, t, j, f"{name}-{i}"), OUT, arr[i], tenant=t, doc=j,
                       shared_tokens=ISO_SYS))
    return out


def t_edge_len(T):
    """Block-boundary lengths (vLLM block = 16 tokens). Each prompt is sent twice, one at a time."""
    out = []
    for L in [1, 15, 16, 17, 31, 32, 33, 127, 128, 129, 1023, 1024, 1025, 2047, 2048, 2049, 3968]:
        p = T.text(L, "edgelen", L)
        for rep in (0, 1):
            out.append(rec(T, "edge-len", len(out), p, 8, float(len(out)), mode="sequential", length=L, rep=rep))
    return out


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n


def t_edge_diverge(T):
    """Same long prefix, edited at the first / middle / last word / trailing space. lcp_tokens is MEASURED."""
    out = []
    for b in range(5):
        P = T.text(1024, "diverge", b)
        w = P.split(" ")
        mid = w.copy(); mid[len(w) // 2] = "zzq"
        last = w.copy(); last[-1] = "zzq"
        first = w.copy(); first[0] = "Zzq"
        variants = [("same", P), ("first", " ".join(first)), ("mid", " ".join(mid)), ("last", " ".join(last)),
                    ("trailing_space", P + " ")]
        q = f"\n\n[req diverge-{b}] Question: What is this about?"
        base_ids = T.tok.encode(P + q)
        for name, v in variants:
            ids = T.tok.encode(v + q)
            out.append(rec(T, "edge-diverge", len(out), v + q, 8, float(len(out)), mode="sequential",
                           base=b, variant=name, lcp_tokens=lcp(base_ids, ids)))
    return out


def t_edge_burst(T):
    """128 unique 1024-token requests in 4 simultaneous bursts of 32 (mean rate stays 1 unit)."""
    return [rec(T, "edge-burst", i, f"[req burst-{i}] " + T.text(1012, "burst", i), OUT, float((i // 32) * 32), burst=i // 32)
            for i in range(128)]


def t_edge_noisy(T):
    """Victim (tenant 0) re-sends ONE 1500-token prompt prefix; aggressor (tenant 1) floods unique 1500-token prompts, 3x the rate."""
    r, arr, out = rng("noisy"), poisson(rng("noisy", "arr"), 600), []
    victim = T.text(1500, "noisy", "victim")
    for i in range(600):
        if r.random() < 0.25:
            out.append(rec(T, "edge-noisy", i, victim + tail(T, r, f"noisy-{i}"), OUT, arr[i], tenant=0, prefix_id=0))
        else:
            out.append(rec(T, "edge-noisy", i, f"[req noisy-{i}] " + T.text(1488, "noisy", i), OUT, arr[i], tenant=1))
    return out


def t_edge_skew(T):
    """16 tenants, tenant 0 sends 70% of traffic, the other 15 about 2% each."""
    r, arr, out = rng("skew"), poisson(rng("skew", "arr"), 400), []
    for i in range(400):
        t = 0 if r.random() < 0.70 else r.int(1, 15)
        out.append(rec(T, "edge-skew", i, iso_prompt(T, r, t, r.int(0, DOCS_PER_TENANT - 1), f"skew-{i}"), OUT, arr[i],
                       tenant=t, shared_tokens=ISO_SYS))
    return out


def synth(kind, r):
    if kind == "cjk":   return "".join(chr(0x4E00 + r.int(0, 3000)) for _ in range(3000))
    if kind == "emoji": return "".join(chr(0x1F300 + r.int(0, 200)) for _ in range(1500))
    if kind == "hex":   return "".join(choice(r, "0123456789abcdef") for _ in range(6000))
    if kind == "code":  return "\n".join(f"def f{i}(x):\n    return x * {r.int(2, 99)} + {r.int(0, 999)}" for i in range(400))
    if kind == "json":  return ",".join('{"id": %d, "v": %d, "ok": true}' % (i, r.int(0, 99999)) for i in range(400))
    if kind == "ws":    return "".join(choice(r, ["alpha", "beta", "gamma", "delta"]) + choice(r, [" ", "  ", "\n", "\t", "\n\n", "   "]) for _ in range(900))
    if kind == "repeat": return "the " * 2000


def t_edge_text(T):
    """Odd text: tokens-per-character extremes, whitespace, repeated token. 512 tokens, each sent twice."""
    out = []
    for kind in ["cjk", "emoji", "hex", "code", "json", "ws", "repeat"]:
        for s in range(3):
            ids = T.tok.encode(synth(kind, rng("text", kind, s)))
            p = T.exact(ids, 0, 512)
            for rep in (0, 1):
                out.append(rec(T, "edge-text", len(out), p, 8, float(len(out)), mode="sequential", kind_text=kind, rep=rep))
    return out


def t_edge_out(T):
    """Output-length extremes: 1 token (pure TTFT), 1024 tokens from a short prompt, 1000 tokens from a 3000-token prompt."""
    r, arr, out = rng("out"), poisson(rng("out", "arr"), 60), []
    plan = [(512, 1)] * 20 + [(128, 1024)] * 20 + [(3000, 1000)] * 20
    order = sorted(range(60), key=lambda i: r.random())
    for i, j in enumerate(order):
        n_in, n_out = plan[j]
        out.append(rec(T, "edge-out", i, f"[req out-{i}] " + T.text(n_in - 12, "out", i), n_out, arr[i]))
    return out


def all_traces(T):
    yield "smoke", t_smoke(T)
    yield "reload", t_reload(T)
    for f in SHARE_F:
        yield f"share-f{f:02d}", t_share(T, f"share-f{f:02d}", SHARE_TOTAL * f // 100, SHARE_TOTAL, SHARE_N)
    yield "lec", t_share(T, "lec", LEC_PREFIX, LEC_PREFIX + 60, LEC_N, 128)
    for k in PRESS_K:
        yield f"press-k{k:03d}", t_press(T, f"press-k{k:03d}", k, 100 + 4 * k, pick_uniform)
    yield "press-zipf-k064", t_press(T, "press-zipf-k064", 64, 356, pick_zipf)
    for k in CYC_K:
        yield f"press-cyc-k{k:03d}", t_press(T, f"press-cyc-k{k:03d}", k, 100 + 4 * k, pick_cyclic)
    yield "lat-p", t_lat(T, "lat-p", 1536, 64, LAT_N)
    yield "lat-d", t_lat(T, "lat-d", 256, 256, LAT_N)
    yield "mix", t_mix(T)
    for t in ISO_T:
        yield f"iso-t{t:02d}", t_iso(T, f"iso-t{t:02d}", t, ISO_N)
    for name, fn in [("edge-len", t_edge_len), ("edge-diverge", t_edge_diverge), ("edge-burst", t_edge_burst),
                     ("edge-noisy", t_edge_noisy), ("edge-skew", t_edge_skew), ("edge-text", t_edge_text),
                     ("edge-out", t_edge_out)]:
        yield name, fn(T)


def build(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    T = Text()
    with open(os.path.join(out_dir, "filler.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(T.corpus)                     # source of flush text for the reload trace (load.py)
    files, stats = {}, {}
    for name, rows in all_traces(T):
        path = os.path.join(out_dir, name + ".jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for d in rows:
                f.write(json.dumps(d, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n")
        pt = sorted(d["prompt_tokens"] for d in rows if "prompt_tokens" in d)
        stats[name] = dict(records=len(rows), prompt_tokens_min=pt[0], prompt_tokens_median=pt[len(pt) // 2],
                           prompt_tokens_max=pt[-1], max_tokens=sorted({d.get("max_tokens") for d in rows if d["kind"] == "request"}))
        print(f"{name:18s} {len(rows):5d} records  prompt tokens {pt[0]}..{pt[len(pt)//2]}..{pt[-1]}")
    for fn in sorted(os.listdir(out_dir)):
        if fn != "manifest.json":
            files[fn] = sha256_file(os.path.join(out_dir, fn))
    fp = hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(files.items())).encode()).hexdigest()[:16]
    man = dict(name="kvbench", version="1.0.0", seed=SEED, tokenizer=TOKENIZER, source_zip_sha256=ZIP_SHA,
               fingerprint=fp, traces=stats, files=files)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    return fp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="rebuild in a temp dir, compare fingerprint")
    a = ap.parse_args()
    if a.check:
        with tempfile.TemporaryDirectory() as d:
            fp = build(d)
        want = json.load(open(os.path.join(DATA, "v1", "manifest.json")))["fingerprint"]
        print("identical" if fp == want else f"DIFFERENT: {fp} vs {want}")
    else:
        print("fingerprint", build(os.path.join(DATA, "v1")))
