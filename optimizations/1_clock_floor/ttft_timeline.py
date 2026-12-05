"""Join client rows (optimizations/1_clock_floor/ttft_client.py) with probe stamps (optimizations/1_clock_floor/ttft_probe/hol_probe.py) into one timeline per request.

  python optimizations/1_clock_floor/ttft_timeline.py RUN_DIR [--prefix P --new M] [--csv out.csv]
Each request owns the stamps in [t_send - 1 ms, t_end + 20 ms] (one request in flight, same CLOCK_MONOTONIC everywhere).
Stages are taken in path order, each as the first occurrence after the previous one; the table gives the median
(and min-max) of the time between consecutive stages over the repetitions, in ms.
"""
import argparse, csv, glob, json, os, statistics as st
from collections import defaultdict

# (stage label, stamp name) in request-path order; the gap row is named after the work between the previous and this one
PATH = [
    ("client send -> server socket read", "http_recv:b"),
    ("uvicorn parse + route + validate", "create_completion:b"),
    ("render (tokenise / token-id prompt)", "render:e"),
    ("AsyncLLM.add_request pre (before input processing)", "process_inputs:b"),
    ("input processing (hash, EngineCoreRequest)", "process_inputs:e"),
    ("engine client: serialise + zmq send", "send_to_core:e"),
    ("zmq transit + core input thread wake", "preprocess_add:b"),
    ("core preprocess_add (block hashes)", "preprocess_add:e"),
    ("input queue -> busy loop wake", "handle_client_request:b"),
    ("handle_client_request -> schedule start", "schedule:b"),
    ("scheduler.schedule (prefix-cache lookup)", "schedule:e"),
    ("schedule end -> execute_model submit end", "exec_submit:e"),
    ("worker execute_model (host: prepare + forward launch)", "worker_execute:e"),
    ("worker sample_tokens (host)", "worker_sample:e"),
    ("sample end -> D2H wait returns (GPU tail + blocking-event wake)", "d2h_wait:e"),
    ("D2H returns -> engine thread has output", "wait_for_output:e"),
    ("scheduler.update_from_output", "update_from_output:e"),
    ("output -> msgpack encode start", "encode_out:b"),
    ("encode", "encode_out:e"),
    ("zmq send + transit + frontend loop wake", "get_output:e"),
    ("frontend process_outputs (detok, stream)", "process_outputs:e"),
    ("to first HTTP body write", None),            # filled with the first http_send after process_outputs
]


def load(d):
    ev = []
    for f in glob.glob(os.path.join(d, "stamps.*.jsonl")):
        pid = int(f.split(".")[-2])
        for line in open(f):
            n, t, tid, x = json.loads(line); ev.append((t, n, pid, tid, x))
    ev.sort(); return ev


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--prefix"); ap.add_argument("--new")
    ap.add_argument("--csv"); ap.add_argument("--label"); a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(os.path.join(a.run, "client.csv")))
            if (not a.label or r["label"] == a.label) and (not a.prefix or r["prefix"] == a.prefix) and (not a.new or r["new"] == a.new)]
    ev = load(a.run); ts = [e[0] for e in ev]
    import bisect
    gaps = defaultdict(list); ttft = []; steps = []; hdr = []
    for r in rows:
        t0, t1, tf, t2 = (int(r[k]) for k in ("t_send_ns", "t_hdr_ns", "t_first_ns", "t_end_ns"))
        lo, hi = bisect.bisect_left(ts, t0 - 1_000_000), bisect.bisect_right(ts, t2 + 20_000_000)
        win = ev[lo:hi]; cur = t0; ok = True
        for label, name in PATH:
            if name is None:
                t = next((e[0] for e in win if e[1] == "http_send:b" and e[0] >= cur and e[4] and e[4][1]), None)
                if t is None: continue
            else:
                t = next((e[0] for e in win if e[1] == name and e[0] >= cur), None)
                if t is None: continue
            gaps[label].append((t - cur) / 1e6); cur = t
        gaps["last server stamp -> client first byte"].append((tf - cur) / 1e6)
        ttft.append((tf - t0) / 1e6); hdr.append((t1 - t0) / 1e6)
        g = [e[4] for e in win if e[1] == "gpu_step_ms"]
        if g: steps.append(g[0])
    def fmt(v): return f"{st.median(v):7.2f}  ({min(v):.2f}-{max(v):.2f})  n={len(v)}"
    print(f"requests: {len(rows)}   TTFT (first body byte) median {st.median(ttft):.2f} ms  min-max {min(ttft):.2f}-{max(ttft):.2f}"
          f"   headers at {st.median(hdr):.2f} ms")
    tot = 0.0
    for label, _ in PATH + [("last server stamp -> client first byte", None)]:
        if gaps[label]:
            print(f"{st.median(gaps[label]):7.2f} ms  {label:68s} ({min(gaps[label]):.2f}-{max(gaps[label]):.2f}, n={len(gaps[label])})")
            tot += st.median(gaps[label])
    print(f"{tot:7.2f} ms  sum of medians")
    if steps: print(f"GPU wall span of the step (CUDA events, execute..sample): {fmt(steps)} ms")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["segment", "median_ms", "min_ms", "max_ms", "n"])
            for label, _ in PATH + [("last server stamp -> client first byte", None)]:
                v = gaps[label]
                if v: w.writerow([label, round(st.median(v), 3), round(min(v), 3), round(max(v), 3), len(v)])


main()
