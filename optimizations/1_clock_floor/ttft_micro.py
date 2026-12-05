"""Micro-benchmarks for the pieces of the cached-request path, each timed alone (ms, median / p90 / max over N).

  gpu : host wake-up latency after a tiny GPU kernel, for the three ways to wait: blocking-sync event (what vLLM's
        AsyncOutput.copy_event uses), spin-wait event, cudaStreamSynchronize. Also with a ~4 ms kernel in flight and after
        a 300 ms idle gap (the closed-loop request gap at 2.9 req/s).   Needs the GPU: run only when the gate is open.
  cpu : HF tokenizer encode of a 1,500-token text, vLLM sha256 block hashing of 1,500 tokens, msgpack encode of an
        EngineCoreRequest-sized payload, ZMQ ipc ping-pong between two processes, minimal uvicorn+starlette SSE echo
        round trip over keep-alive HTTP (the HTTP floor with no vLLM behind it). Pin it: taskset -c 12-15.
  python optimizations/1_clock_floor/ttft_micro.py gpu|cpu [--n 300] [--out DIR]
"""
import argparse, json, multiprocessing as mp, os, statistics as st, sys, time


def stats(name, v, out):
    v = sorted(v); r = dict(name=name, n=len(v), median_ms=round(st.median(v), 4), p90_ms=round(v[int(.9 * len(v)) - 1], 4), max_ms=round(v[-1], 4))
    print(f"{name:58s} median {r['median_ms']:8.4f}  p90 {r['p90_ms']:8.4f}  max {r['max_ms']:8.4f}  ms  (n={len(v)})", flush=True)
    out.append(r)


def gpu(n, out):
    import torch
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    tiny = torch.zeros(1, device="cuda")
    for _ in range(50): tiny += 1
    torch.cuda.synchronize()
    def big(): torch.mm(x, x); torch.mm(x, x)                     # ~ a few ms of GEMM on this GPU

    def run(label, wait, work, gap=0.0):
        v = []
        for _ in range(n):
            if gap: time.sleep(gap)
            t0 = time.perf_counter(); work(); w = wait(); v.append((time.perf_counter() - t0) * 1e3)
        stats(label, v, out)

    def ev_wait(blocking):
        def f():
            e = torch.cuda.Event(blocking=blocking); e.record(); e.synchronize()
        return f
    for kernel, work in (("tiny kernel", lambda: tiny.add_(1)), ("2 GEMMs", big)):
        for gap in (0.0, 0.3):
            tag = f"{kernel}, gap {int(gap*1e3)} ms"
            run(f"blocking-event wait | {tag}", ev_wait(True), work, gap)
            run(f"spin-event wait     | {tag}", ev_wait(False), work, gap)
            run(f"stream synchronize  | {tag}", torch.cuda.synchronize, work, gap)
    # D2H copy of 8 bytes on a side stream, like AsyncOutput: copy + blocking event
    s = torch.cuda.Stream(); src = torch.zeros(8, dtype=torch.int64, device="cuda"); dst = torch.empty(8, dtype=torch.int64).pin_memory() if False else torch.empty(8, dtype=torch.int64)
    for blocking in (True, False):
        v = []
        for _ in range(n):
            t0 = time.perf_counter()
            with torch.cuda.stream(s):
                s.wait_stream(torch.cuda.current_stream()); big(); dst.copy_(src, non_blocking=True)
                e = torch.cuda.Event(blocking=blocking); e.record(s)
            e.synchronize(); v.append((time.perf_counter() - t0) * 1e3)
        stats(f"AsyncOutput-like (GEMMs + D2H + event) blocking={blocking}", v, out)


def _pong(addr):
    import zmq
    c = zmq.Context(); s = c.socket(zmq.PAIR); s.connect(addr)
    while True:
        m = s.recv()
        if m == b"x": break
        s.send(m)


def _echo_server():
    import uvicorn
    from starlette.applications import Starlette
    from starlette.responses import StreamingResponse
    from starlette.routing import Route
    async def h(req):
        await req.body()
        async def g():
            yield b"data: {}\n\n"; yield b"data: [DONE]\n\n"
        return StreamingResponse(g(), media_type="text/event-stream")
    uvicorn.run(Starlette(routes=[Route("/v1/completions", h, methods=["POST"])]), port=8765, log_level="error")


def cpu(n, out):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(__import__("config").MODEL)
    import random; rng = random.Random(1)
    ids = [rng.randrange(1000, 30000) for _ in range(1500)]; text = tok.decode(ids)
    v = []
    for _ in range(n):
        t0 = time.perf_counter(); tok.encode(text); v.append((time.perf_counter() - t0) * 1e3)
    stats("HF tokenizer.encode, 1,500-token text", v, out)
    v = []
    for _ in range(n):
        t0 = time.perf_counter(); tok.decode(ids); v.append((time.perf_counter() - t0) * 1e3)
    stats("HF tokenizer.decode, 1,500 tokens", v, out)
    from vllm.v1.core.kv_cache_utils import hash_block_tokens, init_none_hash
    import hashlib
    try:
        from vllm.utils.hashing import sha256_cbor
        init_none_hash(sha256_cbor); h = sha256_cbor
        v = []
        for _ in range(n):
            t0 = time.perf_counter(); parent = None
            for b in range(0, 1500 // 64 * 64, 64):
                parent = hash_block_tokens(h, parent, tuple(ids[b:b + 64]), None)
            v.append((time.perf_counter() - t0) * 1e3)
        stats("vLLM block hashing (sha256_cbor), 23 blocks", v, out)
    except Exception as e:
        print("block hashing bench skipped:", repr(e))
    import msgspec
    payload = dict(request_id="cmpl-x", prompt_token_ids=ids, sampling_params=dict(max_tokens=1, temperature=0.0), arrival_time=time.time())
    v = []
    for _ in range(n * 10):
        t0 = time.perf_counter(); msgspec.msgpack.encode(payload); v.append((time.perf_counter() - t0) * 1e3)
    stats("msgspec.msgpack.encode of a 1,500-id request", v, out)
    import zmq
    ctx = mp.get_context("spawn"); c = zmq.Context(); s = c.socket(zmq.PAIR); s.bind("ipc:///tmp/hol22_pp")
    p = ctx.Process(target=_pong, args=("ipc:///tmp/hol22_pp",)); p.start(); time.sleep(1)
    v = []
    for _ in range(n * 5):
        t0 = time.perf_counter(); s.send(b"y" * 8000); s.recv(); v.append((time.perf_counter() - t0) * 1e3)
    s.send(b"x"); p.join()
    stats("ZMQ ipc ping-pong, 8 KB, two processes", v, out)
    import http.client
    sp = ctx.Process(target=_echo_server, daemon=True); sp.start(); time.sleep(3)
    conn = http.client.HTTPConnection("localhost", 8765); body = json.dumps(dict(prompt=ids)).encode(); v = []
    for _ in range(n * 3):
        t0 = time.perf_counter(); conn.request("POST", "/v1/completions", body); r = conn.getresponse(); r.read1(65536)
        v.append((time.perf_counter() - t0) * 1e3); r.read()
    stats("uvicorn+starlette SSE echo, keep-alive, 8 KB body (HTTP floor)", v, out)
    sp.terminate()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["gpu", "cpu"]); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="."); a = ap.parse_args(); out = []
    (gpu if a.what == "gpu" else cpu)(a.n, out)
    os.makedirs(a.out, exist_ok=True); json.dump(out, open(os.path.join(a.out, f"micro_{a.what}.json"), "w"), indent=1)
