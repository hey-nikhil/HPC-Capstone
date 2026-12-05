"""Stage-timestamp probe for vLLM 0.34 (single GPU, uniproc executor, V2 model runner).

Wraps ~25 functions on the request path and appends (stage, time) to a per-process buffer; a daemon thread flushes it to
$HOL_PROBE_DIR/stamps.<pid>.jsonl once a second (no file IO on the request path). Time is time.monotonic_ns(), which is
CLOCK_MONOTONIC: the same clock in every process on the machine, so stamps from the API server, the engine core and the
client can be put on one timeline. Stage names end in ":b" (entry) or ":e" (exit). Requests are matched by order, so use
it with one request in flight (closed loop) - ttft_timeline.py checks the counts agree.

Set HOL_CUDA_EVENTS=1 to also bracket each engine step with CUDA events (GPU wall span of the step, resolved lazily so no
extra sync is added to the hot path).
Patches are applied by a poller thread as soon as the target module has been imported, in whichever process imports it.
"""
import functools, inspect, json, os, sys, threading, time

_buf, _lock = [], threading.Lock()
_pid = os.getpid()
_done = set()
_out = None

# (module, "Class.method" or "func", stage name, which sides: "be" | "b" | "e")
TARGETS = [
    # --- API server process (frontend) ---
    ("uvicorn.protocols.http.httptools_impl", "HttpToolsProtocol.data_received", "http_recv", "b"),
    ("uvicorn.protocols.http.httptools_impl", "RequestResponseCycle.send", "http_send", "b"),
    ("vllm.entrypoints.openai.completion.serving", "OpenAIServingCompletion.create_completion", "create_completion", "be"),
    ("vllm.entrypoints.openai.completion.serving", "OpenAIServingCompletion.render_completion_request", "render", "be"),
    ("vllm.v1.engine.async_llm", "AsyncLLM.add_request", "add_request", "be"),
    ("vllm.v1.engine.input_processor", "InputProcessor.process_inputs_async", "process_inputs", "be"),
    ("vllm.v1.engine.core_client", "AsyncMPClient.add_request_async", "send_to_core", "be"),
    ("vllm.v1.engine.core_client", "AsyncMPClient.get_output_async", "get_output", "e"),
    ("vllm.v1.engine.output_processor", "OutputProcessor.process_outputs", "process_outputs", "be"),
    # --- engine core process ---
    ("vllm.v1.engine.core", "EngineCoreProc.preprocess_add_request", "preprocess_add", "be"),
    ("vllm.v1.engine.core", "EngineCoreProc._handle_client_request", "handle_client_request", "be"),
    ("vllm.v1.engine.core", "EngineCoreProc._process_input_queue", "input_queue_wait", "be"),
    ("vllm.v1.engine.core", "EngineCoreProc._process_engine_step", "engine_step", "be"),
    ("vllm.v1.engine.core", "EngineCoreProc._wait_for_output", "wait_for_output", "be"),
    ("vllm.v1.core.sched.scheduler", "Scheduler.schedule", "schedule", "be"),
    ("vllm.v1.core.sched.scheduler", "Scheduler.update_from_output", "update_from_output", "be"),
    ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler._update_after_schedule", "sched_update_after", "be"),
    ("vllm.v1.executor.uniproc_executor", "UniProcExecutor.execute_model", "exec_submit", "be"),
    ("vllm.v1.executor.uniproc_executor", "UniProcExecutor.sample_tokens", "sample_submit", "be"),
    ("vllm.v1.serial_utils", "MsgpackEncoder.encode_into", "encode_out", "be"),
    ("vllm.v1.engine.core", "EngineCoreProc._send_msg_tracking_payload", "zmq_send", "be"),
    # --- worker (runs inside the engine core process, on its own thread) ---
    ("vllm.v1.worker.gpu_worker", "Worker.execute_model", "worker_execute", "be"),
    ("vllm.v1.worker.gpu_worker", "Worker.sample_tokens", "worker_sample", "be"),
    ("vllm.v1.worker.gpu.async_utils", "AsyncOutput.__init__", "async_out_init", "be"),
    ("vllm.v1.worker.gpu.async_utils", "AsyncOutput.get_output", "d2h_wait", "be"),
]


def stamp(name, extra=None):
    t = time.monotonic_ns()
    with _lock:
        _buf.append((name, t, threading.get_native_id(), extra))


def _wrap(fn, name, sides):
    pre, post = "b" in sides, "e" in sides
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def aw(*a, **k):
            if pre: stamp(name + ":b")
            try:
                return await fn(*a, **k)
            finally:
                if post: stamp(name + ":e")
        return aw
    if inspect.isasyncgenfunction(fn):
        return fn

    @functools.wraps(fn)
    def w(*a, **k):
        if pre: stamp(name + ":b")
        try:
            return fn(*a, **k)
        finally:
            if post: stamp(name + ":e")
    return w


def _wrap_send(fn):  # ASGI send: also record message type and body size
    @functools.wraps(fn)
    async def aw(self, message):
        stamp("http_send:b", (message.get("type"), len(message.get("body", b"") or b"")))
        return await fn(self, message)
    return aw


def _try_patch(entry):
    mod, target, name, sides = entry
    m = sys.modules.get(mod)
    if m is None:
        return False
    obj = m
    parts = target.split(".")
    try:
        for p in parts[:-1]:
            obj = getattr(obj, p)
        fn = obj.__dict__.get(parts[-1]) if hasattr(obj, "__dict__") else None
        if fn is None:
            fn = getattr(obj, parts[-1])
        kind = type(fn) if isinstance(fn, (staticmethod, classmethod)) else None
        raw = fn.__func__ if kind else fn
        new = _wrap_send(raw) if name == "http_send" else _wrap(raw, name, sides)
        if kind: new = kind(new)
        setattr(obj, parts[-1], new)
        return True
    except AttributeError:
        return False


def _cuda_events():
    """Bracket each Worker.execute_model .. sample_tokens pair with CUDA events; resolve the previous pair lazily."""
    import torch
    mod = sys.modules["vllm.v1.worker.gpu_worker"]
    W = mod.Worker
    state = {"pending": [], "cur": None}
    ex, sa = W.execute_model, W.sample_tokens

    def resolve():
        keep = []
        for (e0, e1, t) in state["pending"]:
            if e1.query():
                stamp("gpu_step_ms", round(e0.elapsed_time(e1), 4))
            else:
                keep.append((e0, e1, t))
        state["pending"] = keep

    def execute_model(self, so, *a, **k):
        resolve()
        e0 = torch.cuda.Event(enable_timing=True); e0.record()
        state["cur"] = e0
        return ex(self, so, *a, **k)

    def sample_tokens(self, *a, **k):
        r = sa(self, *a, **k)
        if state["cur"] is not None:
            e1 = torch.cuda.Event(enable_timing=True); e1.record()
            state["pending"].append((state["cur"], e1, time.monotonic_ns())); state["cur"] = None
        return r
    # keep decorators' behaviour by wrapping the already-wrapped (probe) attributes
    W.execute_model, W.sample_tokens = execute_model, sample_tokens


_last_act = [0.0]


def _keepwarm(hold_s):
    """Fix under test: hold the GPU clock up while requests are arriving. A CUDA graph of ~0.5 ms of GEMMs is replayed in a
    loop on its own stream whenever the engine ran a step in the last `hold_s` seconds (graph replay = one cheap launch, the
    wait uses a sleeping event, so the engine threads are barely disturbed). First Worker.execute_model call captures the graph."""
    import torch
    W = sys.modules["vllm.v1.worker.gpu_worker"].Worker
    ex = W.execute_model; st = {"started": False}

    pause = os.environ.get("HOL_KW_PAUSE", "1") == "1"      # v2: no keep-warm work while an engine step is in flight
    duty = float(os.environ.get("HOL_KW_DUTY", "1"))        # fraction of time the keep-warm graph is running when idle
    busy = [0.0]

    def loop(g, s):
        ev = torch.cuda.Event(blocking=True)
        while True:
            # busy[0] = start time of the step in flight (0 = none); not every execute_model has a get_output
            # (empty steps), so a step is considered over after 40 ms at the latest
            if pause and busy[0] and time.monotonic() - busy[0] < 0.04:
                time.sleep(0.0003); continue
            if time.monotonic() - _last_act[0] < hold_s:
                t0 = time.perf_counter()
                with torch.cuda.stream(s):
                    g.replay(); ev.record(s)
                ev.synchronize()
                if duty < 1.0:
                    time.sleep((time.perf_counter() - t0) * (1 / duty - 1))
            else:
                time.sleep(0.005)

    def execute_model(self, so, *a, **k):
        _last_act[0] = time.monotonic(); busy[0] = _last_act[0]
        if not st.get("hooked"):
            st["hooked"] = True
            AO = sys.modules["vllm.v1.worker.gpu.async_utils"].AsyncOutput; go = AO.get_output
            def get_output(self_, *a_, **k_):
                try: return go(self_, *a_, **k_)
                finally: busy[0] = 0.0; _last_act[0] = time.monotonic()
            AO.get_output = get_output
        # only after the server is up (file touched by the launcher): replaying a graph while vLLM captures its own graphs
        # in another thread is an error ("operation not permitted when stream is capturing")
        if (not st["started"] and os.path.exists(os.path.join(os.environ["HOL_PROBE_DIR"], "kw.on"))
                and not torch.cuda.is_current_stream_capturing()):
            st["started"] = True
            s = torch.cuda.Stream(); x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16); y = torch.empty_like(x)
            torch.cuda.synchronize()
            with torch.cuda.stream(s):
                torch.mm(x, x, out=y)                      # warm-up outside capture
            s.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
                for _ in range(4): torch.mm(x, x, out=y)
            st["keep"] = (x, y, s, g)                      # the graph holds raw pointers: x and y must stay alive
            threading.Thread(target=loop, args=(g, s), daemon=True, name="hol-keepwarm").start()
            stamp("keepwarm_started", hold_s)
        return ex(self, so, *a, **k)
    W.execute_model = execute_model


def _poller():
    pending = list(TARGETS); t0 = time.time(); cuda_done = False; kw_done = False
    while pending and time.time() - t0 < 240:
        pending = [e for e in pending if not _try_patch(e)]
        if (not cuda_done and os.environ.get("HOL_CUDA_EVENTS") == "1"
                and "vllm.v1.worker.gpu_worker" in sys.modules
                and not any(e[2] == "worker_execute" for e in pending)):
            try:
                _cuda_events(); cuda_done = True
            except Exception as e:
                stamp("cuda_events_failed", repr(e)); cuda_done = True
        if (not kw_done and os.environ.get("HOL_KEEPWARM") and "vllm.v1.worker.gpu_worker" in sys.modules
                and not any(e[2] == "worker_execute" for e in pending)):
            try:
                _keepwarm(float(os.environ["HOL_KEEPWARM"])); kw_done = True
            except Exception as e:
                stamp("keepwarm_failed", repr(e)); kw_done = True
        time.sleep(0.05)
    stamp("probe_ready", [e[2] for e in pending])   # names of targets that never appeared in this process


def _flusher():
    global _out
    while True:
        time.sleep(1.0)
        with _lock:
            rows, _buf[:] = list(_buf), []
        if rows:
            if _out is None:
                _out = open(os.path.join(os.environ["HOL_PROBE_DIR"], f"stamps.{_pid}.jsonl"), "a", buffering=1)
            for r in rows:
                _out.write(json.dumps(r) + "\n")


def start():
    os.makedirs(os.environ["HOL_PROBE_DIR"], exist_ok=True)
    threading.Thread(target=_poller, daemon=True, name="hol-poller").start()
    threading.Thread(target=_flusher, daemon=True, name="hol-flush").start()
