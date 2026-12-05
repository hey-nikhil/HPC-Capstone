# sitecustomize for the TTFT-floor investigation. Chains to the normal shim (run/shim, os.memfd_create), then, only if
# HOL_PROBE_DIR is set, starts the stage-timestamp probe. Not loaded by server.sh (it uses run/shim only), so the
# serving, reload and isolation runs are never affected. Use: SHIM=optimizations/1_clock_floor/ttft_probe bash run/server.sh start ...
import os, runpy

_campaign = os.path.join(os.path.dirname(__file__), "..", "..", "..", "run", "shim", "sitecustomize.py")
if os.path.exists(_campaign):
    runpy.run_path(_campaign)

if os.environ.get("HOL_PROBE_DIR"):
    try:
        import hol_probe
        hol_probe.start()
    except Exception as e:          # never break the server because of the probe
        print("hol_probe failed to start:", repr(e))
