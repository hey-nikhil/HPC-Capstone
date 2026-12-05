# sitecustomize.py: loaded at Python start-up when this folder is on PYTHONPATH (run/server.sh sets it for vLLM only).
# Why: the uv standalone CPython 3.11.15 in .venv was built without os.memfd_create, although this machine's glibc 2.39 has
# the call. vLLM 0.34's CPU KV offload needs it for any tier >= 2 GiB (vllm/v1/kv_offload/cpu/shared_offload_region.py:199,
# one shm segment per GiB). This calls glibc's memfd_create directly, with the same signature and errors as os.memfd_create.
import ctypes, os

if not hasattr(os, "memfd_create"):
    _libc = ctypes.CDLL(None, use_errno=True)
    _libc.memfd_create.argtypes, _libc.memfd_create.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int

    def memfd_create(name, flags=1):          # 1 = MFD_CLOEXEC, os.memfd_create's default
        fd = _libc.memfd_create(os.fsencode(name), flags)
        if fd < 0:
            e = ctypes.get_errno(); raise OSError(e, os.strerror(e))
        return fd

    os.memfd_create = memfd_create
