"""NVIDIA GPU (CUDA) for Oemer's note reading, with CPU fallback.

The GPU edition of the app ships onnxruntime-gpu 1.19.2 (Oemer needs
onnxruntime < 1.20) instead of onnxruntime. That build needs CUDA 12.x and
cuDNN 9 (for CUDA 12) installed on the PC; they are not bundled. CUDA 13 does
not work with it: its DLL names differ (cublas64_13.dll, ...).

onnxruntime 1.19 has no preload_dlls(), and Windows does not look in
os.add_dll_directory() folders for a DLL's own dependencies, so the CUDA and
cuDNN DLLs are found here (CUDA_PATH_V12_*, the default install folders,
PATH) and loaded by full path before the first session. A DLL that is
already loaded is reused when onnxruntime_providers_cuda.dll asks for it.

SMV_DEVICE=auto|gpu|cpu picks the device for the Oemer child process
(the CLI's --device sets it). auto = GPU if it works, else CPU.
"""

from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

DEVICE_ENV = "SMV_DEVICE"
DIRS_ENV = "SMV_CUDA_DIRS"  # extra folders to search, separated by ';'
DEVICES = ("auto", "gpu", "cpu")
DEVICE_MARKER = "@@SMV_DEVICE "
STATUS_FLAG = "--gpu-status"  # hidden CLI flag: print one status line, exit

# What onnxruntime_providers_cuda.dll 1.19.2 imports (checked with pefile),
# in load order. cudnn64_9.dll loads its sub-libraries from its own folder.
CUDA_DLLS = ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll", "cufft64_11.dll")
CUDNN_DLLS = ("cudnn64_9.dll",)
NEEDED_DLLS = CUDA_DLLS + CUDNN_DLLS

INSTALL_HINT = ("For the GPU, install CUDA Toolkit 12.x (12.8 recommended; not 13) and "
                "cuDNN 9 for CUDA 12, then restart the app.")

# A 1x1x8x8 input through one 3x3 Conv (opset 11): enough to start CUDA,
# cuBLAS and cuDNN without loading Oemer's 100 MB models.
_PROBE_MODEL = base64.b64decode(
    "CAcSA3NtdjqaAQoiCgF4CgF3EgF5IgRDb252KhEKBHBhZHNAAUABQAFAAaABBxIFcHJvYmUqMwgBCAEIAwgD"
    "EAFCAXdKJAAAgD8AAIA/AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/AACAP1obCgF4EhYKFAgBEhAKAggBCgII"
    "AQoCCAgKAggIYhsKAXkSFgoUCAESEAoCCAEKAggBCgIICAoCCAhCBAoAEAs=")


@dataclass
class GpuStatus:
    ok: bool  # True: CUDA works, Oemer will use the GPU
    detail: str  # one line for --check, the window and logs
    gpu_build: bool = False  # onnxruntime-gpu is installed (the GPU edition)


# ------------------------------------------------------------ versions ---

def ort_distribution() -> tuple[str, str] | None:
    """(package name, version) of the installed onnxruntime build."""
    from importlib.metadata import PackageNotFoundError, version

    for name in ("onnxruntime-gpu", "onnxruntime"):
        try:
            return name, version(name)
        except PackageNotFoundError:
            continue
    return None


def is_gpu_build() -> bool:
    dist = ort_distribution()
    return dist is not None and dist[0] == "onnxruntime-gpu"


# ------------------------------------------------------- finding DLLs ---

def _version_key(p: Path) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", p.name)) or (0,)


def _newest_first(paths) -> list[Path]:
    return sorted((Path(p) for p in paths), key=_version_key, reverse=True)


def candidate_dirs(env: dict | None = None) -> list[Path]:
    """Folders that may hold the CUDA 12 / cuDNN 9 DLLs, best first."""
    env = os.environ if env is None else env
    dirs: list[Path] = [Path(d) for d in env.get(DIRS_ENV, "").split(os.pathsep) if d]

    # CUDA Toolkit 12.x: the installer sets CUDA_PATH_V12_<minor> and CUDA_PATH.
    v12 = [k for k in env if k.upper().startswith("CUDA_PATH_V12")]
    for k in sorted(v12, key=lambda k: _version_key(Path(k)), reverse=True):
        dirs.append(Path(env[k]) / "bin")
    if env.get("CUDA_PATH"):
        dirs.append(Path(env["CUDA_PATH"]) / "bin")
    pf = Path(env.get("ProgramW6432") or env.get("ProgramFiles") or r"C:\Program Files")
    dirs += [d / "bin" for d in _newest_first((pf / "NVIDIA GPU Computing Toolkit" / "CUDA")
                                              .glob("v12.*"))]

    # cuDNN 9 installer: ...\NVIDIA\CUDNN\v9.x\bin\12.x\ (the zip has bin\ only).
    roots = [Path(env["CUDNN_PATH"])] if env.get("CUDNN_PATH") else []
    roots += _newest_first((pf / "NVIDIA" / "CUDNN").glob("v9*"))
    for r in roots:
        dirs += _newest_first((r / "bin").glob("12*"))
        dirs.append(r / "bin")

    dirs += [Path(d) for d in env.get("PATH", "").split(os.pathsep) if d]
    seen, out = set(), []
    for d in dirs:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def find_dlls(dirs: list[Path], names=NEEDED_DLLS) -> dict[str, Path | None]:
    found: dict[str, Path | None] = {}
    for name in names:
        found[name] = next((d / name for d in dirs if (d / name).is_file()), None)
    return found


def preload_dlls(found: dict[str, Path]) -> None:
    """Load each DLL by full path so onnxruntime's later loads reuse them."""
    import ctypes

    for folder in dict.fromkeys(p.parent for p in found.values()):
        os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(folder))
    for name in NEEDED_DLLS:
        if found.get(name):
            ctypes.WinDLL(str(found[name]))


# --------------------------------------------------------------- probe ---

def gpu_name() -> str | None:
    """'NVIDIA GeForce RTX 3070' from nvidia-smi (installed with the driver)."""
    smi = shutil.which("nvidia-smi")
    if smi is None and sys.platform == "win32":
        p = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        smi = str(p) if p.is_file() else None
    if smi is None:
        return None
    try:
        out = subprocess.run([smi, "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    name = out.stdout.strip().splitlines()[0].strip() if out.stdout.strip() else ""
    return name or None


_probe_cache: GpuStatus | None = None


def probe() -> GpuStatus:
    """Find, load and test CUDA once per process. Never raises."""
    global _probe_cache
    if _probe_cache is None:
        try:
            _probe_cache = _probe()
        except Exception as e:  # noqa: BLE001
            _probe_cache = GpuStatus(False, f"GPU check failed ({e}); using CPU",
                                     is_gpu_build())
    return _probe_cache


def _probe() -> GpuStatus:
    if not is_gpu_build():
        return GpuStatus(False, "CPU edition (get the GPU zip for an NVIDIA card)")
    if sys.platform == "win32":
        found = find_dlls(candidate_dirs())
        missing = [n for n, p in found.items() if p is None]
        if missing:
            return GpuStatus(False, f"not found: {', '.join(missing)}; using CPU. "
                                    + INSTALL_HINT, True)
        try:
            preload_dlls(found)  # type: ignore[arg-type]
        except OSError as e:
            return GpuStatus(False, f"could not load CUDA/cuDNN ({e}); using CPU. "
                                    + INSTALL_HINT, True)
        where = found["cudart64_12.dll"].parent  # type: ignore[union-attr]
    else:
        where = None

    import numpy as np
    import onnxruntime as rt

    rt.set_default_logger_severity(4)  # its own CUDA errors would be noise here
    try:
        sess = rt.InferenceSession(_PROBE_MODEL, providers=["CUDAExecutionProvider",
                                                             "CPUExecutionProvider"])
    finally:
        rt.set_default_logger_severity(2)
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        return GpuStatus(False, "CUDA did not start (no NVIDIA GPU, or the driver is too old "
                                "for CUDA 12); using CPU", True)
    try:
        y = sess.run(None, {"x": np.ones((1, 1, 8, 8), np.float32)})[0]
    except Exception as e:  # noqa: BLE001
        return GpuStatus(False, f"CUDA test failed ({str(e).splitlines()[0]}); using CPU", True)
    if float(y[0, 0, 4, 4]) != 9.0:
        return GpuStatus(False, "CUDA test gave a wrong result; using CPU", True)
    name = gpu_name() or "NVIDIA GPU"
    return GpuStatus(True, name + (f" (CUDA from {where})" if where else ""), True)


# --------------------------------------------------------- Oemer child ---

def requested_device(env: dict | None = None) -> str:
    env = os.environ if env is None else env
    d = env.get(DEVICE_ENV, "auto").strip().lower()
    return d if d in DEVICES else "auto"


_providers: list[str] = ["CPUExecutionProvider"]


class GpuUnavailable(RuntimeError):
    pass


def setup_for_oemer() -> str:
    """Child side: choose the device, make every onnxruntime session Oemer
    opens use it, and print a DEVICE_MARKER line. Returns 'gpu' or 'cpu'."""
    want = requested_device()
    status = probe() if want != "cpu" else GpuStatus(False, "CPU chosen", is_gpu_build())
    if want == "gpu" and not status.ok:
        reason = status.detail.split("; using CPU")[0]
        raise GpuUnavailable(f"GPU was requested (--device gpu) but cannot be used: {reason}. "
                             f"{INSTALL_HINT} Or use --device auto / cpu.")
    device = "gpu" if status.ok else "cpu"
    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "gpu"
                 else ["CPUExecutionProvider"])

    global _providers
    _providers = providers
    import onnxruntime as rt

    base = rt.InferenceSession
    if not getattr(base, "_smv_patched", False):
        class Session(base):  # type: ignore[misc, valid-type]
            """Oemer passes CUDA first even on CPU; use the chosen providers."""
            _smv_patched = True

            def __init__(self, path_or_bytes, sess_options=None, **kw):
                kw.pop("providers", None)
                kw.pop("provider_options", None)
                super().__init__(path_or_bytes, sess_options, providers=_providers, **kw)

        rt.InferenceSession = Session
    if device == "gpu":
        label = f"GPU, {status.detail}"
    elif want == "cpu":
        label = "CPU (chosen)"
    elif not status.gpu_build:
        label = "CPU"
    else:
        label = f"CPU (GPU not used: {status.detail.split('; using CPU')[0]})"
    print(f"{DEVICE_MARKER}{label}", flush=True)
    return device


def parse_device_line(output: str) -> str | None:
    for line in output.splitlines():
        if line.startswith(DEVICE_MARKER):
            return line[len(DEVICE_MARKER):].strip()
    return None


_GPU_ERROR = re.compile(r"CUDA|cuDNN|CUBLAS|cublas|cudnn|out of memory|CUDAExecutionProvider")


def looks_like_gpu_failure(output: str) -> bool:
    return bool(_GPU_ERROR.search(output))
