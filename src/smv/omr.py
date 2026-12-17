"""Optical music recognition: cleaned PNG -> MusicXML.

Oemer runs in a subprocess (`python -m oemer.ete`) so a crash or a hang in
the model cannot take the CLI down, and a timeout can be enforced.
Audiveris is an optional fallback, used only if `audiveris` is on PATH.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

DEFAULT_TIMEOUT = 20 * 60  # seconds; Oemer takes a few minutes per page on CPU
ENGINES = ("oemer", "audiveris")


class OMRError(RuntimeError):
    pass


# ---------------------------------------------------------------- Oemer ----

def oemer_available() -> bool:
    return importlib.util.find_spec("oemer") is not None


def _oemer_dir() -> Path:
    spec = importlib.util.find_spec("oemer")
    if spec is None or spec.origin is None:
        raise OMRError(
            "Oemer is not installed. Run: pip install --no-deps -r requirements-oemer.txt"
        )
    return Path(spec.origin).parent


def oemer_checkpoints_missing() -> list[Path]:
    """Model files Oemer needs that are not downloaded yet."""
    ck = _oemer_dir() / "checkpoints"
    want = [ck / d / "model.onnx" for d in ("unet_big", "seg_net")]
    return [p for p in want if not p.exists()]


def ensure_oemer_checkpoints() -> None:
    """Download Oemer's models (~110 MB of ONNX) on first run."""
    missing = oemer_checkpoints_missing()
    if not missing:
        return
    from oemer.ete import CHECKPOINTS_URL, download_file

    print("First run: downloading Oemer models (about 110 MB). This happens once.")
    ck = _oemer_dir() / "checkpoints"
    for title, url in CHECKPOINTS_URL.items():
        if not title.endswith(".onnx"):
            continue  # .h5 weights are only for the TensorFlow backend
        sub = "unet_big" if title.startswith("1st") else "seg_net"
        dest = ck / sub / "model.onnx"
        if dest.exists():
            continue
        tmp = dest.with_suffix(".part")
        try:
            download_file(title, url, str(tmp))
            tmp.replace(dest)
        except Exception as e:  # network errors, disk full, ...
            tmp.unlink(missing_ok=True)
            raise OMRError(
                f"Could not download Oemer model {title} from {url}: {e}\n"
                f"Download it manually and save it as {dest}"
            ) from e


def check_onnxruntime() -> None:
    """Oemer's models fail to load on onnxruntime >= 1.20 (negative pads)."""
    from .gpu import ort_distribution

    dist = ort_distribution()
    if dist is None:
        raise OMRError("onnxruntime is not installed. Run: pip install -e .")
    name, v = dist
    major, minor = (int(x) for x in v.split(".")[:2])
    if (major, minor) >= (1, 20):
        raise OMRError(
            f"{name} {v} cannot load Oemer's model. "
            f"Run: pip install {name}==1.19.2"
        )


OEMER_FLAG = "--run-oemer"  # hidden: makes the frozen exe act as the oemer CLI


def oemer_command() -> list[str]:
    """How to start Oemer in a child process (python, or the frozen exe)."""
    if getattr(sys, "frozen", False):
        return [sys.executable, OEMER_FLAG]
    # Not `-m oemer.ete`: oemer_entry first picks the GPU or CPU (gpu.py).
    return [sys.executable, "-c",
            "import sys; from smv.omr import oemer_entry; sys.exit(oemer_entry(sys.argv[1:]))"]


def oemer_entry(argv: list[str]) -> int:
    """Run Oemer's own CLI in this process (child side of OEMER_FLAG)."""
    from oemer import ete

    from .gpu import GpuUnavailable, setup_for_oemer

    try:
        setup_for_oemer()
    except GpuUnavailable as e:
        print(f"Error: {e}", file=sys.stderr)
        return 3

    sys.argv = ["oemer", *argv]
    ete.main()
    return 0


TIPS = (
    "Things to try:\n"
    "  - Use a larger, sharper image: zoom in on the score before taking the screenshot\n"
    "    (staff lines at least ~10 px apart), or export the page as a PDF.\n"
    "  - Crop to the music only (no window borders, toolbars or dark UI around it).\n"
    "  - Use one system (one line of music) per image if a full page fails."
)

# (marker in Oemer's traceback, plain-language reason)
KNOWN_OEMER_FAILURES = (
    (("staffline_extraction", "align_staffs", "max() arg is an empty sequence"),
     "Oemer could not find the staff lines (the 5-line staves) in the image."),
    (("MemoryError", "Unable to allocate"), "Oemer ran out of memory."),
)


def explain_oemer_failure(png: Path, code: int, output: str, log: Path | None) -> str:
    """Short, readable reason for an Oemer crash instead of a raw traceback."""
    lines = output.strip().splitlines()
    gpu_line = next((ln for ln in lines if "GPU was requested" in ln), None)
    if gpu_line:  # not a problem with the image: no screenshot tips
        return gpu_line.removeprefix("Error: ").strip()
    reason = next((why for markers, why in KNOWN_OEMER_FAILURES
                   if any(m in output for m in markers)), None)
    if reason is None:
        last = next((ln.strip() for ln in reversed(lines) if ln.strip()
                     and not ln.startswith("[PYI-")), "no output")
        reason = f"Oemer stopped with: {last}"
    msg = f"Oemer failed on {png.name} (exit {code}). {reason}\n{TIPS}"
    if log is not None:
        msg += f"\nFull Oemer output: {log}"
    return msg


def _oemer_once(cmd: list[str], env: dict, png: Path, timeout: float):
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, env=env,
            encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired as e:
        raise OMRError(f"Oemer timed out after {timeout:.0f} s on {png.name}") from e


def run_oemer(png: Path, out_dir: Path, timeout: float = DEFAULT_TIMEOUT) -> Path:
    from . import gpu

    check_onnxruntime()
    ensure_oemer_checkpoints()
    cmd = oemer_command() + [str(png), "-o", str(out_dir)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    out = out_dir / f"{png.stem}.musicxml"
    t0 = time.perf_counter()
    proc = _oemer_once(cmd, env, png, timeout)
    device = gpu.parse_device_line(proc.stdout or "")
    if (proc.returncode != 0 and device and device.startswith("GPU")
            and gpu.requested_device(env) == "auto"
            and gpu.looks_like_gpu_failure((proc.stderr or "") + (proc.stdout or ""))):
        print("Oemer failed on the GPU; trying again on the CPU ...", flush=True)
        env[gpu.DEVICE_ENV] = "cpu"
        t0 = time.perf_counter()
        proc = _oemer_once(cmd, env, png, timeout)
        device = gpu.parse_device_line(proc.stdout or "")
    if proc.returncode != 0 or not out.exists():
        log = out_dir / f"{png.stem}_oemer.log"
        log.write_text(f"$ {' '.join(cmd)}\nexit {proc.returncode}\n\n--- stdout ---\n"
                       f"{proc.stdout}\n--- stderr ---\n{proc.stderr}", encoding="utf-8")
        raise OMRError(explain_oemer_failure(png, proc.returncode, proc.stderr or proc.stdout or "",
                                             log))
    if device:
        print(f"Oemer read the notes in {time.perf_counter() - t0:.0f} s on {device}")
    # Oemer also writes a debug "teaser" image; keep it for review, it is small.
    return out


# ------------------------------------------------------------ Audiveris ----

def audiveris_path() -> str | None:
    return shutil.which("audiveris") or shutil.which("Audiveris")


def run_audiveris(png: Path, out_dir: Path, timeout: float = DEFAULT_TIMEOUT) -> Path:
    exe = audiveris_path()
    if exe is None:
        raise OMRError("Audiveris is not on PATH.")
    cmd = [exe, "-batch", "-export", "-output", str(out_dir), "--", str(png)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              errors="replace")
    except subprocess.TimeoutExpired as e:
        raise OMRError(f"Audiveris timed out after {timeout:.0f} s") from e
    # Audiveris writes <stem>.mxl (compressed MusicXML), sometimes in a subfolder.
    found = sorted(out_dir.rglob(f"{png.stem}*.mxl")) + sorted(
        out_dir.rglob(f"{png.stem}*.musicxml")
    )
    if proc.returncode != 0 or not found:
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-15:])
        raise OMRError(f"Audiveris failed (exit {proc.returncode}):\n{tail}")
    src = found[0]
    out = out_dir / f"{png.stem}.musicxml"
    if src.suffix == ".mxl":
        extract_mxl(src, out)
    elif src != out:
        shutil.copyfile(src, out)
    return out


def extract_mxl(mxl: Path, out: Path) -> Path:
    """Unpack a compressed .mxl into a plain .musicxml file."""
    with zipfile.ZipFile(mxl) as z:
        names = [n for n in z.namelist() if not n.startswith("META-INF/")]
        root = None
        if "META-INF/container.xml" in z.namelist():
            import xml.etree.ElementTree as ET

            tree = ET.fromstring(z.read("META-INF/container.xml"))
            el = tree.find(".//{*}rootfile")
            if el is not None:
                root = el.get("full-path")
        root = root or next(n for n in names if n.endswith((".xml", ".musicxml")))
        out.write_bytes(z.read(root))
    return out


# ------------------------------------------------------------------ API ----

def run_omr(png: str | Path, engine: str = "oemer", out_dir: str | Path | None = None,
            timeout: float = DEFAULT_TIMEOUT, fallback: bool = True) -> Path:
    """Recognize one cleaned page. Returns the path of the .musicxml file.

    With fallback=True, an Oemer failure retries with Audiveris if it is on
    PATH (and vice versa, Audiveris -> Oemer if Oemer is installed).
    """
    png = Path(png)
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}")
    if not png.exists():
        raise OMRError(f"Image not found: {png}")
    out_dir = Path(out_dir) if out_dir else png.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    runners = {"oemer": run_oemer, "audiveris": run_audiveris}
    order = [engine]
    if fallback:
        other = "audiveris" if engine == "oemer" else "oemer"
        if (other == "audiveris" and audiveris_path()) or (other == "oemer" and oemer_available()):
            order.append(other)

    errors = []
    for name in order:
        try:
            return runners[name](png, out_dir, timeout)
        except OMRError as e:
            errors.append(f"[{name}] {e}")
            if name != order[-1]:
                print(f"{name} failed, trying {order[order.index(name) + 1]}...")
    raise OMRError("\n".join(errors))
