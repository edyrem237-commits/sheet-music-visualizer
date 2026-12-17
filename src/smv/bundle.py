"""Tools shipped inside the app: fluidsynth and a piano SoundFont.

Frozen exe: <app>/_internal/tools/   (PyInstaller sys._MEIPASS)
From source: <repo>/vendor/           (filled by scripts/build_exe.ps1)

Layout:
  fluidsynth/bin/fluidsynth(.exe) + its DLLs
  soundfonts/*.sf2
ffmpeg comes from the imageio-ffmpeg package instead (see encode.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

EXE = ".exe" if sys.platform == "win32" else ""


def bundle_dir() -> Path | None:
    if getattr(sys, "frozen", False):
        d = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "tools"
    else:
        d = Path(__file__).resolve().parents[2] / "vendor"
    return d if d.is_dir() else None


def bundled_fluidsynth() -> Path | None:
    d = bundle_dir()
    if d is None:
        return None
    exe = d / "fluidsynth" / "bin" / f"fluidsynth{EXE}"
    return exe if exe.is_file() else None


def bundled_soundfont() -> Path | None:
    d = bundle_dir()
    if d is None:
        return None
    sfs = sorted((d / "soundfonts").glob("*.sf2"))
    return sfs[0] if sfs else None
