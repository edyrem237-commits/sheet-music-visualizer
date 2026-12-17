"""MIDI -> WAV with the fluidsynth command-line program and a SoundFont."""

from __future__ import annotations

import os
import shutil
import subprocess
import wave
from pathlib import Path

from . import bundle

SAMPLE_RATE = 44100
GAIN = 0.8
SOUNDFONT_ENV = "SMV_SOUNDFONT"
FLUIDSYNTH_ENV = "SMV_FLUIDSYNTH"


class AudioError(RuntimeError):
    pass


def find_fluidsynth() -> str | None:
    """fluidsynth executable: $SMV_FLUIDSYNTH, else the bundled copy, else PATH."""
    env = os.environ.get(FLUIDSYNTH_ENV)
    if env:
        return env if Path(env).exists() else None
    bundled = bundle.bundled_fluidsynth()
    return str(bundled) if bundled else shutil.which("fluidsynth")


def find_soundfont(explicit: str | Path | None = None) -> Path | None:
    """SoundFont: --soundfont, else $SMV_SOUNDFONT, else the bundled piano."""
    cand = explicit or os.environ.get(SOUNDFONT_ENV)
    if not cand:
        return bundle.bundled_soundfont()
    p = Path(cand).expanduser()
    return p if p.is_file() else None


def check_audio_tools(soundfont: str | Path | None) -> tuple[str, Path]:
    """Return (fluidsynth, soundfont) or raise AudioError with setup help."""
    fs = find_fluidsynth()
    if fs is None:
        raise AudioError(
            "fluidsynth not found (the Windows app ships its own copy; from source, "
            "download it from github.com/FluidSynth/fluidsynth/releases and add its bin "
            f"folder to PATH, or set {FLUIDSYNTH_ENV}). Use --no-video to stop at MIDI."
        )
    sf = find_soundfont(soundfont)
    if sf is None:
        where = f" ({soundfont} does not exist)" if soundfont else ""
        raise AudioError(
            f"No SoundFont{where}. Download a General MIDI piano .sf2 (for example "
            "FluidR3_GM.sf2 or Salamander Grand Piano) and pass --soundfont PATH "
            f"or set {SOUNDFONT_ENV}. Use --no-video to stop at MIDI."
        )
    return fs, sf


def midi_to_wav(midi: str | Path, wav: str | Path, soundfont: str | Path | None = None,
                sample_rate: int = SAMPLE_RATE, gain: float = GAIN, timeout: float = 600) -> Path:
    """Render a MIDI file to a 16-bit stereo WAV. Sound starts at MIDI time 0."""
    fs, sf = check_audio_tools(soundfont)
    wav = Path(wav)
    wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [fs, "-ni", "-q", "-g", str(gain), "-r", str(sample_rate),
           "-F", str(wav), "-T", "wav", "-O", "s16", str(sf), str(midi)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              errors="replace")
    except subprocess.TimeoutExpired as e:
        raise AudioError(f"fluidsynth timed out after {timeout:.0f} s") from e
    if proc.returncode != 0 or not wav.exists() or wav.stat().st_size <= 44:
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-10:])
        raise AudioError(f"fluidsynth failed (exit {proc.returncode}):\n{tail}")
    return wav


def wav_duration(wav: str | Path) -> float:
    with wave.open(str(wav), "rb") as w:
        return w.getnframes() / w.getframerate()
