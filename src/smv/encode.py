"""Pipe raw RGB frames into ffmpeg (H.264 MP4) and mux a WAV soundtrack."""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np


class EncodeError(RuntimeError):
    pass


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def check_ffmpeg() -> str:
    exe = find_ffmpeg()
    if exe is None:
        raise EncodeError("ffmpeg not found on PATH. Install it (winget install ffmpeg) "
                          "or use --no-video to stop at MIDI.")
    return exe


def ffmpeg_command(out: Path, size: tuple[int, int], fps: int, wav: Path | None = None,
                   audio_delay: float = 0.0, crf: int = 18, preset: str = "medium") -> list[str]:
    w, h = size
    cmd = [check_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if wav is not None:
        cmd += ["-i", str(wav)]
    cmd += ["-map", "0:v:0"]
    if wav is not None:
        cmd += ["-map", "1:a:0"]
        if audio_delay > 0:
            # Shift the soundtrack so the song (and its sound) starts after the lead-in.
            cmd += ["-af", f"adelay=delays={round(audio_delay * 1000)}:all=1"]
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-r", str(fps), "-movflags", "+faststart", str(out)]
    return cmd


def encode_video(frames: Iterable[np.ndarray], out: str | Path, size: tuple[int, int], fps: int,
                 wav: str | Path | None = None, audio_delay: float = 0.0, crf: int = 18,
                 preset: str = "medium", total_frames: int | None = None,
                 progress: bool = True) -> Path:
    """Encode (H, W, 3) uint8 RGB frames to an MP4, optionally with audio."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ffmpeg_command(out, size, fps, Path(wav) if wav else None, audio_delay, crf, preset)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    n = 0
    try:
        for frame in frames:
            if frame.shape != (size[1], size[0], 3) or frame.dtype != np.uint8:
                raise EncodeError(f"frame {n} has shape {frame.shape} {frame.dtype}, "
                                  f"expected {(size[1], size[0], 3)} uint8")
            proc.stdin.write(frame.tobytes())
            n += 1
            if progress and n % fps == 0:
                pct = f" {100 * n / total_frames:3.0f}%" if total_frames else ""
                print(f"\rEncoding video{pct} ({n / fps:.0f} s)", end="", file=sys.stderr)
        proc.stdin.close()
    except BrokenPipeError:
        pass  # ffmpeg exited early; its stderr says why
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    err = proc.stderr.read().decode(errors="replace")
    rc = proc.wait()
    if progress:
        print(file=sys.stderr)
    if rc != 0 or not out.exists():
        raise EncodeError(f"ffmpeg failed (exit {rc}):\n{err.strip()[-2000:]}")
    return out
