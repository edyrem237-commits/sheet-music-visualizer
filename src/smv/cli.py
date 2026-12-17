"""Command line.

  python run.py INPUT [--out DIR] [--engine oemer|audiveris] [--no-review]
  python run.py --from-xml FILE.musicxml [--out DIR]
  python run.py --gui [FILE]          (window; also: no arguments, or double-click the exe)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import __version__
from .audio import AudioError, check_audio_tools, midi_to_wav, wav_duration
from .convert import ConvertError, load_song, musicxml_to_midi
from .omr import DEFAULT_TIMEOUT, ENGINES, OEMER_FLAG, OMRError, oemer_entry, run_omr
from .preprocess import PreprocessError, preprocess
from .encode import EncodeError, check_ffmpeg, encode_video
from .gpu import DEVICE_ENV, DEVICES, STATUS_FLAG as GPU_STATUS_FLAG

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
XML_SUFFIXES = {".musicxml", ".xml", ".mxl"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sheet-music-visualizer" if getattr(sys, "frozen", False) else "run.py",
        description="Sheet music (PDF or image, one page) -> MusicXML -> MIDI -> falling-notes MP4.",
    )
    p.add_argument("input", type=Path, nargs="?", help="PDF, PNG or JPG of printed sheet music")
    p.add_argument("--from-xml", type=Path, metavar="FILE",
                   help="skip OMR and start from an (edited) MusicXML file")
    p.add_argument("--out", type=Path, default=Path("out"), help="output folder (default: out)")
    p.add_argument("--engine", choices=ENGINES, default="oemer", help="OMR engine (default: oemer)")
    p.add_argument("--device", choices=DEVICES, default="auto",
                   help="where Oemer reads the notes: gpu (NVIDIA, GPU edition), cpu, or "
                        "auto = GPU if it works, else CPU (default: auto)")
    p.add_argument("--no-fallback", action="store_true",
                   help="do not try the other engine if the first one fails")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                   help=f"OMR timeout in seconds (default: {DEFAULT_TIMEOUT})")
    p.add_argument("--no-review", action="store_true",
                   help="do not pause after OMR to review the MusicXML")
    p.add_argument("--musescore", type=Path, metavar="PATH",
                   help="MuseScore executable to open the MusicXML for review "
                        "(default: auto-detect)")
    p.add_argument("--soundfont", type=Path, metavar="SF2",
                   help="General MIDI SoundFont for the piano audio (or set SMV_SOUNDFONT)")
    p.add_argument("--no-video", action="store_true", help="stop after writing the MIDI file")
    p.add_argument("--fps", type=int, default=60, help="video frame rate (default: 60)")
    p.add_argument("--lead-in", type=float, default=2.0, metavar="SEC",
                   help="seconds of falling notes before the first note sounds (default: 2)")
    p.add_argument("--preset", default="medium",
                   help="x264 preset, e.g. veryfast for quicker encodes (default: medium)")
    p.add_argument("--play", action="store_true",
                   help="open a live preview window instead of writing the MP4")
    p.add_argument("--play-after", action="store_true",
                   help="write the MP4, then open the live preview window")
    p.add_argument("--preview-png", action="store_true",
                   help="also write a few still frames of the falling-notes video")
    p.add_argument("--gui", action="store_true",
                   help="open the window (also what double-clicking the exe does)")
    p.add_argument("--check", action="store_true",
                   help="list which external tools (ffmpeg, fluidsynth, ...) were found, then exit")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


# ---------------------------------------------------------------- review ---

def find_musescore(explicit: Path | None = None) -> Path | None:
    """MuseScore executable: --musescore, PATH, or the usual Windows installs."""
    if explicit:
        return explicit if explicit.exists() else None
    for name in ("MuseScore4", "MuseScore3", "mscore4portable", "mscore", "musescore"):
        found = shutil.which(name)
        if found:
            return Path(found)
    for env in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
        base = os.environ.get(env)
        if not base:
            continue
        for ver in ("4", "3"):
            exe = Path(base, f"MuseScore {ver}", "bin", f"MuseScore{ver}.exe")
            if exe.exists():
                return exe
    return None


def review(xml: Path, musescore: Path | None, input_fn=input) -> None:
    """Pause so the user can fix the MusicXML before it is converted."""
    print()
    print(f"MusicXML written to: {xml.resolve()}")
    if musescore:
        try:
            subprocess.Popen([str(musescore), str(xml.resolve())])
            print(f"Opened in MuseScore ({musescore.name}).")
        except OSError as e:
            print(f"Could not start MuseScore ({e}); open the file yourself.")
    else:
        print("MuseScore not found (use --musescore PATH); open the file in any score editor.")
    print("Fix any wrong notes, then use File > Export > MusicXML and overwrite that file")
    print("(MuseScore's plain Save makes a .mscz, which this tool does not read).")
    if os.environ.get("SMV_GUI_CHILD") and input_fn is input:
        from .gui import REVIEW_MARKER  # the window shows a Continue button

        print(f"{REVIEW_MARKER}{xml.resolve()}", flush=True)
        sys.stdin.readline()
        return
    if not sys.stdin or not sys.stdin.isatty():
        if input_fn is input:
            print("No interactive terminal; continuing without waiting.")
            return
    input_fn("Press Enter to continue to MIDI... ")


# ------------------------------------------------------------------ main ---

def _run_omr_stage(args, out_dir: Path) -> Path:
    src: Path = args.input
    work = out_dir / "work"
    print(f"Preprocessing {src} ...")
    clean = preprocess(src, work)[0]
    os.environ[DEVICE_ENV] = args.device  # read by the Oemer child (gpu.py)
    where = {"auto": "GPU if available", "gpu": "GPU", "cpu": "CPU"}[args.device]
    print(f"Running OMR ({args.engine}, {where}); this can take a few minutes ...")
    xml = run_omr(clean, engine=args.engine, out_dir=work, timeout=args.timeout,
                  fallback=not args.no_fallback)
    final = out_dir / f"{src.stem}.musicxml"
    shutil.copyfile(xml, final)
    return final


VIDEO_SIZE = (1920, 1080)


def _wants_mp4(args) -> bool:
    return not args.no_video and not args.play


def _check_video_tools(args) -> None:
    if _wants_mp4(args):
        check_ffmpeg()
        check_audio_tools(args.soundfont)


def _play_stage(args, song, mid: Path, out_dir: Path) -> None:
    from .player import play  # opens a window

    wav = out_dir / "work" / f"{mid.stem}.wav"
    if not wav.exists():
        try:
            midi_to_wav(mid, wav, args.soundfont)
        except AudioError as e:
            print(f"Warning: no audio for the preview ({e.args[0].splitlines()[0]})")
            wav = None
    print("Playing. Space: pause, left/right: seek 5 s, up/down: speed, Esc: quit.")
    stats = play(song, wav, lead_in=max(0.0, args.lead_in), title=mid.stem)
    print(f"Preview closed ({stats.fps:.0f} fps average).")


def _video_stage(args, song, mid: Path, out_dir: Path) -> Path:
    from .render import TAIL, frame_count, render_frames  # imports pygame

    wav = midi_to_wav(mid, out_dir / "work" / f"{mid.stem}.wav", args.soundfont)
    lead = max(0.0, args.lead_in)
    # Video covers the song plus the sound's release tail, whichever is longer.
    end = max(song.duration + TAIL, wav_duration(wav))
    total = frame_count(song, args.fps, -lead, end)
    frames = render_frames(song, fps=args.fps, size=VIDEO_SIZE, start=-lead, end=end)
    mp4 = out_dir / f"{mid.stem}.mp4"
    print(f"Rendering {total / args.fps:.0f} s of video at {args.fps} fps ...")
    return encode_video(frames, mp4, VIDEO_SIZE, args.fps, wav=wav, audio_delay=lead,
                        preset=args.preset, total_frames=total)


def check_report(soundfont: Path | None = None) -> bool:
    """Print which external tools were found. Returns True if MP4 output works."""
    from . import audio, bundle, encode, omr

    def line(name, ok, detail):
        print(f"  [{'ok' if ok else '--'}] {name:<11} {detail}")

    def where(found, bundled) -> str:
        return "bundled" if bundled is not None and str(found) == str(bundled) else str(found)

    print(f"sheet-music-visualizer {__version__}")
    ff = encode.find_ffmpeg()
    line("ffmpeg", ff is not None,
         where(ff, encode.bundled_ffmpeg()) if ff else "not found (needed for MP4)")
    fs = audio.find_fluidsynth()
    line("fluidsynth", fs is not None,
         where(fs, bundle.bundled_fluidsynth()) if fs else "not found (needed for audio)")
    sf = audio.find_soundfont(soundfont)
    line("SoundFont", sf is not None,
         (where(sf, bundle.bundled_soundfont()) + (f" ({sf.name})" if sf == bundle.bundled_soundfont() else ""))
         if sf else "none: pass --soundfont or set SMV_SOUNDFONT")
    if omr.oemer_available():
        missing = omr.oemer_checkpoints_missing()
        line("Oemer", True, "models ready" if not missing else "models download on first run (~110 MB)")
    else:
        line("Oemer", False, "not installed")
    au = omr.audiveris_path()
    line("Audiveris", au is not None, au or "optional, not found")
    from .gui import tk_available

    tk = tk_available()
    line("Window", tk, "ready (double-click the exe or use --gui)" if tk else "tkinter missing")
    from . import gpu

    g = gpu.probe()
    line("GPU", g.ok, g.detail)
    ms = find_musescore()
    line("MuseScore", ms is not None, str(ms) if ms else "optional, for the review step")
    return ff is not None and fs is not None and sf is not None


def _opens_window(raw: list[str]) -> bool:
    """Open the window instead of the CLI: the exe was double-clicked (or a
    file was dropped on it) in Explorer, or run.py was started with no args."""
    if os.environ.get("SMV_GUI_CHILD"):
        return False
    if getattr(sys, "frozen", False):
        from .gui import owns_console

        if not owns_console():
            return False  # started from a terminal: keep the command line
        return not raw or (len(raw) == 1 and Path(raw[0]).is_file())
    return not raw and sys.stdin is not None and sys.stdin.isatty()


def main(argv: list[str] | None = None, input_fn=input) -> int:
    raw = sys.argv[1:] if argv is None else argv
    if raw[:1] == [OEMER_FLAG]:  # frozen exe re-invoked as the Oemer worker
        return oemer_entry(raw[1:])
    if raw[:1] == [GPU_STATUS_FLAG]:  # hidden: one line for the window's GPU status
        from .gpu import probe

        g = probe()
        print(f"{'ok' if g.ok else '--'} {g.detail}")
        return 0
    if raw[:1] == ["--gui"] or _opens_window(raw):
        from .gui import run_gui

        rest = [a for a in raw if a != "--gui"]
        return run_gui(rest[0] if rest else None)
    if getattr(sys, "frozen", False) and not raw:  # run bare from a terminal
        check_report()
        print()
        build_parser().print_help()
        print("\nRun it with a file, e.g.  .\\sheet-music-visualizer.exe mysong.pdf")
        print("or open the window with  .\\sheet-music-visualizer.exe --gui")
        return 0
    parser = build_parser()
    args = parser.parse_args(raw)
    if args.check:
        return 0 if check_report(args.soundfont) else 1
    if (args.input is None) == (args.from_xml is None):
        parser.error("give either INPUT or --from-xml FILE (not both)")
    if args.play and args.play_after:
        parser.error("use --play (preview only) or --play-after (MP4, then preview), not both")

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        if args.from_xml:
            xml = args.from_xml
            if xml.suffix.lower() not in XML_SUFFIXES:
                print(f"Error: --from-xml expects .musicxml/.xml/.mxl, got {xml.suffix!r}",
                      file=sys.stderr)
                return 2
            if not xml.exists():
                print(f"Error: not found: {xml}", file=sys.stderr)
                return 2
            _check_video_tools(args)
        else:
            if args.input.suffix.lower() not in SUPPORTED:
                print(f"Error: unsupported file type {args.input.suffix!r}. Use PDF, PNG or JPG.",
                      file=sys.stderr)
                return 2
            _check_video_tools(args)  # fail now, not after minutes of OMR
            xml = _run_omr_stage(args, out_dir)
            print(f"Wrote {xml}  ({time.perf_counter() - t0:.0f} s)")
            if not args.no_review:
                review(xml, find_musescore(args.musescore), input_fn)

        mid = musicxml_to_midi(xml, out_dir / f"{xml.stem}.mid")
        song = load_song(mid)
    except (PreprocessError, OMRError, ConvertError, AudioError, EncodeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    hands = {h: sum(n.hand == h for n in song.notes) for h in ("R", "L", "?")}
    print(f"Wrote {mid}: {len(song.notes)} notes (R {hands['R']}, L {hands['L']}"
          + (f", ? {hands['?']}" if hands["?"] else "")
          + f"), {song.duration:.1f} s at {song.tempo_bpm:.0f} bpm")
    if args.preview_png:
        from .render import save_preview_pngs  # imports pygame

        for p in save_preview_pngs(song, out_dir, mid.stem):
            print(f"Wrote {p}")
    if _wants_mp4(args):
        try:
            mp4 = _video_stage(args, song, mid, out_dir)
        except (AudioError, EncodeError) as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        print(f"Wrote {mp4}  (total {time.perf_counter() - t0:.0f} s)")
    if args.play or args.play_after:
        _play_stage(args, song, mid, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
