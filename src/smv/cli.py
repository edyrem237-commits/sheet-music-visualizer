"""Command line: python run.py INPUT [--out DIR] [--engine oemer|audiveris]."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from . import __version__
from .omr import DEFAULT_TIMEOUT, ENGINES, OMRError, run_omr
from .preprocess import PreprocessError, preprocess

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run.py",
        description="Sheet music (PDF or image, one page) -> MusicXML.",
    )
    p.add_argument("input", type=Path, help="PDF, PNG or JPG of printed sheet music")
    p.add_argument("--out", type=Path, default=Path("out"), help="output folder (default: out)")
    p.add_argument("--engine", choices=ENGINES, default="oemer", help="OMR engine (default: oemer)")
    p.add_argument("--no-fallback", action="store_true",
                   help="do not try the other engine if the first one fails")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                   help=f"OMR timeout in seconds (default: {DEFAULT_TIMEOUT})")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    src: Path = args.input
    if src.suffix.lower() not in SUPPORTED:
        print(f"Error: unsupported file type {src.suffix!r}. Use PDF, PNG or JPG.", file=sys.stderr)
        return 2

    out_dir: Path = args.out
    work = out_dir / "work"
    try:
        t0 = time.perf_counter()
        print(f"Preprocessing {src} ...")
        clean = preprocess(src, work)[0]
        print(f"Running OMR ({args.engine}); this can take several minutes on CPU ...")
        xml = run_omr(clean, engine=args.engine, out_dir=work, timeout=args.timeout,
                      fallback=not args.no_fallback)
        final = out_dir / f"{src.stem}.musicxml"
        shutil.copyfile(xml, final)
    except (PreprocessError, OMRError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(f"Wrote {final}  ({time.perf_counter() - t0:.0f} s)")
    print("Review it in MuseScore before converting; OMR output often needs fixes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
