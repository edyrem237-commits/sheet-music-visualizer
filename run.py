"""Entry point: python run.py INPUT [--out DIR] [--engine oemer|audiveris]."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from smv.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
