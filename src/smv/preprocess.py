"""Turn a PDF page or an image (scan or screenshot) into a clean PNG for OMR.

Oemer rescales every input to about 3.5M pixels before inference, so it
works best on a full page at print scale. A single cropped system or a
small screenshot gets blown up far past what the model was trained on.
To fix that we:
  1. render PDFs at 300 dpi (images are used as-is),
  2. measure the staff-line spacing and rescale so it matches a printed
     page at 300 dpi (TARGET_STAFF_SPACE px); if no staff is found, upscale
     narrow images to MIN_WIDTH,
  3. grayscale, binarize (Otsu) and deskew,
  4. paste the result onto a white A4 canvas at 300 dpi.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PDF_DPI = 300
MIN_WIDTH = 2500
TARGET_STAFF_SPACE = 21.0  # px between staff lines on a 300 dpi page
A4_W, A4_H = 2480, 3508  # A4 at 300 dpi
MARGIN = 150
MAX_DESKEW_DEG = 5.0


class PreprocessError(RuntimeError):
    pass


def load_pdf_page(path: Path, page: int = 0, dpi: int = PDF_DPI) -> np.ndarray:
    """Render one PDF page to a grayscale uint8 array."""
    import pymupdf as fitz

    with fitz.open(path) as doc:
        if doc.page_count == 0:
            raise PreprocessError(f"PDF has no pages: {path}")
        if doc.page_count > 1:
            print(f"Note: {path.name} has {doc.page_count} pages; using page 1 only.")
        pix = doc[page].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


def load_image(path: Path) -> np.ndarray:
    """Load an image as grayscale uint8; transparent pixels become white."""
    data = np.fromfile(str(path), np.uint8)  # works with non-ASCII Windows paths
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise PreprocessError(f"Cannot read image: {path}")
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)
        img = rgb.astype(np.uint8)
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)


def estimate_staff_space(gray: np.ndarray) -> float | None:
    """Distance between staff lines in px (line thickness + gap), or None.

    Uses the classic vertical run-length method: the most common black run
    is the line thickness, the most common white run is the gap.
    """
    binary = gray < 128
    h, w = binary.shape
    if h < 20 or w < 20:
        return None
    cols = binary[:, :: max(1, w // 400)].T.astype(np.int8)  # sample ~400 columns
    black_runs, white_runs = [], []
    for col in cols:
        d = np.diff(np.concatenate(([0], col, [0])))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        if len(starts) < 5:
            continue
        black_runs.append(ends - starts)
        white_runs.append(starts[1:] - ends[:-1])
    if not black_runs:
        return None
    black = np.bincount(np.concatenate(black_runs))
    white = np.bincount(np.concatenate(white_runs))
    if len(white) < 3:
        return None
    thick = int(np.argmax(black[1:]) + 1)
    gap = int(np.argmax(white[2:]) + 2)
    # Staff lines are thin compared with the gaps between them.
    if gap < 3 or thick > gap:
        return None
    return float(thick + gap)


def binarize(gray: np.ndarray) -> np.ndarray:
    _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out


def estimate_skew(binary: np.ndarray) -> float:
    """Skew angle in degrees from long, near-horizontal lines (staff lines)."""
    ink = (binary < 128).astype(np.uint8) * 255
    min_len = max(50, binary.shape[1] // 4)
    lines = cv2.HoughLinesP(ink, 1, np.pi / 1800, 200, minLineLength=min_len, maxLineGap=10)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) <= MAX_DESKEW_DEG:
            angles.append(a)
    return float(np.median(angles)) if angles else 0.0


def deskew(binary: np.ndarray) -> np.ndarray:
    angle = estimate_skew(binary)
    if abs(angle) < 0.1:
        return binary
    h, w = binary.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


def crop_to_content(binary: np.ndarray, pad: int = 20) -> np.ndarray:
    ys, xs = np.where(binary < 128)
    if len(ys) == 0:
        raise PreprocessError("Image is blank after binarization.")
    y0, y1 = max(0, ys.min() - pad), min(binary.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(binary.shape[1], xs.max() + pad + 1)
    return binary[y0:y1, x0:x1]


def place_on_page(content: np.ndarray) -> np.ndarray:
    """Paste content at the top of a white A4-shaped canvas (grows if needed)."""
    h, w = content.shape
    page_w = max(A4_W, w + 2 * MARGIN)
    page_h = max(round(page_w * A4_H / A4_W), h + 2 * MARGIN)
    page = np.full((page_h, page_w), 255, np.uint8)
    x = (page_w - w) // 2
    page[MARGIN : MARGIN + h, x : x + w] = content
    return page


def normalize(gray: np.ndarray) -> np.ndarray:
    """Scale, binarize, deskew and place on a page. Returns uint8 grayscale."""
    space = estimate_staff_space(gray)
    if space is not None:
        scale = TARGET_STAFF_SPACE / space
    elif gray.shape[1] < MIN_WIDTH:
        scale = MIN_WIDTH / gray.shape[1]
    else:
        scale = 1.0
    if abs(scale - 1.0) > 0.03:
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interp)
    binary = deskew(binarize(gray))
    return place_on_page(crop_to_content(binary))


def preprocess(path: str | Path, out_dir: str | Path | None = None) -> list[Path]:
    """Clean one page of a PDF/PNG/JPG for OMR. Returns [path to cleaned PNG]."""
    path = Path(path)
    if not path.exists():
        raise PreprocessError(f"Input not found: {path}")
    out_dir = Path(out_dir) if out_dir else path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    if path.suffix.lower() == ".pdf":
        gray = load_pdf_page(path)
    else:
        gray = load_image(path)

    page = normalize(gray)
    out = out_dir / f"{path.stem}_clean.png"
    ok, buf = cv2.imencode(".png", page)
    if not ok:
        raise PreprocessError(f"Failed to encode {out}")
    buf.tofile(str(out))
    return [out]
