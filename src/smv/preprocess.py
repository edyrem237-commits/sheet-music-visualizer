"""Turn a PDF page or an image (scan or screenshot) into a clean PNG for OMR.

Oemer rescales every input to about 3.5M pixels before inference, so it
works best on a full page at print scale. A single cropped system or a
small screenshot gets blown up far past what the model was trained on.
To fix that we:
  1. render PDFs at 300 dpi (images are used as-is),
  2. measure the staff-line spacing and rescale so it matches a printed
     page at 300 dpi (TARGET_STAFF_SPACE px); if no staff is found, upscale
     narrow images to MIN_WIDTH,
  3. grayscale, binarize and deskew,
  4. paste the result onto a white A4 canvas at 300 dpi.

Screenshots need extra care: the background is often grey (or dark, with a
dark theme), and staff lines are thinner than a pixel, so anti-aliasing
smears each line over two rows at a fraction of full darkness. A plain
threshold after upscaling drops some of those lines, and with fewer than
five lines per staff Oemer finds no staff at all and crashes. So we
normalize the image to "ink coverage" (0 = background, 1 = ink), merge a
line split over two pixels into one, and threshold coverage at about a
third when upscaling.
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
UPSCALE_COVERAGE_THRESHOLD = 0.33  # ink coverage that counts as black when upscaling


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


def ink_coverage(gray: np.ndarray) -> np.ndarray:
    """Float32 map of ink coverage: 0 on the background, 1 on full ink.

    The background level is the most common grey (so a light-grey
    screenshot background counts as paper); a dark background (dark theme)
    is inverted first.
    """
    hist = np.bincount(gray.ravel(), minlength=256)
    bg = int(np.argmax(hist))
    g = gray.astype(np.float32)
    if bg < 128:  # light ink on a dark background
        g = 255.0 - g
        bg = 255 - bg
    ink = float(np.percentile(g, 0.5))
    if bg - ink < 32:  # nothing that looks like ink
        return np.zeros(gray.shape, np.float32)
    return np.clip((bg - g) / (bg - ink), 0.0, 1.0)


def coverage_to_gray(cov: np.ndarray) -> np.ndarray:
    return np.round(255.0 * (1.0 - cov)).astype(np.uint8)


def merge_split_lines(cov: np.ndarray) -> np.ndarray:
    """Give each pair of neighbouring pixels' coverage to the darker one.

    A thin line drawn between two pixel rows shows up as two half-grey rows
    that each fall below a threshold; summed into one row it survives. Done
    vertically (staff lines, beams) and horizontally (stems, bar lines).
    Pixels never get lighter, and solid strokes do not grow.
    """
    out = cov.copy()
    for axis in (0, 1):
        a = np.moveaxis(cov, axis, 0)
        o = np.moveaxis(out, axis, 0)
        pair = a[:-1] + a[1:]
        first = a[:-1] >= a[1:]
        np.maximum(o[:-1], np.where(first, pair, 0), out=o[:-1])
        np.maximum(o[1:], np.where(first, 0, pair), out=o[1:])
    return np.clip(out, 0.0, 1.0)


def find_staves(binary: np.ndarray) -> list[list[float]]:
    """Rows of the staff lines of each 5-line staff found in a binary image.

    A staff line is a long horizontal black run; five of them, evenly
    spaced, make a staff. Used to check the cleaned page before OMR.
    """
    ink = (binary < 128).astype(np.uint8)
    h, w = ink.shape
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 8), 1))
    rows = np.where(cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel).any(axis=1))[0]
    if len(rows) == 0:
        return []
    groups = np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)
    lines = [float(g.mean()) for g in groups]
    staves: list[list[float]] = []
    i = 0
    while i + 5 <= len(lines):
        five = lines[i : i + 5]
        gaps = np.diff(five)
        if gaps.min() > 2 and gaps.max() <= 1.3 * gaps.min() + 1:
            staves.append(five)
            i += 5
        else:
            i += 1
    return staves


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


def measure_staff_space(cov: np.ndarray) -> float | None:
    """Staff space from the found staves (sub-pixel), else the run-length estimate.

    On a small screenshot the space is only 8-10 px, so the whole-pixel
    run-length estimate can be 10% off; averaging line positions is not.
    """
    merged = np.where(merge_split_lines(cov) > UPSCALE_COVERAGE_THRESHOLD, 0, 255)
    staves = find_staves(merged.astype(np.uint8))
    if staves:
        return float(np.mean([(s[-1] - s[0]) / 4 for s in staves]))
    return estimate_staff_space(coverage_to_gray(cov))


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
    cov = ink_coverage(gray)
    gray = coverage_to_gray(cov)  # white paper, black ink, whatever the theme
    space = measure_staff_space(cov)
    if space is not None:
        scale = TARGET_STAFF_SPACE / space
    elif gray.shape[1] < MIN_WIDTH:
        scale = MIN_WIDTH / gray.shape[1]
    else:
        scale = 1.0
    if scale > 1.2:
        # Low-res input: keep sub-pixel lines (see module docstring).
        cov = cv2.resize(merge_split_lines(cov), None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_LINEAR)
        binary = np.where(cov > UPSCALE_COVERAGE_THRESHOLD, 0, 255).astype(np.uint8)
    else:
        if abs(scale - 1.0) > 0.03:
            interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interp)
        binary = binarize(gray)
    return place_on_page(crop_to_content(deskew(binary)))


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
    if not find_staves(page):
        print("Warning: no complete 5-line staff found after cleaning; OMR will probably "
              "fail. Try a sharper or larger image of one system (zoom in before taking "
              "the screenshot, or export a PDF).")
    out = out_dir / f"{path.stem}_clean.png"
    ok, buf = cv2.imencode(".png", page)
    if not ok:
        raise PreprocessError(f"Failed to encode {out}")
    buf.tofile(str(out))
    return [out]
