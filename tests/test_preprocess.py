from pathlib import Path

import cv2
import pymupdf as fitz
import numpy as np
import pytest
from conftest import SAMPLE

from smv import preprocess as pp


def _read(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert img is not None
    return img


def _make_pdf(png: Path, pdf: Path, dpi: int = 300) -> None:
    img = _read(png)
    h, w = img.shape[:2]
    doc = fitz.open()
    page = doc.new_page(width=w * 72 / dpi, height=h * 72 / dpi)
    page.insert_image(page.rect, filename=str(png))
    doc.save(pdf)
    doc.close()


def test_sample_staff_space():
    gray = pp.load_image(SAMPLE)
    assert pp.estimate_staff_space(gray) == pytest.approx(21, abs=1)


def test_png_output_is_clean_page(tmp_path):
    (out,) = pp.preprocess(SAMPLE, tmp_path)
    img = _read(out)
    assert out.suffix == ".png" and img.ndim == 2 and img.dtype == np.uint8
    assert set(np.unique(img)) <= {0, 255}  # binarized
    h, w = img.shape
    assert w >= pp.A4_W and h / w == pytest.approx(pp.A4_H / pp.A4_W, rel=0.02)
    assert pp.estimate_staff_space(img) == pytest.approx(pp.TARGET_STAFF_SPACE, abs=1)


def test_small_screenshot_is_upscaled(tmp_path):
    gray = pp.load_image(SAMPLE)
    small = cv2.resize(gray, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    shot = tmp_path / "shot.png"
    cv2.imwrite(str(shot), cv2.cvtColor(small, cv2.COLOR_GRAY2BGR))  # colour, like a screenshot
    (out,) = pp.preprocess(shot, tmp_path)
    img = _read(out)
    assert img.shape[1] >= pp.A4_W
    assert pp.estimate_staff_space(img) == pytest.approx(pp.TARGET_STAFF_SPACE, abs=1.5)


def test_transparent_png_becomes_white(tmp_path):
    rgba = np.zeros((300, 400, 4), np.uint8)  # fully transparent black
    rgba[100:110, 50:350, 3] = 255  # one opaque black bar
    p = tmp_path / "t.png"
    cv2.imwrite(str(p), rgba)
    gray = pp.load_image(p)
    assert gray[0, 0] == 255 and gray[105, 200] == 0


def test_pdf_rendered_at_300_dpi(tmp_path):
    pdf = tmp_path / "sample.pdf"
    _make_pdf(SAMPLE, pdf, dpi=300)
    src = _read(SAMPLE)
    gray = pp.load_pdf_page(pdf)
    assert gray.shape[1] == pytest.approx(src.shape[1], abs=2)  # 300 dpi round-trip
    (out,) = pp.preprocess(pdf, tmp_path)
    assert out.name == "sample_clean.png"
    assert pp.estimate_staff_space(_read(out)) == pytest.approx(pp.TARGET_STAFF_SPACE, abs=1)


def test_deskew_straightens_rotation():
    gray = pp.binarize(pp.load_image(SAMPLE))
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 2.0, 1.0)
    tilted = cv2.warpAffine(gray, m, (w, h), borderValue=255)
    assert abs(pp.estimate_skew(tilted)) == pytest.approx(2.0, abs=0.3)
    assert abs(pp.estimate_skew(pp.deskew(tilted))) < 0.3


def test_errors(tmp_path):
    with pytest.raises(pp.PreprocessError):
        pp.preprocess(tmp_path / "missing.png")
    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.full((200, 200), 255, np.uint8))
    with pytest.raises(pp.PreprocessError):
        pp.preprocess(blank, tmp_path)


def _fake_screenshot(bg: int = 225, ink: int = 0, space: float = 8.7) -> np.ndarray:
    """A small, wide screenshot of a grand staff like a notation app's export.

    Staff lines are about half a pixel thick at fractional y positions, so
    anti-aliasing spreads each over one or two rows of partial grey, as in
    a real screenshot. Two staves, a bar line and a few filled noteheads.
    """
    h, w = 213, 1093
    cov = np.zeros((h, w), np.float32)

    def hline(y: float, x0: int, x1: int, thick: float = 0.5) -> None:
        top, bot = y - thick / 2, y + thick / 2
        for row in range(int(np.floor(top)), int(np.ceil(bot))):
            c = max(0.0, min(bot, row + 1) - max(top, row))
            cov[row, x0:x1] = np.maximum(cov[row, x0:x1], c)

    for top in (55.3, 146.6):
        for i in range(5):
            hline(top + i * space, 40, 1080)
        for k, x in enumerate(range(120, 1000, 70)):  # noteheads on lines/spaces
            y = int(top + (k % 9) * space / 2)
            cv2.ellipse(cov, (x, y), (5, 4), -20, 0, 360, 1.0, -1, cv2.LINE_AA)
    cov[55:184, 40] = 1.0  # system bar line
    cov[55:184, 560] = 0.45  # thin bar line, split over two columns
    cov[55:184, 561] = 0.45
    return np.round(bg + (ink - bg) * cov).astype(np.uint8)


@pytest.mark.parametrize("theme", ["grey", "dark"])
def test_thin_lines_in_small_screenshot_survive(tmp_path, theme):
    gray = _fake_screenshot() if theme == "grey" else _fake_screenshot(bg=30, ink=235)
    shot = tmp_path / "shot.png"
    cv2.imwrite(str(shot), cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA))
    assert pp.measure_staff_space(pp.ink_coverage(gray)) == pytest.approx(8.7, abs=0.3)
    (out,) = pp.preprocess(shot, tmp_path)
    img = _read(out)
    staves = pp.find_staves(img)
    assert len(staves) == 2  # all 10 lines kept
    spaces = [(s[-1] - s[0]) / 4 for s in staves]
    assert spaces == pytest.approx([pp.TARGET_STAFF_SPACE] * 2, abs=1)
    assert img[0, 0] == 255  # white paper whatever the theme


def test_plain_threshold_would_lose_lines():
    """Guards the reason for merge_split_lines: without it lines vanish."""
    gray = _fake_screenshot()
    cov = pp.ink_coverage(gray)
    up = cv2.resize(cov, None, fx=2.4, fy=2.4, interpolation=cv2.INTER_LINEAR)
    plain = np.where(up > pp.UPSCALE_COVERAGE_THRESHOLD, 0, 255).astype(np.uint8)
    assert len(pp.find_staves(plain)) < 2


def test_find_staves_on_sample():
    img = pp.normalize(pp.load_image(SAMPLE))
    assert len(pp.find_staves(img)) == 2


def test_warns_when_no_staff(tmp_path, capsys):
    p = tmp_path / "text.png"
    img = np.full((200, 600), 255, np.uint8)
    cv2.putText(img, "no music here", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
    cv2.imwrite(str(p), img)
    pp.preprocess(p, tmp_path)
    assert "no complete 5-line staff" in capsys.readouterr().out
