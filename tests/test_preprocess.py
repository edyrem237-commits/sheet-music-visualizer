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
