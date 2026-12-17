import zipfile

import pytest
from conftest import SAMPLE

from smv import omr
from smv.cli import main


def test_bad_engine(tmp_path):
    with pytest.raises(ValueError):
        omr.run_omr(SAMPLE, engine="nope", out_dir=tmp_path)


def test_missing_image(tmp_path):
    with pytest.raises(omr.OMRError):
        omr.run_omr(tmp_path / "x.png", out_dir=tmp_path)


def test_extract_mxl(tmp_path):
    mxl = tmp_path / "a.mxl"
    with zipfile.ZipFile(mxl, "w") as z:
        z.writestr("META-INF/container.xml",
                   '<container><rootfiles><rootfile full-path="score.xml"/></rootfiles></container>')
        z.writestr("score.xml", "<score-partwise/>")
    out = omr.extract_mxl(mxl, tmp_path / "a.musicxml")
    assert out.read_text() == "<score-partwise/>"


def test_cli_rejects_unsupported_type(tmp_path, capsys):
    assert main([str(tmp_path / "song.mid")]) == 2


def test_onnxruntime_version_ok():
    omr.check_onnxruntime()  # raises if a version that breaks Oemer is installed


@pytest.mark.slow
def test_oemer_sample_end_to_end(tmp_path):
    music21 = pytest.importorskip("music21")
    if not omr.oemer_available():
        pytest.skip("oemer not installed")
    assert main([str(SAMPLE), "--out", str(tmp_path), "--no-fallback", "--no-video"]) == 0
    xml = tmp_path / "sample.musicxml"
    score = music21.converter.parse(xml)
    notes = list(score.recurse().notes)
    assert len(notes) > 0
    # The sample (tests/data/sample.ly) has 37 notes; allow some OMR misses.
    assert len(notes) >= 30
