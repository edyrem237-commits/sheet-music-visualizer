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


def test_frozen_bare_run_shows_help_and_waits(monkeypatch, capsys):
    import sys

    from smv import cli

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    waited = []
    assert cli.main([], input_fn=lambda msg: waited.append(msg)) == 0
    out = capsys.readouterr().out
    assert "command-line tool" in out and "usage:" in out and waited


USER_TRACEBACK = """\
Extracting stafflines
numpy\\core\\fromnumeric.py:3504: RuntimeWarning: Mean of empty slice.
Traceback (most recent call last):
  File "oemer\\staffline_extraction.py", line 520, in align_staffs
ValueError: max() arg is an empty sequence
[PYI-8288:ERROR] Failed to execute script 'run' due to unhandled exception!
"""


def test_explain_staffline_failure(tmp_path):
    msg = omr.explain_oemer_failure(tmp_path / "a.png", 1, USER_TRACEBACK, tmp_path / "a.log")
    assert "could not find the staff lines" in msg
    assert "Traceback" not in msg and "zoom in" in msg and "a.log" in msg


def test_explain_unknown_failure_shows_last_line(tmp_path):
    msg = omr.explain_oemer_failure(tmp_path / "a.png", 1, "boom\nKeyError: 'x'\n", None)
    assert "KeyError: 'x'" in msg and "Traceback" not in msg


def test_oemer_crash_gives_clear_error_and_log(tmp_path, monkeypatch, capsys):
    import sys

    from conftest import SAMPLE as png

    fake = tmp_path / "fake_oemer.py"
    fake.write_text(f"import sys\nsys.stderr.write({USER_TRACEBACK!r})\nsys.exit(1)\n")
    monkeypatch.setattr(omr, "check_onnxruntime", lambda: None)
    monkeypatch.setattr(omr, "ensure_oemer_checkpoints", lambda: None)
    monkeypatch.setattr(omr, "oemer_command", lambda: [sys.executable, str(fake)])
    monkeypatch.setattr(omr, "audiveris_path", lambda: None)
    with pytest.raises(omr.OMRError) as e:
        omr.run_omr(png, out_dir=tmp_path)
    assert "could not find the staff lines" in str(e.value)
    log = tmp_path / "sample_oemer.log"
    assert "align_staffs" in log.read_text(encoding="utf-8")

    from smv import cli

    monkeypatch.setattr(cli, "_check_video_tools", lambda args: None)
    assert cli.main([str(png), "--out", str(tmp_path / "o"), "--no-video"]) == 1
    err = capsys.readouterr().err
    assert "could not find the staff lines" in err and "Traceback" not in err
