import shutil

from conftest import DATA

from smv import cli

FIXTURE = DATA / "two_hands.musicxml"


def _fake_omr(tmp_path):
    def run(args, out_dir):
        dst = out_dir / "page.musicxml"
        shutil.copyfile(FIXTURE, dst)
        return dst
    return run


def test_review_pauses_then_converts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_run_omr_stage", _fake_omr(tmp_path))
    monkeypatch.setattr(cli, "find_musescore", lambda explicit=None: None)
    calls = []
    rc = cli.main(["page.png", "--out", str(tmp_path), "--no-video"], input_fn=lambda msg: calls.append(msg))
    assert rc == 0 and len(calls) == 1
    out = capsys.readouterr().out
    assert "Export > MusicXML" in out
    assert (tmp_path / "page.mid").exists()


def test_no_review_skips_pause(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_run_omr_stage", _fake_omr(tmp_path))
    calls = []
    rc = cli.main(["page.png", "--out", str(tmp_path), "--no-review", "--no-video"],
                  input_fn=lambda msg: calls.append(msg))
    assert rc == 0 and calls == []


def test_review_opens_musescore(tmp_path, monkeypatch):
    launched = []
    monkeypatch.setattr(cli.subprocess, "Popen", lambda cmd: launched.append(cmd))
    exe = tmp_path / "MuseScore4.exe"
    exe.write_text("")
    cli.review(FIXTURE, exe, input_fn=lambda msg: None)
    assert launched == [[str(exe), str(FIXTURE.resolve())]]


def test_find_musescore(tmp_path, monkeypatch):
    assert cli.find_musescore(tmp_path / "missing.exe") is None
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    for env in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
        monkeypatch.delenv(env, raising=False)
    pf = tmp_path / "pf"
    monkeypatch.setenv("ProgramFiles", str(pf))
    assert cli.find_musescore() is None
    exe = pf / "MuseScore 4" / "bin" / "MuseScore4.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    assert cli.find_musescore() == exe
