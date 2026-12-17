import os
import sys

from smv import audio, bundle, encode


def _fake_bundle(tmp_path, monkeypatch):
    exe = tmp_path / "fluidsynth" / "bin" / f"fluidsynth{bundle.EXE}"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    sf = tmp_path / "soundfonts" / "piano.sf2"
    sf.parent.mkdir()
    sf.write_bytes(b"RIFF")
    monkeypatch.setattr(bundle, "bundle_dir", lambda: tmp_path)
    for var in (audio.SOUNDFONT_ENV, audio.FLUIDSYNTH_ENV):
        monkeypatch.delenv(var, raising=False)
    return exe, sf


def test_bundled_tools_are_found(tmp_path, monkeypatch):
    exe, sf = _fake_bundle(tmp_path, monkeypatch)
    assert audio.find_fluidsynth() == str(exe)
    assert audio.find_soundfont() == sf


def test_env_and_flag_override_bundle(tmp_path, monkeypatch):
    _fake_bundle(tmp_path, monkeypatch)
    other = tmp_path / "other.sf2"
    other.write_bytes(b"RIFF")
    assert audio.find_soundfont(other) == other
    monkeypatch.setenv(audio.SOUNDFONT_ENV, str(other))
    assert audio.find_soundfont() == other
    fs = tmp_path / "my-fluidsynth"
    fs.write_text("")
    monkeypatch.setenv(audio.FLUIDSYNTH_ENV, str(fs))
    assert audio.find_fluidsynth() == str(fs)


def test_explicit_missing_soundfont_does_not_fall_back(tmp_path, monkeypatch):
    _fake_bundle(tmp_path, monkeypatch)
    assert audio.find_soundfont(tmp_path / "missing.sf2") is None


def test_no_bundle_dir(monkeypatch):
    monkeypatch.setattr(bundle, "bundle_dir", lambda: None)
    assert bundle.bundled_fluidsynth() is None and bundle.bundled_soundfont() is None


def test_ffmpeg_bundled_and_override(tmp_path, monkeypatch):
    monkeypatch.delenv(encode.FFMPEG_ENV, raising=False)
    bundled = encode.bundled_ffmpeg()
    assert bundled and os.path.exists(bundled)  # imageio-ffmpeg is a dependency
    assert encode.find_ffmpeg() == bundled
    mine = tmp_path / "ffmpeg"
    mine.write_text("")
    monkeypatch.setenv(encode.FFMPEG_ENV, str(mine))
    assert encode.find_ffmpeg() == str(mine)


def test_frozen_bundle_dir(tmp_path, monkeypatch):
    (tmp_path / "tools").mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert bundle.bundle_dir() == tmp_path / "tools"
