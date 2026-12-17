import json
import shutil
import subprocess
import wave

import numpy as np
import pytest
from conftest import DATA

from smv import audio, cli
from smv.encode import EncodeError, encode_video

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffmpeg/ffprobe not installed")


def _silent_wav(path, seconds=1.0, rate=44100):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0" * int(seconds * rate) * 4)
    return path


def _probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"]


@needs_ffmpeg
def test_encode_blank_second_with_audio(tmp_path):
    size, fps = (1920, 1080), 60
    frames = (np.zeros((1080, 1920, 3), np.uint8) for _ in range(fps))
    mp4 = encode_video(frames, tmp_path / "b.mp4", size, fps, wav=_silent_wav(tmp_path / "s.wav"),
                       audio_delay=0.5, preset="ultrafast", progress=False)
    streams = _probe(mp4)
    v = next(s for s in streams if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (1920, 1080)
    assert v["r_frame_rate"] == "60/1" and v["pix_fmt"] == "yuv420p" and v["codec_name"] == "h264"
    assert int(v["nb_frames"]) == 60
    assert any(s["codec_type"] == "audio" for s in streams)


@needs_ffmpeg
def test_encode_rejects_wrong_frame_size(tmp_path):
    frames = [np.zeros((10, 10, 3), np.uint8)]
    with pytest.raises(EncodeError, match="shape"):
        encode_video(frames, tmp_path / "x.mp4", (1920, 1080), 60, progress=False)


def test_missing_soundfont_message(tmp_path, monkeypatch):
    monkeypatch.delenv(audio.SOUNDFONT_ENV, raising=False)
    monkeypatch.setattr(audio.bundle, "bundle_dir", lambda: None)
    monkeypatch.setattr(audio, "find_fluidsynth", lambda: "/usr/bin/fluidsynth")
    with pytest.raises(audio.AudioError, match="--soundfont"):
        audio.check_audio_tools(tmp_path / "nope.sf2")


def test_missing_fluidsynth_message(monkeypatch):
    monkeypatch.delenv(audio.FLUIDSYNTH_ENV, raising=False)
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    monkeypatch.setattr(audio.bundle, "bundle_dir", lambda: None)
    with pytest.raises(audio.AudioError, match="fluidsynth not found"):
        audio.check_audio_tools(None)


def test_cli_checks_tools_before_omr(tmp_path, monkeypatch):
    monkeypatch.delenv(audio.SOUNDFONT_ENV, raising=False)
    ran = []
    monkeypatch.setattr(cli, "_run_omr_stage", lambda *a: ran.append(1))
    assert cli.main(["page.png", "--out", str(tmp_path), "--soundfont", str(tmp_path / "x.sf2")]) == 1
    assert ran == []


def _soundfont():
    sf = audio.find_soundfont()
    for cand in ("/usr/share/sounds/sf2/FluidR3_GM.sf2",):
        sf = sf or audio.find_soundfont(cand)
    return sf


@pytest.mark.slow
@needs_ffmpeg
@pytest.mark.skipif(not audio.find_fluidsynth(), reason="fluidsynth not installed")
def test_cli_end_to_end_mp4(tmp_path):
    sf = _soundfont()
    if sf is None:
        pytest.skip("no SoundFont (set SMV_SOUNDFONT)")
    rc = cli.main(["--from-xml", str(DATA / "two_hands.musicxml"), "--out", str(tmp_path),
                   "--soundfont", str(sf), "--preset", "ultrafast"])
    assert rc == 0
    streams = _probe(tmp_path / "two_hands.mp4")
    v = next(s for s in streams if s["codec_type"] == "video")
    a = next(s for s in streams if s["codec_type"] == "audio")
    # 2 s lead-in + 4 s song + >= 1 s tail
    assert float(v["duration"]) >= 7.0 and float(a["duration"]) >= 6.0
