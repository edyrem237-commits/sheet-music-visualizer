import os

import pytest
from conftest import DATA

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from smv import cli  # noqa: E402
from smv.convert import load_song, musicxml_to_midi  # noqa: E402
from smv.player import SPEEDS, Transport, play  # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class RecAudio:
    latency = 0.01

    def __init__(self):
        self.calls = []

    def start(self, t):
        self.calls.append(("start", round(t, 6)))

    def stop(self):
        self.calls.append(("stop",))


def _tr():
    clock, audio = FakeClock(), RecAudio()
    return Transport(-2.0, 10.0, audio, now=clock), clock, audio


def test_play_runs_from_lead_in_with_audio():
    tr, clock, audio = _tr()
    tr.play()
    assert audio.calls[-1] == ("start", -2.0)
    clock.t += 3.0
    assert tr.time() == pytest.approx(1.0 - audio.latency)


def test_pause_freezes_and_resume_restarts_audio_at_same_point():
    tr, clock, audio = _tr()
    tr.play()
    clock.t += 4.0
    tr.pause()
    t = tr.time()
    clock.t += 50
    assert tr.time() == t and audio.calls[-1] == ("stop",)
    tr.play()
    assert audio.calls[-1] == ("start", round(t, 6))


def test_seek_clamps_and_resyncs_audio():
    tr, clock, audio = _tr()
    tr.play()
    clock.t += 1.0
    tr.seek(+5.0)
    assert audio.calls[-1][0] == "start"
    assert tr.time() == pytest.approx(audio.calls[-1][1] - audio.latency)
    tr.seek(-100)
    assert audio.calls[-1] == ("start", -2.0)
    tr.seek(+100)
    assert tr.time() == 10.0 and not tr.playing  # stops at the end


def test_speed_mutes_audio_and_scales_time():
    tr, clock, audio = _tr()
    tr.play()
    tr.change_speed(-1)  # 0.75x
    assert tr.speed == 0.75 and audio.calls[-1] == ("stop",)
    t = tr.time()
    clock.t += 4.0
    assert tr.time() == pytest.approx(t + 3.0)
    tr.change_speed(+1)
    assert tr.speed == 1.0 and audio.calls[-1][0] == "start"
    for _ in range(20):
        tr.change_speed(+1)
    assert tr.speed == SPEEDS[-1]


def test_play_at_end_restarts():
    tr, clock, audio = _tr()
    tr.play()
    clock.t += 100
    assert tr.time() == 10.0 and not tr.playing
    tr.play()
    assert audio.calls[-1] == ("start", -2.0)


def test_window_runs_headless(tmp_path):
    song = load_song(musicxml_to_midi(DATA / "two_hands.musicxml", tmp_path / "t.mid"))
    stats = play(song, None, size=(640, 360), max_seconds=0.5)
    assert stats.frames > 10


def test_cli_play_does_not_need_ffmpeg(tmp_path, monkeypatch):
    played = []
    monkeypatch.setattr(cli, "check_ffmpeg", lambda: (_ for _ in ()).throw(AssertionError))
    monkeypatch.setattr(cli, "_play_stage", lambda *a: played.append(a))
    assert cli.main(["--from-xml", str(DATA / "two_hands.musicxml"), "--out", str(tmp_path),
                     "--play"]) == 0
    assert played and not (tmp_path / "two_hands.mp4").exists()


class DriftingAudio(RecAudio):
    """A sound card whose clock runs 0.5% fast and reports in 11.6 ms steps."""

    def __init__(self, clock, rate=1.005, step=512 / 44100):
        super().__init__()
        self.clock, self.rate, self.step = clock, rate, step
        self.base = None

    def start(self, t):
        super().start(t)
        self.base = (t, self.clock())

    def stop(self):
        super().stop()
        self.base = None

    def position(self):
        if self.base is None:
            return None
        t0, w0 = self.base
        heard = (self.clock() - w0) * self.rate
        return t0 + (heard // self.step) * self.step - self.latency


def test_clock_follows_sound_card_over_a_minute_and_seeks():
    clock = FakeClock()
    audio = DriftingAudio(clock)
    tr = Transport(-2.0, 120.0, audio, now=clock)
    tr.play()
    errs = []
    for frame in range(int(70 * 60)):  # 70 s at 60 fps
        clock.t += 1 / 60
        if frame in (20 * 60, 40 * 60):
            tr.seek(+5 if frame == 20 * 60 else -5)
        t = tr.time()
        if frame > 60 * 60:  # after a minute
            errs.append(abs(audio.position() - t))
    # without correction a 0.5% fast card would be ~300 ms ahead after a minute
    assert max(errs) < 1 / 60  # within one video frame


def test_mixer_audio_wav_lead_in(tmp_path):
    import wave as wv

    from smv.player import MixerAudio

    p = tmp_path / "a.wav"
    with wv.open(str(p), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b"\1\0" * 2 * 44100)
    try:
        a = MixerAudio(p, lead_in=2.0)
    except Exception as e:  # no audio device even with the dummy driver
        pytest.skip(f"mixer unavailable: {e}")
    with wv.open(str(a.path)) as w:
        assert w.getnframes() == 3 * 44100  # 2 s silence + 1 s sound
    a.start(-1.0)
    a.close()
    assert not a.path.exists()
