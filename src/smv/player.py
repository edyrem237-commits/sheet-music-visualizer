"""Live falling-notes preview window with synced piano audio.

Controls: space pause/resume, left/right seek 5 s, up/down speed,
esc or q quit.

Timing: video time runs on time.perf_counter() (smooth), anchored when the
audio for that position starts and re-anchored on pause, seek and speed
change. While audio plays, the clock is steered toward the mixer's own
position (pygame.mixer.music.get_pos), so it cannot drift from the sound
card. Speeds other than 1x play the video only, muted, because pygame
cannot time-stretch audio.
"""

from __future__ import annotations

import os
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402

from .convert import Song  # noqa: E402
from .render import TAIL, draw_frame  # noqa: E402
from .theme import DEFAULT_THEME, Theme  # noqa: E402

SPEEDS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
SEEK_STEP = 5.0
WINDOW_SIZE = (1280, 720)
FPS = 60
MIXER_BUFFER = 512  # samples; small buffer = low, steady latency
SNAP = 0.050  # s; jump to the audio position if the video is further off
SLEW = 0.05  # fraction of a small error corrected per frame


# ------------------------------------------------------------------ audio --

class SilentAudio:
    """Audio backend that plays nothing (no WAV, or no sound device)."""

    latency = 0.0

    def start(self, t: float) -> None:
        pass

    def stop(self) -> None:
        pass


class MixerAudio:
    """Streams the WAV with pygame.mixer.music and reports the device position.

    The WAV is copied once with `lead_in` seconds of silence in front, so song
    time t is file time t + lead_in and the lead-in needs no special case.
    """

    def __init__(self, wav: str | Path, lead_in: float = 0.0):
        with wave.open(str(wav), "rb") as w:
            params = w.getparams()
            frames = w.readframes(w.getnframes())
        if params.sampwidth != 2:
            raise ValueError("expected a 16-bit WAV")
        self.lead = max(0.0, lead_in)
        pad = b"\0" * (round(self.lead * params.framerate) * params.nchannels * 2)
        fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="smv_play_")
        os.close(fd)
        self.path = Path(tmp)
        with wave.open(str(self.path), "wb") as w:
            w.setparams(params)
            w.writeframes(pad + frames)
        pygame.mixer.pre_init(params.framerate, -16, 2, MIXER_BUFFER)
        pygame.mixer.init()
        pygame.mixer.music.load(str(self.path))
        self.latency = MIXER_BUFFER / params.framerate
        self._started_at: float | None = None

    def start(self, t: float) -> None:
        pygame.mixer.music.play(start=max(0.0, t + self.lead))
        self._started_at = t

    def stop(self) -> None:
        pygame.mixer.music.stop()
        self._started_at = None

    def position(self) -> float | None:
        """Song time now heard, from the mixer's own sample count."""
        if self._started_at is None or not pygame.mixer.music.get_busy():
            return None
        ms = pygame.mixer.music.get_pos()
        if ms < 0:
            return None
        return self._started_at + ms / 1000.0 - self.latency

    def close(self) -> None:
        self.stop()
        try:
            pygame.mixer.music.unload()
        except Exception:
            pass
        self.path.unlink(missing_ok=True)


# -------------------------------------------------------------- transport --

class Transport:
    """Song clock with pause, seek and speed. Drives the audio backend."""

    def __init__(self, start: float, end: float, audio=None,
                 now: Callable[[], float] = time.perf_counter):
        self.start_t, self.end_t = start, end
        self.audio = audio or SilentAudio()
        self._now = now
        self.speed = 1.0
        self.playing = False
        self._anchor_t = start
        self._anchor_wall = now()

    @property
    def audio_on(self) -> bool:
        return self.playing and self.speed == 1.0

    def time(self) -> float:
        if not self.playing:
            return self._anchor_t
        t = self._anchor_t + (self._now() - self._anchor_wall) * self.speed
        if self.audio_on:
            t -= self.audio.latency  # sound reaches the speakers this much later
            t = self._follow_audio(t)
        if t >= self.end_t:
            self._set(self.end_t, playing=False)
            return self.end_t
        return max(self.start_t, t)

    def _follow_audio(self, t: float) -> float:
        """Steer the smooth wall clock toward the sound device's position.

        The mixer position moves in buffer-sized steps, so it is not used
        directly; small errors are slewed out, big ones (> SNAP) jump.
        """
        pos_fn = getattr(self.audio, "position", None)
        p = pos_fn() if pos_fn else None
        if p is None:
            return t
        err = p - t
        if abs(err) > SNAP:
            self._anchor_t += err
            return p
        self._anchor_t += err * SLEW
        return t + err * SLEW

    def _set(self, t: float, playing: bool | None = None) -> None:
        if playing is not None:
            self.playing = playing
        self._anchor_t = min(max(t, self.start_t), self.end_t)
        if self._anchor_t >= self.end_t:
            self.playing = False  # seeking past the end stops playback
        self._anchor_wall = self._now()
        if self.audio_on:
            self.audio.start(self._anchor_t)
            self._anchor_wall = self._now()
        else:
            self.audio.stop()

    def play(self) -> None:
        t = self.time()
        self._set(self.start_t if t >= self.end_t else t, playing=True)

    def pause(self) -> None:
        self._set(self.time(), playing=False)

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def seek(self, delta: float) -> None:
        self._set(self.time() + delta)

    def change_speed(self, step: int) -> None:
        t = self.time()
        i = min(range(len(SPEEDS)), key=lambda k: abs(SPEEDS[k] - self.speed))
        self.speed = SPEEDS[min(max(i + step, 0), len(SPEEDS) - 1)]
        self._set(t)


# ----------------------------------------------------------------- window --

@dataclass
class PlayStats:
    frames: int
    seconds: float

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0


def _fmt(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _hud(font, tr: Transport, end: float) -> pygame.Surface:
    state = "paused" if not tr.playing else ("" if tr.audio_on else "muted")
    text = f"{_fmt(tr.time())} / {_fmt(end)}   x{tr.speed:g}   {state}"
    return font.render(text.rstrip(), True, (220, 220, 220))


def play(song: Song, wav: str | Path | None = None, lead_in: float = 2.0,
         size: tuple[int, int] = WINDOW_SIZE, theme: Theme = DEFAULT_THEME,
         title: str = "Sheet music visualizer", max_seconds: float | None = None) -> PlayStats:
    """Open the preview window and play until the user quits.

    max_seconds stops automatically (used by tests and benchmarks).
    """
    pygame.display.init()
    pygame.font.init()
    audio = SilentAudio()
    if wav is not None:
        try:
            audio = MixerAudio(wav, lead_in)
        except Exception as e:  # no sound device, odd WAV, ...
            print(f"Audio unavailable ({e}); playing without sound.")
    screen = pygame.display.set_mode(size)
    pygame.display.set_caption(f"{title}  -  space: pause  arrows: seek/speed  esc: quit")
    font = pygame.font.Font(None, 30)
    end = song.duration + TAIL
    tr = Transport(-max(0.0, lead_in), end, audio)
    tr.play()
    clock = pygame.time.Clock()
    frames, t0 = 0, time.perf_counter()
    running = True
    try:
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif ev.key == pygame.K_SPACE:
                        tr.toggle()
                    elif ev.key == pygame.K_LEFT:
                        tr.seek(-SEEK_STEP)
                    elif ev.key == pygame.K_RIGHT:
                        tr.seek(SEEK_STEP)
                    elif ev.key == pygame.K_UP:
                        tr.change_speed(+1)
                    elif ev.key == pygame.K_DOWN:
                        tr.change_speed(-1)
            draw_frame(song, tr.time(), screen, theme)
            screen.blit(_hud(font, tr, end), (12, 10))
            pygame.display.flip()
            frames += 1
            clock.tick(FPS)
            if max_seconds is not None and time.perf_counter() - t0 >= max_seconds:
                running = False
    finally:
        getattr(audio, "close", audio.stop)()
        pygame.display.quit()
    return PlayStats(frames, time.perf_counter() - t0)
