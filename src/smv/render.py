"""Render a Song as falling notes over an 88-key keyboard (pygame, headless).

Layout (height H, keyboard height K = H * theme.keyboard_height):
  y in [0, H-K)   note lane; a note reaches the keys (y = H-K) at its start
                  time and falls at (H-K) / theme.lookahead px per second.
  y in [H-K, H)   keyboard; keys light up in the hand colour while held.
"""

from __future__ import annotations

import bisect
import math
import os
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # no window needed
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from .convert import Note, Song  # noqa: E402
from .keyboard import key_geometry, draw_keyboard  # noqa: E402
from .theme import DEFAULT_THEME, Theme  # noqa: E402

DEFAULT_SIZE = (1920, 1080)
DEFAULT_FPS = 60
TAIL = 1.0  # seconds rendered after the last note ends


class FrameRenderer:
    """Draws the frame for any time t. Static layers are drawn once."""

    def __init__(self, song: Song, theme: Theme = DEFAULT_THEME, size: tuple[int, int] = DEFAULT_SIZE):
        self.song, self.theme = song, theme
        self.w, self.h = size
        self.kb_h = max(20, round(self.h * theme.keyboard_height))
        self.kb_top = self.h - self.kb_h
        self.pps = self.kb_top / theme.lookahead  # pixels per second of fall
        self.keys = key_geometry(self.w)

        # Notes sorted by start; with the longest duration this bounds the
        # search window so each frame touches only notes near t.
        self.notes: list[Note] = sorted(song.notes, key=lambda n: (n.start, n.pitch))
        self.starts = [n.start for n in self.notes]
        self.max_dur = max((n.duration for n in self.notes), default=0.0)

        self.surface = pygame.Surface(size)
        self.background = self._make_background()

    def _make_background(self) -> pygame.Surface:
        bg = pygame.Surface((self.w, self.h))
        bg.fill(self.theme.background)
        for p, k in self.keys.items():
            if p % 12 == 0:  # C
                pygame.draw.line(bg, self.theme.guide_line, (k.x, 0), (k.x, self.kb_top))
        return bg

    def window(self, t: float) -> list[Note]:
        """Notes visible at time t: start < t + lookahead and end > t."""
        lo = bisect.bisect_left(self.starts, t - self.max_dur)
        hi = bisect.bisect_left(self.starts, t + self.theme.lookahead)
        return [n for n in self.notes[lo:hi] if n.end > t]

    def note_rect(self, n: Note, t: float) -> pygame.Rect | None:
        """Screen rect of a note at time t, clipped to the note lane."""
        k = self.keys[n.pitch]
        bottom = self.kb_top - (n.start - t) * self.pps
        top = self.kb_top - (n.end - t) * self.pps
        top, bottom = max(0.0, top), min(float(self.kb_top), bottom)
        if bottom - top < 1:
            return None
        pad = 1 if k.is_black else 2
        return pygame.Rect(k.x + pad, round(top), max(1, k.width - 2 * pad), round(bottom) - round(top))

    def draw(self, t: float) -> pygame.Surface:
        """Draw time t onto this renderer's own surface and return it."""
        return self.draw_on(self.surface, t)

    def draw_on(self, s: pygame.Surface, t: float) -> pygame.Surface:
        """Draw time t onto `s` (must be this renderer's size). Used by the
        offline video (own surface) and the live player (window surface)."""
        if s.get_size() != (self.w, self.h):
            raise ValueError(f"surface is {s.get_size()}, renderer is {(self.w, self.h)}")
        th = self.theme
        s.blit(self.background, (0, 0))
        visible = self.window(t)
        pressed = {}
        # white-key notes first so black-key notes sit on top
        for n in sorted(visible, key=lambda n: self.keys[n.pitch].is_black):
            if n.start <= t < n.end:
                pressed[n.pitch] = th.note_color(n.hand)
            r = self.note_rect(n, t)
            if r is None:
                continue
            rad = min(th.note_radius, r.h // 2, r.w // 2)
            pygame.draw.rect(s, th.note_color(n.hand), r, border_radius=rad)
            if th.note_border and r.h > 2 * th.note_border:
                pygame.draw.rect(s, th.border_color(n.hand), r, th.note_border, border_radius=rad)
        draw_keyboard(s, self.keys, self.kb_top, self.kb_h, th, pressed)
        return s

    def frame(self, t: float) -> np.ndarray:
        """RGB frame at time t as a (H, W, 3) uint8 array."""
        self.draw(t)
        buf = pygame.image.tobytes(self.surface, "RGB")
        return np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)


_cache: list[FrameRenderer] = []


def draw_frame(song: Song, t: float, surface: pygame.Surface,
               theme: Theme = DEFAULT_THEME) -> pygame.Surface:
    """Draw the falling-notes frame for song time t onto `surface`.

    One entry point for both the offline renderer and the live player. The
    FrameRenderer (static layers, sorted notes) is cached for the last
    song/size/theme, so calling this every frame is cheap.
    """
    size = surface.get_size()
    r = _cache[0] if _cache else None
    if r is None or r.song is not song or (r.w, r.h) != size or r.theme is not theme:
        r = FrameRenderer(song, theme, size)
        _cache[:] = [r]
    return r.draw_on(surface, t)


def frame_count(song: Song, fps: int, start: float = 0.0, end: float | None = None) -> int:
    end = song.duration + TAIL if end is None else end
    return max(0, math.ceil((end - start) * fps))


def render_frames(song: Song, theme: Theme = DEFAULT_THEME, fps: int = DEFAULT_FPS,
                  size: tuple[int, int] = DEFAULT_SIZE, start: float = 0.0,
                  end: float | None = None) -> Iterator[np.ndarray]:
    """Yield RGB frames (H, W, 3) from `start` to `end` seconds (default: song end + 1 s).

    Frame i shows time start + i / fps. Each array is only valid until the
    next one is requested; copy it if you keep it.
    """
    r = FrameRenderer(song, theme, size)
    for i in range(frame_count(song, fps, start, end)):
        yield r.frame(start + i / fps)


def save_preview_pngs(song: Song, out_dir: str | Path, stem: str, count: int = 4,
                      theme: Theme = DEFAULT_THEME, size: tuple[int, int] = DEFAULT_SIZE) -> list[Path]:
    """Write `count` still frames spread across the song. Returns their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = FrameRenderer(song, theme, size)
    times = [song.duration * (i + 1) / (count + 1) for i in range(count)]
    paths = []
    for i, t in enumerate(times, start=1):
        r.draw(t)
        p = out_dir / f"{stem}_preview_{i:02d}.png"
        pygame.image.save(r.surface, str(p))
        paths.append(p)
    return paths
