"""88-key piano geometry and drawing."""

from __future__ import annotations

from dataclasses import dataclass

from .theme import RGB, Theme

LOWEST, HIGHEST = 21, 108  # A0 .. C8
N_WHITE = 52
BLACK_PCS = {1, 3, 6, 8, 10}  # pitch classes of black keys (C#, D#, F#, G#, A#)
BLACK_WIDTH = 0.58  # fraction of a white key


def is_black(pitch: int) -> bool:
    return pitch % 12 in BLACK_PCS


@dataclass(frozen=True)
class Key:
    pitch: int
    x: int  # left edge, px
    width: int  # px
    is_black: bool

    @property
    def center(self) -> float:
        return self.x + self.width / 2


def key_geometry(width: int) -> dict[int, Key]:
    """Keys 21..108 laid out across `width` px. White keys tile the width
    exactly (edges rounded from i * width / 52); a black key is centred on
    the boundary between its two white neighbours."""
    ww = width / N_WHITE
    bw = max(1, round(ww * BLACK_WIDTH))
    keys: dict[int, Key] = {}
    white_i = 0
    for p in range(LOWEST, HIGHEST + 1):
        if is_black(p):
            boundary = round(white_i * width / N_WHITE)
            keys[p] = Key(p, boundary - bw // 2, bw, True)
        else:
            x0 = round(white_i * width / N_WHITE)
            x1 = round((white_i + 1) * width / N_WHITE)
            keys[p] = Key(p, x0, x1 - x0, False)
            white_i += 1
    return keys


def draw_keyboard(surface, keys: dict[int, Key], top: int, height: int, theme: Theme,
                  pressed: dict[int, RGB] | None = None) -> None:
    """Draw the keyboard; `pressed` maps pitch -> highlight colour."""
    import pygame

    pressed = pressed or {}
    bh = round(height * theme.black_key_height)
    for k in keys.values():
        if not k.is_black:
            rect = pygame.Rect(k.x, top, k.width, height)
            pygame.draw.rect(surface, pressed.get(k.pitch, theme.white_key), rect)
            pygame.draw.line(surface, theme.white_key_edge, (k.x, top), (k.x, top + height - 1))
    for k in keys.values():
        if k.is_black:
            rect = pygame.Rect(k.x, top, k.width, bh)
            pygame.draw.rect(surface, pressed.get(k.pitch, theme.black_key), rect,
                             border_bottom_left_radius=3, border_bottom_right_radius=3)
    line = theme.keyboard_top_line_px
    if line:
        pygame.draw.rect(surface, theme.keyboard_top_line, (0, top - line, surface.get_width(), line))
