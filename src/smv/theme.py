"""Colours and sizes for the falling-notes renderer."""

from __future__ import annotations

from dataclasses import dataclass, field

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Theme:
    background: RGB = (24, 26, 31)
    guide_line: RGB = (38, 41, 48)  # faint vertical line at every C
    hand_colors: dict[str, RGB] = field(default_factory=lambda: {
        "R": (94, 201, 112),  # green
        "L": (74, 144, 226),  # blue
        "?": (186, 132, 222),  # purple
    })
    note_border_darken: float = 0.55  # border colour = note colour * this
    note_radius: int = 6
    note_border: int = 2
    lookahead: float = 3.0  # seconds a note takes to fall from top to keys
    keyboard_height: float = 0.16  # fraction of frame height
    white_key: RGB = (245, 245, 245)
    white_key_edge: RGB = (150, 150, 150)
    black_key: RGB = (20, 20, 20)
    black_key_height: float = 0.62  # fraction of white key height
    keyboard_top_line: RGB = (170, 30, 40)  # felt strip above the keys
    keyboard_top_line_px: int = 6

    def note_color(self, hand: str) -> RGB:
        return self.hand_colors.get(hand, self.hand_colors["?"])

    def border_color(self, hand: str) -> RGB:
        r, g, b = self.note_color(hand)
        k = self.note_border_darken
        return (int(r * k), int(g * k), int(b * k))


DEFAULT_THEME = Theme()
