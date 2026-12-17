import time

import numpy as np
import pytest
from conftest import DATA

from smv.convert import Note, Song, load_song, musicxml_to_midi
from smv.keyboard import N_WHITE, is_black, key_geometry
from smv.render import FrameRenderer, frame_count, render_frames, save_preview_pngs
from smv.theme import Theme

W, H = 1920, 1080


def test_key_geometry_counts_and_overlap():
    keys = key_geometry(W)
    assert len(keys) == 88 and min(keys) == 21 and max(keys) == 108
    whites = sorted((k for k in keys.values() if not k.is_black), key=lambda k: k.x)
    blacks = sorted((k for k in keys.values() if k.is_black), key=lambda k: k.x)
    assert len(whites) == N_WHITE == 52 and len(blacks) == 36
    # white keys tile the width exactly, no gaps or overlaps
    assert whites[0].x == 0 and whites[-1].x + whites[-1].width == W
    for a, b in zip(whites, whites[1:]):
        assert a.x + a.width == b.x
    for a, b in zip(blacks, blacks[1:]):
        assert a.x + a.width <= b.x
    # pitch order matches x order
    xs = [keys[p].center for p in range(21, 109)]
    assert xs == sorted(xs)
    assert is_black(61) and not is_black(60)


def test_middle_c_position():
    keys = key_geometry(W)
    c4 = keys[60]  # 24th white key (A0 B0 + 3 octaves of 7 = 23 before it)
    assert c4.x == round(23 * W / 52)


def _song(*notes):
    return Song(notes=list(notes), tempo_bpm=120, duration=max(n.end for n in notes))


def test_frame_shape_and_dtype():
    song = _song(Note(60, 0.5, 1.0, 80, "R"))
    frames = list(render_frames(song, fps=10, size=(W, H), end=0.3))
    assert len(frames) == 3
    assert frames[0].shape == (1080, 1920, 3) and frames[0].dtype == np.uint8
    assert frame_count(song, 60) == 60 * 2  # 1.0 s + 1 s tail


@pytest.mark.parametrize("pitch", [21, 60, 61, 108])
def test_note_lands_on_its_key(pitch):
    theme = Theme()
    song = _song(Note(pitch, 2.0, 2.5, 80, "R"))
    r = FrameRenderer(song, theme, (W, H))
    key = r.keys[pitch]
    color = np.array(theme.note_color("R"))
    # halfway through its fall, the note is mid-lane above its own key
    img = r.frame(2.0 - theme.lookahead / 2)
    y = round(r.kb_top - (theme.lookahead / 2) * r.pps) - 5  # just above its bottom edge
    row = img[y]
    xs = np.where((row == color).all(axis=1))[0]
    assert len(xs) > 0
    assert key.x <= xs.min() and xs.max() < key.x + key.width
    # at its start time the key is lit in the hand colour
    img = r.frame(2.1)
    ky = r.kb_top + r.kb_h - 5 if not key.is_black else r.kb_top + 10
    assert (img[ky, round(key.center)] == color).all()
    # after it ends, nothing in the hand colour remains
    img = r.frame(2.6)
    assert not (img == color).all(axis=2).any()


def test_window_uses_bisect_bounds():
    notes = [Note(60 + (i % 12), i * 0.5, i * 0.5 + 0.4, 80, "R") for i in range(1000)]
    r = FrameRenderer(_song(*notes), Theme(lookahead=2.0), (640, 360))
    vis = r.window(100.0)
    assert vis and all(n.end > 100.0 and n.start < 102.0 for n in vis)
    assert len(vis) == len([n for n in notes if n.end > 100.0 and n.start < 102.0])


def test_preview_pngs(tmp_path):
    song = load_song(musicxml_to_midi(DATA / "two_hands.musicxml", tmp_path / "t.mid"))
    paths = save_preview_pngs(song, tmp_path, "t", count=3, size=(640, 360))
    assert [p.name for p in paths] == ["t_preview_01.png", "t_preview_02.png", "t_preview_03.png"]
    assert all(p.stat().st_size > 0 for p in paths)


@pytest.mark.slow
def test_render_speed_10s_1080p60(tmp_path):
    song = load_song(musicxml_to_midi(DATA / "two_hands.musicxml", tmp_path / "t.mid"))
    # loop the 4 s fixture to fill 10 s
    notes = [Note(n.pitch, n.start + k * 4, n.end + k * 4, n.velocity, n.hand)
             for k in range(3) for n in song.notes]
    long = Song(notes, 120, 12.0)
    t0 = time.perf_counter()
    n = sum(1 for _ in render_frames(long, fps=60, size=(W, H), end=10.0))
    assert n == 600
    assert time.perf_counter() - t0 < 30


def test_draw_frame_matches_phase3_golden(tmp_path):
    """Regression: draw_frame must reproduce the Phase 3 frame pixel for pixel."""
    import pygame

    from smv.render import draw_frame

    song = load_song(musicxml_to_midi(DATA / "two_hands.musicxml", tmp_path / "t.mid"))
    golden = pygame.surfarray.array3d(pygame.image.load(str(DATA / "golden_frame_960x540_t1.5.png")))
    surf = pygame.Surface((960, 540))
    draw_frame(song, 1.5, surf)
    assert (pygame.surfarray.array3d(surf) == golden).all()
    # and the offline path still agrees with the live path
    offline = FrameRenderer(song, Theme(), (960, 540)).frame(1.5)
    assert (offline.transpose(1, 0, 2) == golden).all()
