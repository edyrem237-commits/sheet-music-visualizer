import os
import sys
from pathlib import Path

import pytest

from conftest import DATA

from smv import cli, gui


def test_options_to_args_image(tmp_path):
    img = tmp_path / "song.png"
    img.write_bytes(b"x")
    o = gui.Options(input=str(img), output="both", review=False, fps=30, quick=True)
    assert o.problem() is None
    assert o.to_args() == [str(img), "--out", str(tmp_path / "out"), "--fps", "30",
                           "--engine", "oemer", "--no-review", "--play-after",
                           "--preset", "veryfast"]
    # The CLI accepts exactly what the window builds.
    args = cli.build_parser().parse_args(o.to_args())
    assert args.no_review and args.play_after and args.fps == 30


def test_options_to_args_musicxml_skips_omr_flags(tmp_path):
    o = gui.Options(input=str(DATA / "two_hands.musicxml"), out_dir=str(tmp_path),
                    output="play")
    args = o.to_args()
    assert args[:2] == ["--from-xml", str(DATA / "two_hands.musicxml")]
    assert "--engine" not in args and "--no-review" not in args and "--play" in args


def test_options_problems(tmp_path):
    assert "Choose" in gui.Options().problem()
    assert "not found" in gui.Options(input=str(tmp_path / "nope.png")).problem()
    txt = tmp_path / "a.txt"
    txt.write_text("x")
    assert "Unsupported" in gui.Options(input=str(txt)).problem()


def test_frozen_double_click_opens_window(monkeypatch):
    opened = []
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(gui, "owns_console", lambda: True)
    monkeypatch.setattr(gui, "run_gui", lambda initial=None: opened.append(initial) or 0)
    assert cli.main([]) == 0
    assert cli.main([str(DATA / "sample.png")]) == 0  # file dropped on the exe
    assert opened == [None, str(DATA / "sample.png")]


def test_frozen_terminal_args_stay_cli(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(gui, "owns_console", lambda: False)
    assert not cli._opens_window([str(DATA / "sample.png")])
    monkeypatch.setenv(gui.GUI_CHILD_ENV, "1")
    monkeypatch.setattr(gui, "owns_console", lambda: True)
    assert not cli._opens_window([])


def test_job_runs_cli_and_review_waits_for_continue(tmp_path):
    """Real child process: the CLI turns MusicXML into MIDI; output reaches the queue."""
    import queue

    events = queue.Queue()
    job = gui.Job(["--from-xml", str(DATA / "two_hands.musicxml"), "--out", str(tmp_path),
                   "--no-video"], events)
    lines, rc = [], None
    while rc is None:
        kind, value = events.get(timeout=120)
        if kind == "line":
            lines.append(value)
        else:
            rc = value
    assert rc == 0, lines
    assert any(gui._WROTE.match(l) for l in lines)
    assert (tmp_path / "two_hands.mid").exists()


def test_review_in_gui_child_prints_marker_and_reads_stdin(tmp_path, monkeypatch, capsys):
    import io

    monkeypatch.setenv(gui.GUI_CHILD_ENV, "1")
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))
    xml = tmp_path / "a.musicxml"
    xml.write_text("x")
    cli.review(xml, None)
    out = capsys.readouterr().out
    assert gui.REVIEW_MARKER + str(xml.resolve()) in out
    assert sys.stdin.read() == ""  # the Continue line was consumed


@pytest.mark.skipif(sys.platform != "win32" and not os.environ.get("DISPLAY"),
                    reason="needs a display")
def test_window_builds_and_handles_output_lines(tmp_path):
    import tkinter as tk

    root = tk.Tk()
    try:
        app = gui.App(root, str(DATA / "sample.png"))
        assert app.v_out.get() == str(DATA / "out")
        app._on_line(gui.REVIEW_MARKER + str(tmp_path / "x.musicxml"))
        assert str(app.b_continue.cget("state")) == "normal"
        app._on_line("Encoding video  42% (3 s)")
        assert int(app.progress.cget("value")) == 42
        app._on_line(f"Wrote {tmp_path / 'x.mp4'}  (total 9 s)")
        assert app.outputs["mp4"] == tmp_path / "x.mp4"
        assert str(app.b_video.cget("state")) == "normal"
        app._on_exit(0)
        assert str(app.b_start.cget("state")) == "normal"
    finally:
        root.destroy()
