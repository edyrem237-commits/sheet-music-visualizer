import mido
import pytest
from conftest import DATA

from smv import convert as cv
from smv.cli import main

FIXTURE = DATA / "two_hands.musicxml"

# (pitch, start s, end s, hand) at 120 bpm (0.5 s per quarter)
EXPECTED = [
    (48, 0.0, 2.0, "L"),   # C3 whole
    (72, 0.0, 0.5, "R"),   # C5 quarter
    (74, 0.5, 1.0, "R"),   # D5 quarter
    (76, 1.0, 2.0, "R"),   # chord E5 + G5 half
    (79, 1.0, 2.0, "R"),
    (43, 2.0, 3.0, "L"),   # G2 half
    (77, 2.0, 2.25, "R"),  # F5 eighth
    (79, 2.25, 2.5, "R"),  # G5 eighth
    (81, 2.5, 4.0, "R"),   # A5 half tied to quarter -> one note
    (48, 3.5, 4.0, "L"),   # C3 quarter after a rest
]


@pytest.fixture
def song(tmp_path):
    mid = cv.musicxml_to_midi(FIXTURE, tmp_path / "two_hands.mid")
    return cv.load_song(mid)


def test_notes_pitches_durations_hands(song):
    got = [(n.pitch, round(n.start, 4), round(n.end, 4), n.hand) for n in song.notes]
    assert got == EXPECTED
    assert song.tempo_bpm == pytest.approx(120)
    assert song.duration == pytest.approx(4.0)


def test_midi_layout(tmp_path):
    mid = cv.musicxml_to_midi(FIXTURE, tmp_path / "x.mid")
    mf = mido.MidiFile(str(mid))
    assert mf.type == 1
    assert [t.name for t in mf.tracks] == ["Conductor", "Right Hand", "Left Hand"]
    chans = {t.name: {m.channel for m in t if hasattr(m, "channel")} for t in mf.tracks[1:]}
    assert chans == {"Right Hand": {0}, "Left Hand": {1}}


def test_default_tempo_when_no_mark(tmp_path):
    xml = tmp_path / "notempo.musicxml"
    text = FIXTURE.read_text()
    start = text.index("<direction")
    end = text.index("</direction>") + len("</direction>")
    xml.write_text(text[:start] + text[end:])
    song = cv.load_song(cv.musicxml_to_midi(xml, tmp_path / "n.mid"))
    assert song.tempo_bpm == pytest.approx(cv.DEFAULT_BPM)
    assert song.duration == pytest.approx(8 * 60 / cv.DEFAULT_BPM)  # 8 quarters


def test_suspicious_measures_middle_bar():
    import music21

    s = music21.stream.Score()
    p = music21.stream.Part()
    for i, ql in enumerate([4, 4, 4], start=1):
        m = music21.stream.Measure(number=i)
        if i == 1:
            m.timeSignature = music21.meter.TimeSignature("4/4")
        m.append(music21.note.Note("C4", quarterLength=ql))
        if i == 2:
            m.append(music21.note.Rest(quarterLength=3))  # 7 beats
        p.append(m)
    s.insert(0, p)
    assert cv.suspicious_measures(s) == [2]


def test_bad_xml_raises(tmp_path):
    bad = tmp_path / "bad.musicxml"
    bad.write_text("<score-partwise><part id='P1'><measure>")
    with pytest.raises(cv.ConvertError, match="MuseScore"):
        cv.musicxml_to_midi(bad, tmp_path / "bad.mid")


def test_hand_from_track_name():
    assert cv._hand_from_name("Right Hand") == "R"
    assert cv._hand_from_name("Piano LH") == "?"
    assert cv._hand_from_name("left") == "L"
    assert cv._hand_from_name("Piano") == "?"


def test_cli_from_xml(tmp_path, capsys):
    assert main(["--from-xml", str(FIXTURE), "--out", str(tmp_path), "--no-video"]) == 0
    assert (tmp_path / "two_hands.mid").exists()
    assert "10 notes (R 7, L 3)" in capsys.readouterr().out


def test_cli_needs_exactly_one_source(tmp_path):
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path), "--no-video"])
    with pytest.raises(SystemExit):
        main(["x.png", "--from-xml", str(FIXTURE)])


def test_suspicious_measures_without_time_signature():
    import music21

    s = music21.stream.Score()
    p = music21.stream.Part()
    for i, extra in enumerate([0, 0, 3, 0, 0], start=1):
        m = music21.stream.Measure(number=i)
        m.append(music21.note.Note("C4", quarterLength=4))
        if extra:
            m.append(music21.note.Rest(quarterLength=extra))
        p.append(m)
    s.insert(0, p)
    assert cv.suspicious_measures(s) == [3]


def test_cli_preview_png(tmp_path):
    assert main(["--from-xml", str(FIXTURE), "--out", str(tmp_path), "--preview-png", "--no-video"]) == 0
    assert len(list(tmp_path.glob("two_hands_preview_*.png"))) == 4
