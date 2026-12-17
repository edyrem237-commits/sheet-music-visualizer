"""MusicXML -> MIDI (via music21), and MIDI -> Song (via mido).

MIDI layout written by musicxml_to_midi():
  track 0: "Conductor"   tempo and time-signature events
  track 1: "Right Hand"  channel 0   (staff 1)
  track 2: "Left Hand"   channel 1   (staff 2)
  track 3: "Unassigned"  channel 2   (only if a score has other parts)
load_song() reads the hand back from the track name, so any MIDI file with
"right"/"left" (or "R"/"L") track names gets hand tags too.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_BPM = 100.0
TICKS_PER_BEAT = 480
DEFAULT_VELOCITY = 80
PIANO_LOW, PIANO_HIGH = 21, 108  # A0..C8
HAND_TRACKS = {"R": ("Right Hand", 0), "L": ("Left Hand", 1), "?": ("Unassigned", 2)}


class ConvertError(RuntimeError):
    pass


@dataclass(frozen=True)
class Note:
    pitch: int  # MIDI number, 21..108
    start: float  # seconds
    end: float  # seconds
    velocity: int
    hand: str  # "L" | "R" | "?"

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Song:
    notes: list[Note] = field(default_factory=list)
    tempo_bpm: float = DEFAULT_BPM
    duration: float = 0.0


# ------------------------------------------------------- MusicXML -> MIDI --

def _hand_for_parts(parts) -> list[str]:
    """Staff 1 -> R, staff 2 -> L for a piano grand staff; else guess by clef."""
    from music21 import clef

    if len(parts) == 2:
        return ["R", "L"]
    hands = []
    for p in parts:
        c = p.recurse().getElementsByClass(clef.Clef).first()
        if isinstance(c, (clef.BassClef, clef.FBaritoneClef, clef.SubBassClef)):
            hands.append("L")
        elif c is not None:
            hands.append("R" if len(parts) == 1 else "?")
        else:
            hands.append("?")
    return hands


def _velocity(n) -> int:
    v = getattr(getattr(n, "volume", None), "velocity", None)
    return int(v) if v else DEFAULT_VELOCITY


def _parse_score(xml: Path):
    import music21

    try:
        score = music21.converter.parse(str(xml), format="musicxml", forceSource=True)
    except Exception as e:
        raise ConvertError(
            f"Could not read {xml.name} as MusicXML ({type(e).__name__}: {e}).\n"
            "Open it in MuseScore, fix the marked errors, then File > Export > MusicXML "
            "and run again with --from-xml."
        ) from e
    if not hasattr(score, "parts") or len(score.parts) == 0:
        raise ConvertError(f"{xml.name} has no parts. Fix it in MuseScore and re-export.")
    try:
        score = score.expandRepeats()
    except Exception:
        pass  # malformed repeats from OMR: play it straight through
    return score


def _tempo_changes(score) -> list[tuple[float, float]]:
    """[(offset in quarter notes, bpm)] from printed metronome marks only.

    music21 invents a 120 bpm default when there is no mark; we ignore that
    (and Oemer's hard-coded <sound tempo="90"/>) and use DEFAULT_BPM.
    """
    from music21 import tempo

    marks = []
    for mm in score.parts[0].recurse().getElementsByClass(tempo.MetronomeMark):
        bpm = mm.getQuarterBPM()
        if bpm:
            marks.append((float(mm.getOffsetInHierarchy(score.parts[0])), float(bpm)))
    marks.sort()
    if not marks or marks[0][0] > 0:
        marks.insert(0, (0.0, DEFAULT_BPM))
    out: list[tuple[float, float]] = []
    for off, bpm in marks:  # drop duplicates at the same offset (keep last)
        if out and out[-1][0] == off:
            out[-1] = (off, bpm)
        elif not out or out[-1][1] != bpm:
            out.append((off, bpm))
    return out


def extract_events(score) -> tuple[list[tuple[float, float, int, int, str]], list[tuple[float, float]]]:
    """Notes as (start_ql, end_ql, pitch, velocity, hand) plus tempo changes."""
    events = []
    skipped = 0
    for part, hand in zip(score.parts, _hand_for_parts(score.parts)):
        flat = part.stripTies().flatten()
        for el in flat.notes:
            ql = float(el.duration.quarterLength)
            if ql <= 0:  # grace notes
                continue
            start = float(el.offset)
            pitches = el.pitches if el.isChord else [el.pitch]
            for p in pitches:
                midi = int(p.midi)
                if not PIANO_LOW <= midi <= PIANO_HIGH:
                    skipped += 1
                    continue
                events.append((start, start + ql, midi, _velocity(el), hand))
    if skipped:
        print(f"Warning: skipped {skipped} note(s) outside the piano range.")
    events.sort()
    return events, _tempo_changes(score)


def suspicious_measures(score) -> list[int]:
    """Measure numbers whose length differs from the time signature.

    OMR often misreads a duration or invents a rest, which makes a bar too
    long and shifts everything after it. The first and last bars are skipped
    (pickup / final bar may be short).
    """
    from collections import Counter

    def content(m) -> float:
        return max((float(e.offset + e.quarterLength) for e in m.notesAndRests), default=0.0)

    bad: set[int] = set()
    for part in score.parts:
        measures = list(part.getElementsByClass("Measure"))
        if len(measures) < 3:
            continue
        # OMR output often has no time signature: then the usual bar length wins.
        usual = Counter(round(content(m), 4) for m in measures).most_common(1)[0][0]
        for m in measures[1:-1]:
            ts = m.timeSignature or m.getContextByClass("TimeSignature")
            expected = float(ts.barDuration.quarterLength) if ts else usual
            if abs(content(m) - expected) > 1e-6:
                bad.add(int(m.number))
    return sorted(bad)


def write_midi(events, tempos, out: Path) -> Path:
    import mido

    mf = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)
    cond = mido.MidiTrack()
    cond.append(mido.MetaMessage("track_name", name="Conductor", time=0))
    last = 0
    for off, bpm in tempos:
        tick = round(off * TICKS_PER_BEAT)
        cond.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=tick - last))
        last = tick
    mf.tracks.append(cond)

    for hand in ("R", "L", "?"):
        mine = [e for e in events if e[4] == hand]
        if not mine and hand == "?":
            continue
        name, ch = HAND_TRACKS[hand]
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        tr.append(mido.Message("program_change", channel=ch, program=0, time=0))
        msgs = []
        for s, e, pitch, vel, _ in mine:
            msgs.append((round(e * TICKS_PER_BEAT), 0, pitch, 0))  # offs sort first
            msgs.append((round(s * TICKS_PER_BEAT), 1, pitch, vel))
        msgs.sort()
        last = 0
        for tick, is_on, pitch, vel in msgs:
            kind = "note_on" if is_on else "note_off"
            tr.append(mido.Message(kind, channel=ch, note=pitch, velocity=vel, time=tick - last))
            last = tick
        mf.tracks.append(tr)

    out.parent.mkdir(parents=True, exist_ok=True)
    mf.save(str(out))
    return out


def musicxml_to_midi(xml: str | Path, out: str | Path | None = None) -> Path:
    """Convert a MusicXML file to a type-1 MIDI file with one track per hand."""
    xml = Path(xml)
    if not xml.exists():
        raise ConvertError(f"MusicXML not found: {xml}")
    out = Path(out) if out else xml.with_suffix(".mid")
    score = _parse_score(xml)
    bad = suspicious_measures(score)
    if bad:
        print(f"Warning: bar(s) {', '.join(map(str, bad))} have the wrong length for the time "
              "signature; timing after them will drift. Check them in MuseScore.")
    events, tempos = extract_events(score)
    if not events:
        raise ConvertError(f"No notes found in {xml.name}. Check it in MuseScore.")
    return write_midi(events, tempos, out)


# ------------------------------------------------------------ MIDI -> Song --

def _hand_from_name(name: str) -> str:
    n = name.strip().lower()
    if "right" in n or n in {"r", "rh", "treble"}:
        return "R"
    if "left" in n or n in {"l", "lh", "bass"}:
        return "L"
    return "?"


class _TempoMap:
    """Converts absolute ticks to seconds using all set_tempo events."""

    def __init__(self, mf):
        import mido

        changes = []  # (tick, tempo us/beat)
        for tr in mf.tracks:
            t = 0
            for msg in tr:
                t += msg.time
                if msg.type == "set_tempo":
                    changes.append((t, msg.tempo))
        changes.sort(key=lambda c: c[0])
        if not changes or changes[0][0] > 0:
            changes.insert(0, (0, mido.bpm2tempo(120)))  # MIDI default
        self.ticks = [c[0] for c in changes]
        self.tempos = [c[1] for c in changes]
        self.tpb = mf.ticks_per_beat
        self.secs = [0.0]
        for i in range(1, len(changes)):
            dt = self.ticks[i] - self.ticks[i - 1]
            self.secs.append(self.secs[-1] + dt * self.tempos[i - 1] / 1e6 / self.tpb)

    def __call__(self, tick: int) -> float:
        i = bisect.bisect_right(self.ticks, tick) - 1
        return self.secs[i] + (tick - self.ticks[i]) * self.tempos[i] / 1e6 / self.tpb

    def first_bpm(self) -> float:
        import mido

        return float(mido.tempo2bpm(self.tempos[0]))


def load_song(midi: str | Path) -> Song:
    """Read a MIDI file into a Song (notes sorted by start time, in seconds)."""
    import mido

    try:
        mf = mido.MidiFile(str(midi))
    except Exception as e:
        raise ConvertError(f"Could not read MIDI {midi}: {e}") from e
    tmap = _TempoMap(mf)
    notes: list[Note] = []
    for tr in mf.tracks:
        hand = _hand_from_name(tr.name)
        tick = 0
        open_: dict[tuple[int, int], list[tuple[int, int]]] = {}  # (ch, pitch) -> [(tick, vel)]
        for msg in tr:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                open_.setdefault((msg.channel, msg.note), []).append((tick, msg.velocity))
            elif msg.type in ("note_off", "note_on"):
                stack = open_.get((msg.channel, msg.note))
                if stack:
                    start, vel = stack.pop(0)
                    if PIANO_LOW <= msg.note <= PIANO_HIGH and tick > start:
                        notes.append(Note(msg.note, tmap(start), tmap(tick), vel, hand))
    notes.sort(key=lambda n: (n.start, n.pitch))
    duration = max((n.end for n in notes), default=0.0)
    return Song(notes=notes, tempo_bpm=tmap.first_bpm(), duration=duration)
