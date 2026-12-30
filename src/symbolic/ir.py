"""Canonical pure-Python Intermediate Representation (IR) for piano scores (SRS v4.0)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Literal

TieType = Literal["none", "start", "continue", "stop"]
OttavaType = Literal["8va", "8vb"]
HandSide = Literal["rh", "lh"]


@dataclass
class TempoEvent:
    """Tempo marking positioned in quarter-note beats."""

    offset_q: float
    bpm: float


@dataclass
class TimeSigEvent:
    """Time signature change at a measure index."""

    measure_index: int
    numerator: int
    denominator: int

    @property
    def measure_duration_q(self) -> float:
        return float(self.numerator) * (4.0 / float(self.denominator))

    @property
    def ratio_string(self) -> str:
        return f"{self.numerator}/{self.denominator}"


@dataclass
class KeySigEvent:
    """Key signature change at a measure index (fifths in [-7, 7])."""

    measure_index: int
    fifths: int
    mode: Literal["major", "minor"] = "major"
    tonic: str = "C"


@dataclass
class NoteEventIR:
    """Single note event inside a measure voice."""

    midi_pitch: int
    onset_q: float
    duration_q: float
    velocity: int = 80
    tie_type: TieType = "none"
    is_arpeggiated: bool = False
    is_accented: bool = False
    source_stem: str = "piano"

    @property
    def end_q(self) -> float:
        return self.onset_q + self.duration_q


@dataclass
class ChordSymbolIR:
    """ASCII-safe chord symbol positioned inside a measure."""

    onset_q: float
    figure: str
    root: str = ""
    bass: str | None = None


@dataclass
class DynamicIR:
    """Dynamic marking (e.g. 'pp', 'p', 'mp', 'mf', 'f', 'ff')."""

    onset_q: float
    marking: str


@dataclass
class PedalSpanIR:
    """Paired sustain pedal span in global quarter-note coordinates."""

    start_q: float
    end_q: float
    value: int = 127


@dataclass
class OttavaSpanIR:
    """Measure-boundary-snapped ottava bracket span (8va / 8vb)."""

    hand: HandSide
    ottava_type: OttavaType
    start_measure_index: int
    end_measure_index: int


@dataclass
class DiagnosticFlag:
    """Audit flag recorded when playability or routing adjusts a bar."""

    measure_index: int
    code: str
    message: str
    midi_pitch: int | None = None


@dataclass
class MeasureIR:
    """Single measure containing RH and LH voices, chords, and dynamics."""

    index: int
    start_q: float
    duration_q: float
    rh_voices: list[list[NoteEventIR]] = field(default_factory=lambda: [[]])
    lh_voices: list[list[NoteEventIR]] = field(default_factory=lambda: [[]])
    chords: list[ChordSymbolIR] = field(default_factory=list)
    dynamics: list[DynamicIR] = field(default_factory=list)


@dataclass
class PianoScoreIR:
    """Pure-Python canonical piano score representation decoupled from music21."""

    title: str = "Untitled"
    tempo_map: list[TempoEvent] = field(default_factory=list)
    time_signatures: list[TimeSigEvent] = field(default_factory=list)
    key_signatures: list[KeySigEvent] = field(default_factory=list)
    pickup_quarters: float = 0.0
    measures: list[MeasureIR] = field(default_factory=list)
    pedal_spans: list[PedalSpanIR] = field(default_factory=list)
    ottava_spans: list[OttavaSpanIR] = field(default_factory=list)
    diagnostics: list[DiagnosticFlag] = field(default_factory=list)

    def active_time_signature(self, measure_index: int) -> TimeSigEvent:
        """Return the time signature active at a given measure index."""
        active = TimeSigEvent(measure_index=0, numerator=4, denominator=4)
        for ts in sorted(self.time_signatures, key=lambda t: t.measure_index):
            if ts.measure_index <= measure_index:
                active = ts
            else:
                break
        return active

    def active_key_signature(self, measure_index: int) -> KeySigEvent:
        """Return the key signature active at a given measure index."""
        active = KeySigEvent(measure_index=0, fifths=0, mode="major", tonic="C")
        for ks in sorted(self.key_signatures, key=lambda k: k.measure_index):
            if ks.measure_index <= measure_index:
                active = ks
            else:
                break
        return active

    def to_dict(self) -> dict[str, object]:
        """Serialize the entire IR to a JSON-compatible dictionary."""
        return asdict(self)

    def to_json(self, indent: int | None = None) -> str:
        """Serialize the IR to deterministic JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> PianoScoreIR:
        """Deserialize an IR dictionary back into typed dataclasses."""
        def _load_note(d: dict[str, object]) -> NoteEventIR:
            return NoteEventIR(
                midi_pitch=int(d["midi_pitch"]),  # type: ignore[arg-type]
                onset_q=float(d["onset_q"]),  # type: ignore[arg-type]
                duration_q=float(d["duration_q"]),  # type: ignore[arg-type]
                velocity=int(d.get("velocity", 80)),  # type: ignore[arg-type]
                tie_type=str(d.get("tie_type", "none")),  # type: ignore[arg-type]
                is_arpeggiated=bool(d.get("is_arpeggiated", False)),
                is_accented=bool(d.get("is_accented", False)),
                source_stem=str(d.get("source_stem", "piano")),
            )

        measures: list[MeasureIR] = []
        for md in data.get("measures", []):  # type: ignore[union-attr]
            rh_voices = [[_load_note(n) for n in v] for v in md.get("rh_voices", [[]])]
            lh_voices = [[_load_note(n) for n in v] for v in md.get("lh_voices", [[]])]
            chords = [
                ChordSymbolIR(
                    onset_q=float(c["onset_q"]),
                    figure=str(c["figure"]),
                    root=str(c.get("root", "")),
                    bass=c.get("bass"),
                )
                for c in md.get("chords", [])
            ]
            dynamics = [
                DynamicIR(onset_q=float(dy["onset_q"]), marking=str(dy["marking"]))
                for dy in md.get("dynamics", [])
            ]
            measures.append(
                MeasureIR(
                    index=int(md["index"]),
                    start_q=float(md["start_q"]),
                    duration_q=float(md["duration_q"]),
                    rh_voices=rh_voices,
                    lh_voices=lh_voices,
                    chords=chords,
                    dynamics=dynamics,
                )
            )

        return cls(
            title=str(data.get("title", "Untitled")),
            tempo_map=[
                TempoEvent(offset_q=float(t["offset_q"]), bpm=float(t["bpm"]))
                for t in data.get("tempo_map", [])  # type: ignore[union-attr]
            ],
            time_signatures=[
                TimeSigEvent(
                    measure_index=int(t["measure_index"]),
                    numerator=int(t["numerator"]),
                    denominator=int(t["denominator"]),
                )
                for t in data.get("time_signatures", [])  # type: ignore[union-attr]
            ],
            key_signatures=[
                KeySigEvent(
                    measure_index=int(k["measure_index"]),
                    fifths=int(k["fifths"]),
                    mode=str(k.get("mode", "major")),  # type: ignore[arg-type]
                    tonic=str(k.get("tonic", "C")),
                )
                for k in data.get("key_signatures", [])  # type: ignore[union-attr]
            ],
            pickup_quarters=float(data.get("pickup_quarters", 0.0)),  # type: ignore[arg-type]
            measures=measures,
            pedal_spans=[
                PedalSpanIR(
                    start_q=float(p["start_q"]),
                    end_q=float(p["end_q"]),
                    value=int(p.get("value", 127)),
                )
                for p in data.get("pedal_spans", [])  # type: ignore[union-attr]
            ],
            ottava_spans=[
                OttavaSpanIR(
                    hand=str(o["hand"]),  # type: ignore[arg-type]
                    ottava_type=str(o["ottava_type"]),  # type: ignore[arg-type]
                    start_measure_index=int(o["start_measure_index"]),
                    end_measure_index=int(o["end_measure_index"]),
                )
                for o in data.get("ottava_spans", [])  # type: ignore[union-attr]
            ],
            diagnostics=[
                DiagnosticFlag(
                    measure_index=int(f["measure_index"]),
                    code=str(f["code"]),
                    message=str(f["message"]),
                    midi_pitch=int(f["midi_pitch"]) if f.get("midi_pitch") is not None else None,
                )
                for f in data.get("diagnostics", [])  # type: ignore[union-attr]
            ],
        )

    @classmethod
    def from_json(cls, raw_json: str) -> PianoScoreIR:
        """Deserialize an IR JSON string back into a PianoScoreIR."""
        return cls.from_dict(json.loads(raw_json))
