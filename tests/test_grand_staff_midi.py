"""Tests for editable 2-track pre-split RH/LH _grand_staff.mid export."""

from __future__ import annotations

from pathlib import Path

import pretty_midi

from src.engraving.exporter import write_grand_staff_midi_from_ir
from src.symbolic.ir import (
    ChordSymbolIR,
    KeySigEvent,
    MeasureIR,
    NoteEventIR,
    PedalSpanIR,
    PianoScoreIR,
    TempoEvent,
    TimeSigEvent,
)


def test_write_grand_staff_midi_creates_clean_two_track_midi(tmp_path: Path) -> None:
    ir = PianoScoreIR(
        title="Dual MIDI Test",
        tempo_map=[TempoEvent(0.0, 120.0)],
        time_signatures=[TimeSigEvent(0, 4, 4)],
        key_signatures=[KeySigEvent(0, 0, "major", "C")],
        measures=[
            MeasureIR(
                index=0,
                start_q=0.0,
                duration_q=4.0,
                rh_voices=[[NoteEventIR(64, 0.0, 2.0, 88), NoteEventIR(64, 1.0, 2.0, 90)]],  # overlapping same pitch
                lh_voices=[[NoteEventIR(48, 0.0, 4.0, 74)]],
                chords=[ChordSymbolIR(0.0, "C", "C")],
            )
        ],
        pedal_spans=[PedalSpanIR(0.0, 3.5, 127)],
    )
    out = write_grand_staff_midi_from_ir(ir, tmp_path / "song_v1_grand_staff.mid")
    assert out.is_file()

    pm = pretty_midi.PrettyMIDI(str(out))
    assert len(pm.instruments) == 2
    assert pm.instruments[0].name == "RightHand"
    assert pm.instruments[1].name == "LeftHand"
    # Zero overlapping same-pitch notes in RH
    rh_notes = sorted(pm.instruments[0].notes, key=lambda n: n.start)
    assert len(rh_notes) == 2
    assert rh_notes[0].end <= rh_notes[1].start + 1e-4
    # CC64 sustain pedal present on LH
    cc64 = [cc for cc in pm.instruments[1].control_changes if cc.number == 64]
    assert len(cc64) == 2
    assert cc64[0].value == 127
    assert cc64[1].value == 0


def test_grand_staff_midi_preserves_sounding_pitches_with_ottava_spans(tmp_path: Path) -> None:
    """Verify 8va/8vb Ottava spanners never octave-shift MIDI pitches in _grand_staff.mid."""
    from src.engraving.m21_adapter import ir_to_music21_score, music21_score_to_ir
    from src.symbolic.ir import OttavaSpanIR

    ir = PianoScoreIR(
        title="Sounding Pitch Ottava Test",
        tempo_map=[TempoEvent(0.0, 120.0)],
        time_signatures=[TimeSigEvent(0, 4, 4)],
        key_signatures=[KeySigEvent(0, 0, "major", "C")],
        measures=[
            MeasureIR(
                index=0,
                start_q=0.0,
                duration_q=4.0,
                rh_voices=[[NoteEventIR(84, 0.0, 2.0, 88), NoteEventIR(88, 2.0, 2.0, 88)]],
                lh_voices=[[NoteEventIR(36, 0.0, 2.0, 80), NoteEventIR(33, 2.0, 2.0, 80)]],
            ),
            MeasureIR(
                index=1,
                start_q=4.0,
                duration_q=4.0,
                rh_voices=[[NoteEventIR(86, 0.0, 4.0, 88)]],
                lh_voices=[[NoteEventIR(35, 0.0, 4.0, 80)]],
            ),
        ],
        ottava_spans=[
            OttavaSpanIR(hand="rh", ottava_type="8va", start_measure_index=0, end_measure_index=1),
            OttavaSpanIR(hand="lh", ottava_type="8vb", start_measure_index=0, end_measure_index=1),
        ],
    )
    score = ir_to_music21_score(ir)
    roundtrip_ir = music21_score_to_ir(score)
    out = write_grand_staff_midi_from_ir(roundtrip_ir, tmp_path / "sounding_grand_staff.mid")

    pm = pretty_midi.PrettyMIDI(str(out))
    rh_pitches = sorted(n.pitch for n in pm.instruments[0].notes)
    lh_pitches = sorted(n.pitch for n in pm.instruments[1].notes)
    assert rh_pitches == [84, 86, 88]
    assert lh_pitches == [33, 35, 36]
