"""Tests for measure-boundary-snapped Ottava spans and MusicXML <octave-shift> verification."""

from __future__ import annotations

from pathlib import Path

from src.config import ConverterConfig
from src.engraving.exporter import verify_mxl_octave_shifts
from src.engraving.m21_adapter import ir_to_music21_score
from src.symbolic.cleaner import compute_ottava_spans_ir
from src.symbolic.ir import KeySigEvent, MeasureIR, NoteEventIR, PianoScoreIR, TempoEvent, TimeSigEvent


def test_ottava_spans_snap_to_measures_and_emit_matched_xml_tags(tmp_path: Path) -> None:
    cfg = ConverterConfig(ottava_min_consecutive_bars=2, ottava_treble_threshold_midi=79)
    ir = PianoScoreIR(
        title="Ottava XML Test",
        tempo_map=[TempoEvent(0.0, 100.0)],
        time_signatures=[TimeSigEvent(0, 4, 4)],
        key_signatures=[KeySigEvent(0, 0, "major", "C")],
        measures=[
            MeasureIR(
                index=0,
                start_q=0.0,
                duration_q=4.0,
                rh_voices=[[NoteEventIR(84, 0.0, 2.0, 85), NoteEventIR(88, 2.0, 2.0, 88)]],
                lh_voices=[[NoteEventIR(48, 0.0, 4.0, 70)]],
            ),
            MeasureIR(
                index=1,
                start_q=4.0,
                duration_q=4.0,
                rh_voices=[[NoteEventIR(86, 0.0, 2.0, 86), NoteEventIR(91, 2.0, 2.0, 89)]],
                lh_voices=[[NoteEventIR(48, 0.0, 4.0, 70)]],
            ),
            MeasureIR(
                index=2,
                start_q=8.0,
                duration_q=4.0,
                rh_voices=[[NoteEventIR(60, 0.0, 4.0, 78)]],
                lh_voices=[[NoteEventIR(48, 0.0, 4.0, 70)]],
            ),
        ],
    )
    spans = compute_ottava_spans_ir(ir, config=cfg)
    assert len(spans) == 1
    assert spans[0].hand == "rh"
    assert spans[0].ottava_type == "8va"
    assert spans[0].start_measure_index == 0
    assert spans[0].end_measure_index == 1

    ir.ottava_spans = spans
    score = ir_to_music21_score(ir)
    mxl_path = tmp_path / "ottava_test.mxl"
    score.write("mxl", fp=str(mxl_path))

    starts, stops = verify_mxl_octave_shifts(mxl_path)
    assert starts >= 1
    assert starts == stops
