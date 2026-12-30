"""Tests for --diagnostics HTML/PNG piano-roll audit report generation."""

from __future__ import annotations

from pathlib import Path

from src.engraving.diagnostics import generate_diagnostics_report
from src.symbolic.ir import (
    DiagnosticFlag,
    KeySigEvent,
    MeasureIR,
    NoteEventIR,
    PedalSpanIR,
    PianoScoreIR,
    TempoEvent,
    TimeSigEvent,
)


def test_generate_diagnostics_report_writes_html_with_flagged_bars(tmp_path: Path) -> None:
    ir = PianoScoreIR(
        title="Diag Smoke Test",
        tempo_map=[TempoEvent(0.0, 96.0)],
        time_signatures=[TimeSigEvent(0, 4, 4)],
        key_signatures=[KeySigEvent(0, 1, "major", "G")],
        measures=[
            MeasureIR(
                index=0,
                start_q=0.0,
                duration_q=4.0,
                rh_voices=[[NoteEventIR(67, 0.0, 2.0, 88)]],
                lh_voices=[[NoteEventIR(43, 0.0, 4.0, 72)]],
            )
        ],
        pedal_spans=[PedalSpanIR(0.0, 3.0, 127)],
        diagnostics=[DiagnosticFlag(measure_index=0, code="DROPPED_NOTE", message="Span > 12", midi_pitch=52)],
    )
    report = generate_diagnostics_report(
        ir,
        tmp_path,
        "diag_v1",
        metadata={"Backend": "bytedance", "solo_piano_confidence": "0.91"},
    )
    assert report.is_file()
    content = report.read_text(encoding="utf-8")
    assert "Diag Smoke Test" in content
    assert "DROPPED_NOTE" in content
    assert "bytedance" in content
