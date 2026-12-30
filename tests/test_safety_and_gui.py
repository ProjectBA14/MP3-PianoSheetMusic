"""Tests for duration guardrails, IR JSON round-trip, and GUI cancellation/import safety."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from src.audio.separator import enforce_duration_guardrail
from src.config import ConverterConfig
from src.engraving.m21_adapter import ir_to_music21_score, music21_score_to_ir
from src.gui import CancelledError, PianoConverterApp, _check_cancelled
from src.symbolic.ir import (
    ChordSymbolIR,
    DynamicIR,
    KeySigEvent,
    MeasureIR,
    NoteEventIR,
    OttavaSpanIR,
    PianoScoreIR,
    TempoEvent,
    TimeSigEvent,
)


def test_duration_guardrail_blocks_long_audio_unless_overridden() -> None:
    sr = 100
    long_wave = np.zeros(sr * 1000, dtype=np.float32)  # 1000 seconds
    cfg = ConverterConfig(max_audio_duration_sec=900.0, allow_long_audio=False)
    with pytest.raises(ValueError, match="max_audio_duration_sec"):
        enforce_duration_guardrail(long_wave, sr, config=cfg)

    cfg_override = ConverterConfig(max_audio_duration_sec=900.0, allow_long_audio=True)
    dur = enforce_duration_guardrail(long_wave, sr, config=cfg_override)
    assert dur == pytest.approx(1000.0)


def test_piano_score_ir_json_roundtrip_and_m21_adapter() -> None:
    ir = PianoScoreIR(
        title="IR Roundtrip Test",
        tempo_map=[TempoEvent(offset_q=0.0, bpm=96.0)],
        time_signatures=[TimeSigEvent(measure_index=0, numerator=4, denominator=4)],
        key_signatures=[KeySigEvent(measure_index=0, fifths=2, mode="major", tonic="D")],
        measures=[
            MeasureIR(
                index=0,
                start_q=0.0,
                duration_q=4.0,
                rh_voices=[[NoteEventIR(62, 0.0, 2.0, 88), NoteEventIR(66, 2.0, 2.0, 84)]],
                lh_voices=[[NoteEventIR(50, 0.0, 4.0, 72)]],
                chords=[ChordSymbolIR(onset_q=0.0, figure="D", root="D")],
                dynamics=[DynamicIR(onset_q=0.0, marking="mf")],
            ),
            MeasureIR(
                index=1,
                start_q=4.0,
                duration_q=4.0,
                rh_voices=[[NoteEventIR(81, 0.0, 2.0, 90), NoteEventIR(86, 2.0, 2.0, 92)]],
                lh_voices=[[NoteEventIR(45, 0.0, 4.0, 70)]],
            ),
        ],
        ottava_spans=[OttavaSpanIR(hand="rh", ottava_type="8va", start_measure_index=1, end_measure_index=1)],
    )
    restored = PianoScoreIR.from_json(ir.to_json())
    assert restored.title == "IR Roundtrip Test"
    assert len(restored.measures) == 2
    assert restored.active_key_signature(0).fifths == 2

    score = ir_to_music21_score(restored)
    assert len(list(score.parts)) == 2
    back_ir = music21_score_to_ir(score)
    assert len(back_ir.measures) == 2


def test_gui_cancel_event_and_alias() -> None:
    assert PianoConverterApp is not None
    ev = threading.Event()
    _check_cancelled(ev)  # should not raise
    ev.set()
    with pytest.raises(CancelledError):
        _check_cancelled(ev)
