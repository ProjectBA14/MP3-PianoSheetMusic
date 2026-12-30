"""Quantitative MIR acceptance gate & structural invariant suite (SRS v4.0 §7.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi

from src.config import ConverterConfig
from src.engraving.exporter import verify_mxl_octave_shifts, write_grand_staff_midi_from_ir
from src.engraving.m21_adapter import ir_to_music21_score
from src.symbolic.cleaner import compute_ottava_spans_ir, split_note_across_barlines
from src.symbolic.ir import KeySigEvent, MeasureIR, NoteEventIR, PedalSpanIR, PianoScoreIR, TempoEvent, TimeSigEvent
from src.symbolic.quantizer import quantize_transcription
from src.audio.transcriber import RawNoteEvent, TranscriptionResult


def _compute_onset_f1(
    ref_notes: list[tuple[float, float, int]],
    est_notes: list[tuple[float, float, int]],
    onset_tolerance_sec: float = 0.05,
) -> float:
    """Evaluate note onset F1 using mir_eval when available, or pure-NumPy matching."""
    if not ref_notes and not est_notes:
        return 1.0
    if not ref_notes or not est_notes:
        return 0.0

    try:
        import mir_eval

        ref_int = np.array([[s, e] for s, e, _ in ref_notes], dtype=np.float64)
        est_int = np.array([[s, e] for s, e, _ in est_notes], dtype=np.float64)
        ref_pitch = np.array([mir_eval.util.midi_to_hz(p) for _, _, p in ref_notes], dtype=np.float64)
        est_pitch = np.array([mir_eval.util.midi_to_hz(p) for _, _, p in est_notes], dtype=np.float64)
        _, _, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref_int, ref_pitch, est_int, est_pitch, onset_tolerance=onset_tolerance_sec, offset_ratio=None
        )
        return float(f1)
    except ImportError:
        pass

    matched = 0
    used_est: set[int] = set()
    for r_start, _, r_pitch in ref_notes:
        for idx, (e_start, _, e_pitch) in enumerate(est_notes):
            if idx in used_est:
                continue
            if e_pitch == r_pitch and abs(e_start - r_start) <= onset_tolerance_sec:
                used_est.add(idx)
                matched += 1
                break
    precision = matched / float(len(est_notes))
    recall = matched / float(len(ref_notes))
    return (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


def test_acceptance_synthetic_quantization_onset_f1_and_invariants(tmp_path: Path) -> None:
    tempo_bpm = 120.0  # 0.5s per quarter note
    beats = np.arange(0.0, 8.0, 0.5, dtype=np.float64)
    downbeats = beats[::4]

    # 4-note chord + dotted-8th/16th + cross-barline syncopated note
    raw_notes = [
        RawNoteEvent(60, 0.00, 0.95, 85, "piano"),
        RawNoteEvent(64, 0.00, 0.95, 86, "piano"),
        RawNoteEvent(67, 0.00, 0.95, 84, "piano"),
        RawNoteEvent(72, 0.00, 0.95, 88, "piano"),
        RawNoteEvent(62, 1.00, 0.36, 80, "piano"),  # dotted 8th
        RawNoteEvent(64, 1.375, 0.125, 78, "piano"),  # 16th pickup
        RawNoteEvent(67, 1.50, 1.50, 84, "piano"),  # cross-barline into bar 2
    ]
    tx = TranscriptionResult(
        notes=raw_notes,
        tempo_bpm=tempo_bpm,
        beat_times_seconds=beats,
        downbeat_times_seconds=downbeats,
        backend_used="synthetic_fixture",
    )
    timeline = quantize_transcription(tx, config=ConverterConfig())
    ref = [(n.start_seconds, n.end_seconds, n.pitch_midi) for n in raw_notes]
    est = [(n.onset_quarters * 0.5, (n.onset_quarters + n.duration_quarters) * 0.5, n.pitch_midi) for n in timeline.notes]
    f1 = _compute_onset_f1(ref, est, onset_tolerance_sec=0.07)
    assert f1 >= 0.90, f"Expected onset_F1 >= 0.90, got {f1:.3f}"

    # Verify cross-barline ties & structural invariants via IR -> music21 -> .mxl & _grand_staff.mid
    ir = PianoScoreIR(
        title="Acceptance Fixture",
        tempo_map=[TempoEvent(0.0, tempo_bpm)],
        time_signatures=[TimeSigEvent(0, 4, 4)],
        key_signatures=[KeySigEvent(0, 0, "major", "C")],
        measures=[
            MeasureIR(0, 0.0, 4.0, rh_voices=[[]], lh_voices=[[NoteEventIR(48, 0.0, 4.0, 72)]]),
            MeasureIR(1, 4.0, 4.0, rh_voices=[[]], lh_voices=[[NoteEventIR(48, 0.0, 4.0, 72)]]),
        ],
        pedal_spans=[PedalSpanIR(0.0, 3.5, 127)],
    )
    for m_idx, seg in split_note_across_barlines(67, 3.0, 3.0, 84, (4, 4)):
        ir.measures[m_idx].rh_voices[0].append(seg)
    ir.ottava_spans = compute_ottava_spans_ir(ir, ConverterConfig())

    score = ir_to_music21_score(ir)
    assert len(list(score.parts)) == 2
    for el in score.recurse().notes:
        assert el.duration.dots < 3

    mxl_path = tmp_path / "acceptance.mxl"
    score.write("mxl", fp=str(mxl_path))
    starts, stops = verify_mxl_octave_shifts(mxl_path)
    assert starts == stops

    gs_mid = write_grand_staff_midi_from_ir(ir, tmp_path / "acceptance_grand_staff.mid")
    pm = pretty_midi.PrettyMIDI(str(gs_mid))
    assert len(pm.instruments) == 2
    assert pm.instruments[0].name == "RightHand"
    assert pm.instruments[1].name == "LeftHand"
