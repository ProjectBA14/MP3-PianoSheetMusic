"""Tests for per-beat error-minimizing grid, syncopation-safe phase alignment, and cross-barline ties."""

from __future__ import annotations

from src.config import ConverterConfig
from src.symbolic.cleaner import split_measure_note_for_meter, split_note_across_barlines
from src.symbolic.quantizer import select_beat_grid, should_apply_phase_shift
from src.symbolic.voice_splitter import reroute_wide_rh_clusters_collision_aware
from src.symbolic.quantizer import QuantizedNote


def test_select_beat_grid_prefers_sixteenth_for_dotted_eighth_sixteenth() -> None:
    cfg = ConverterConfig(sixteenth_error_gain_ms=18.0)
    # Onsets at 0.0 and 0.75 (dotted 8th + 16th) at 120 BPM (beat = 500ms)
    # 8th residual for 0.75 is 0.25*500=125ms; 16th residual is 0ms
    assert select_beat_grid([0.0, 0.75], tempo_bpm=120.0, config=cfg) == 0.25
    # Pure quarter/8th note should stay on 8th grid
    assert select_beat_grid([0.0, 0.5], tempo_bpm=120.0, config=cfg) == 0.5


def test_should_apply_phase_shift_requires_strong_onset_agreement() -> None:
    cfg = ConverterConfig(phase_align_min_agreement=0.65, phase_align_strong_velocity=60)
    # Consistent +0.08q drift across 4 strong notes -> shift applied
    apply_ok, shift = should_apply_phase_shift([0.08, 1.08, 2.08, 3.08], [80, 82, 78, 85], config=cfg)
    assert apply_ok is True
    assert shift < 0.0

    # Conflicting directions -> no shift applied (preserves syncopation)
    apply_no, shift_no = should_apply_phase_shift([0.08, 0.92, 2.08, 2.92], [80, 80, 80, 80], config=cfg)
    assert apply_no is False
    assert shift_no == 0.0


def test_cross_barline_and_meter_aware_ties() -> None:
    # A 3-beat note starting on beat 4 (offset 3.0) in 4/4 ties across barline: bar 0 [3..4], bar 1 [0..2]
    segs = split_note_across_barlines(64, global_onset_q=3.0, duration_q=3.0, velocity=80, time_signature=(4, 4))
    assert len(segs) == 2
    assert segs[0][0] == 0 and segs[0][1].tie_type == "start" and segs[0][1].duration_q == 1.0
    assert segs[1][0] == 1 and segs[1][1].tie_type == "stop" and segs[1][1].duration_q == 2.0

    # In 3/4, a 3-beat note stays intact (never splits across beat 3)
    assert split_measure_note_for_meter(0.0, 3.0, (3, 4)) == [(0.0, 3.0)]
    # In 6/8, a note spanning beat 1.5 splits into dotted-quarter groups
    assert split_measure_note_for_meter(1.0, 1.0, (6, 8)) == [(1.0, 0.5), (1.5, 0.5)]


def test_collision_aware_rh_to_lh_rerouting() -> None:
    # RH has wide cluster C4 (60) + G5 (79), LH is empty -> moves C4 to LH
    rh = [QuantizedNote(60, 0.0, 1.0, 80), QuantizedNote(79, 0.0, 1.0, 90)]
    lh: list[QuantizedNote] = []
    new_rh, new_lh = reroute_wide_rh_clusters_collision_aware(rh, lh)
    assert [n.pitch_midi for n in new_rh] == [79]
    assert [n.pitch_midi for n in new_lh] == [60]

    # RH has wide cluster C4 (60) + G5 (79), LH already holds A1 (33) -> span > 12 so does NOT cram into LH
    rh2 = [QuantizedNote(60, 0.0, 1.0, 80), QuantizedNote(79, 0.0, 1.0, 90)]
    lh2 = [QuantizedNote(33, 0.0, 1.0, 75)]
    new_rh2, new_lh2 = reroute_wide_rh_clusters_collision_aware(rh2, lh2)
    assert [n.pitch_midi for n in new_rh2] == [79]
    assert [n.pitch_midi for n in new_lh2] == [33]
