"""Tests for downbeat tracking, meter inference, and anacrusis (pickup measure) detection."""

from __future__ import annotations

import numpy as np

from src.audio.beat_tracker import (
    detect_pickup_quarters,
    infer_meter_from_downbeats,
    track_beats_and_meter,
)
from src.config import ConverterConfig


def test_infer_meter_from_downbeats_handles_3_4_4_4_and_6_8() -> None:
    beats_34 = np.arange(0.0, 9.0, 0.5)
    db_34 = beats_34[::3]
    assert infer_meter_from_downbeats(beats_34, db_34) == (3, 4)

    beats_44 = np.arange(0.0, 12.0, 0.5)
    db_44 = beats_44[::4]
    assert infer_meter_from_downbeats(beats_44, db_44) == (4, 4)

    beats_68 = np.arange(0.0, 18.0, 0.5)
    db_68 = beats_68[::6]
    assert infer_meter_from_downbeats(beats_68, db_68) == (6, 8)


def test_detect_pickup_quarters_preserves_anacrusis() -> None:
    downbeats = np.array([0.5, 2.5, 4.5], dtype=np.float64)
    # First note at 0.0s, first downbeat at 0.5s at 120 BPM => 1.0 quarter pickup
    assert detect_pickup_quarters(0.0, downbeats, tempo_bpm=120.0, time_signature=(4, 4)) == 1.0
    # Note starts right on downbeat => no pickup
    assert detect_pickup_quarters(0.5, downbeats, tempo_bpm=120.0, time_signature=(4, 4)) == 0.0


def test_track_beats_and_meter_fallback_returns_valid_result() -> None:
    sr = 22050
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False)
    # Simple 120 BPM pulse train
    wave = np.zeros_like(t, dtype=np.float32)
    for beat_sec in np.arange(0.5, 4.0, 0.5):
        idx = int(beat_sec * sr)
        wave[idx : min(len(wave), idx + 400)] = 0.8
    cfg = ConverterConfig(beat_tracker_backend="librosa")
    res = track_beats_and_meter(wave, sr, config=cfg, first_note_seconds=0.0)
    assert res.beat_times_seconds.size >= 4
    assert 30.0 <= res.tempo_bpm <= 240.0
    assert res.downbeat_heuristic is True
