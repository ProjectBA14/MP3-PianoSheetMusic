"""Tests for -18 dBFS normalization and multi-feature solo-piano routing."""

from __future__ import annotations

import numpy as np

from src.audio.separator import rms_normalize_dbfs, score_solo_piano_confidence
from src.config import ConverterConfig


def test_rms_normalize_dbfs_is_loudness_invariant() -> None:
    sr = 22050
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    quiet = (0.02 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    loud = (0.40 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)

    q_norm = rms_normalize_dbfs(quiet, target_dbfs=-18.0)
    l_norm = rms_normalize_dbfs(loud, target_dbfs=-18.0)
    q_rms = float(np.sqrt(np.mean(q_norm ** 2)))
    l_rms = float(np.sqrt(np.mean(l_norm ** 2)))
    assert abs(q_rms - l_rms) < 0.01


def test_score_solo_piano_confidence_filename_hint_short_circuits() -> None:
    is_solo, conf, reason = score_solo_piano_confidence(
        np.zeros(100, dtype=np.float32),
        22050,
        filename="Grand Escape [Piano].mp3",
    )
    assert is_solo is True
    assert conf >= 0.9
    assert reason == "filename_hint"


def test_score_solo_piano_confidence_distinguishes_pure_harmonic_tone() -> None:
    sr = 22050
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    # Clean harmonic mid-range tone (piano-like, no sub-bass, no drums)
    wave = (0.3 * np.sin(2 * np.pi * 440.0 * t) + 0.15 * np.sin(2 * np.pi * 880.0 * t)).astype(np.float32)
    is_solo, conf, _ = score_solo_piano_confidence(wave, sr, filename="mystery.mp3", config=ConverterConfig())
    assert conf > 0.6
    assert is_solo is True
