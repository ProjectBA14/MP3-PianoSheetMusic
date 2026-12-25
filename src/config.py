"""Configuration dataclasses and constants for the MP3-to-Piano converter."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

SimplificationLevel = Literal["original", "intermediate", "beginner"]
AudioInputMode = Literal["auto", "full_mix", "solo_piano"]


@dataclass(frozen=True)
class ConverterConfig:
    """Central configuration for audio extraction, symbolic cleanup, and engraving."""

    # Audio & Separation
    sample_rate_hz: int = 22050
    demucs_model_name: str = "htdemucs_6s"
    stem_cache_directory: Path = Path(".cache/stems")
    raw_midi_cache_directory: Path = Path("cache")
    use_stem_cache: bool = True
    retranscribe: bool = False
    audio_mode: AudioInputMode = "auto"
    allow_cqt_fallback: bool = False

    # Quantization & Meter
    quantize_grid_divisions_per_quarter: int = 4  # 16th-note grid
    default_time_signature: str = "4/4"
    lock_dominant_time_signature: bool = True
    default_tempo_bpm: float = 120.0

    # Register & Overtone Hygiene
    min_piano_midi_pitch: int = 33  # A1 (full-mix clamp)
    max_piano_midi_pitch: int = 84  # C6 (full-mix clamp)
    solo_piano_min_midi_pitch: int = 21  # A0
    solo_piano_max_midi_pitch: int = 108  # C8
    fold_register_for_solo_piano: bool = False
    overtone_intervals_semitones: tuple[int, ...] = (12, 19, 24)
    overtone_onset_tolerance_quarters: float = 0.25
    overtone_velocity_ratio_threshold: float = 0.35
    ottava_treble_threshold_midi: int = 79  # G5
    ottava_bass_threshold_midi: int = 41  # F2
    ottava_min_consecutive_bars: int = 2
    micro_rest_max_quarters: float = 0.25  # Merge rests <= 16th note

    # Voice Splitting
    melody_min_midi_pitch: int = 60  # C4 (keep low accompaniment in Left Hand)
    bass_max_midi_pitch: int = 48  # C3
    melody_jump_penalty_semitones: int = 10
    melody_jump_penalty_weight: float = 25.0

    # Hybrid Chord Engine
    local_key_window_bars: int = 8
    pedal_point_min_bars: int = 3
    ornamental_min_duration_quarters: float = 0.5  # 8th note
    chord_novelty_threshold: float = 0.55

    # Repeat Compression
    repeat_min_block_bars: int = 4
    repeat_similarity_threshold: float = 0.98

    # Post-processing
    transpose_semitones: int = 0
    target_key_signature: str | None = None
    simplification_level: SimplificationLevel = "original"
    human_playable: bool = False
    max_hand_span_semitones: int = 12

    # Export
    export_formats: tuple[str, ...] = field(default=("mxl", "mid", "pdf"))
