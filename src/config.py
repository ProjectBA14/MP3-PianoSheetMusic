"""Configuration dataclasses and constants for the MP3-to-Piano converter (SRS v4.0)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

CACHE_SCHEMA_VERSION: str = "v4.0"

SimplificationLevel = Literal["original", "intermediate", "beginner"]
AudioInputMode = Literal["auto", "full_mix", "solo_piano"]
SeparatorBackendName = Literal["auto", "audio_separator", "demucs", "hpss"]
PianoBackendName = Literal["bytedance", "transkun"]
FullMixBackendName = Literal["pop2piano", "demucs"]
BeatTrackerBackendName = Literal["auto", "beat_this", "librosa"]


@dataclass(frozen=True)
class ConverterConfig:
    """Central configuration for audio extraction, symbolic cleanup, and engraving."""

    # Audio, Backends & Hardware-Aware Routing
    sample_rate_hz: int = 22050
    separator_backend: SeparatorBackendName = "auto"
    demucs_model_name: str = "htdemucs_ft"
    roformer_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    piano_backend: PianoBackendName = "bytedance"
    fullmix_backend: FullMixBackendName = "pop2piano"
    pop2piano_model_id: str = "sweetcocoa/pop2piano"
    pop2piano_composer: str = "composer20"
    pop2piano_sample_rate_hz: int = 44100
    pop2piano_chunk_bars: int = 16
    audio_chunk_sec: float = 300.0
    stem_active_ratio: float = 0.08
    max_audio_duration_sec: float = 900.0
    analysis_target_dbfs: float = -18.0
    stem_cache_directory: Path = Path(".cache/stems")
    raw_midi_cache_directory: Path = Path("cache")
    use_stem_cache: bool = True
    retranscribe: bool = False
    allow_long_audio: bool = False
    audio_mode: AudioInputMode = "auto"
    allow_cqt_fallback: bool = False

    # Solo-Piano Multi-Feature Router Thresholds
    solo_piano_hpss_threshold: float = 2.2
    solo_piano_confidence_low: float = 0.40
    solo_piano_confidence_high: float = 0.65
    solo_piano_subbass_ratio_max: float = 0.18
    solo_piano_drum_periodicity_max: float = 0.35

    # Beat, Meter & Quantization
    beat_tracker_backend: BeatTrackerBackendName = "auto"
    beat_this_checkpoint: str = "final0"
    beat_this_downbeat_min_confidence: float = 0.35
    quantize_grid_divisions_per_quarter: int = 4  # 16th-note grid
    sixteenth_error_gain_ms: float = 18.0
    enable_tuplets: bool = False
    phase_align_min_agreement: float = 0.65
    phase_align_max_shift_quarters: float = 0.125
    phase_align_strong_velocity: int = 60
    default_time_signature: str = "4/4"
    lock_dominant_time_signature: bool = True
    default_tempo_bpm: float = 120.0

    # Pre-Quantization De-Cluttering & Rolled Chords
    chord_roll_min_ms: float = 18.0
    chord_roll_max_ms: float = 100.0
    chord_roll_min_pitches: int = 3
    chord_roll_dense_run_window_sec: float = 0.5
    chord_roll_dense_run_min_onsets: int = 5
    onset_cluster_ms: float = 40.0
    declutter_velocity_floor: int = 22
    declutter_velocity_local_ratio: float = 0.28
    declutter_velocity_local_min: int = 18
    declutter_min_blip_ms: float = 55.0

    # Register & Overtone Hygiene
    min_piano_midi_pitch: int = 33  # A1 (full-mix clamp)
    max_piano_midi_pitch: int = 84  # C6 (full-mix clamp)
    solo_piano_min_midi_pitch: int = 21  # A0
    solo_piano_max_midi_pitch: int = 108  # C8
    fold_register_for_solo_piano: bool = False
    overtone_intervals_semitones: tuple[int, ...] = (12, 19, 24)
    overtone_onset_tolerance_quarters: float = 0.25
    overtone_velocity_ratio_threshold: float = 0.35
    ottava_treble_threshold_midi: int = 88  # E6 (avoid flickering 8va on short peaks)
    ottava_treble_min_high_notes: int = 4  # Require >= 4 high notes in a bar to trigger 8va
    ottava_treble_mean_threshold_midi: float = 84.0  # C6 sustained bar mean trigger
    ottava_bass_threshold_midi: int = 36  # C2 (avoid flagging normal E2-C3 basslines)
    ottava_min_consecutive_bars: int = 2
    micro_rest_max_quarters: float = 0.25  # Merge rests <= 16th note

    # Voice Splitting & Playability
    melody_min_midi_pitch: int = 53  # F3 continuity floor for RH
    bass_max_midi_pitch: int = 48  # C3
    melody_jump_penalty_semitones: int = 10
    melody_jump_penalty_weight: float = 25.0
    max_hand_span_semitones: int = 12
    max_rolled_span_semitones: int = 14
    max_notes_per_hand: int = 4  # 4 human-playable, 3 intermediate, 2 beginner
    max_fast_leap_semitones: int = 15
    fast_leap_window_quarters: float = 0.25

    # Tier-2 Full-Mix Stem Transcription
    pyin_onset_voiced_prob: float = 0.25
    pyin_sustain_voiced_prob: float = 0.15
    pyin_median_filter_frames: int = 5
    pyin_vocal_fmin_hz: float = 196.0  # G3
    pyin_vocal_fmax_hz: float = 1046.5  # C6
    pyin_bass_fmin_hz: float = 41.2  # E1
    pyin_bass_fmax_hz: float = 130.8  # C3
    rest_gate_rms_ratio: float = 0.08
    rest_gate_abs_rms_floor: float = 0.008
    rest_gate_spectral_flatness_max: float = 0.35
    other_lead_promote_rms_ratio: float = 0.45
    other_lead_abs_rms_floor: float = 0.02
    fullmix_min_blip_ms: float = 60.0
    fullmix_bleed_velocity_floor: int = 34
    fullmix_vocal_active_window_sec: float = 0.35
    fullmix_harmony_velocity: int = 58
    fullmix_other_velocity_scale: float = 0.88
    fullmix_dedup_onset_tolerance_sec: float = 0.05
    fullmix_bass_strong_beat_tolerance_q: float = 0.15
    fullmix_suppress_other_during_vocals: bool = True
    fullmix_other_skyline_only: bool = True
    other_chromatic_min_velocity: int = 85
    other_break_min_velocity: int = 45
    other_skyline_bucket_sec: float = 0.08
    other_clash_tolerance_sec: float = 0.05

    # Hybrid Chord Engine
    local_key_window_bars: int = 8
    pedal_point_min_bars: int = 3
    ornamental_min_duration_quarters: float = 0.5  # 8th note
    chord_novelty_threshold: float = 0.55
    chord_symbolic_weight: float = 0.70
    chord_audio_chroma_weight: float = 0.30
    chord_triad_bonus: float = 0.22
    chord_continuity_bonus: float = 0.12
    chord_slash_min_bass_quarters: float = 1.0
    key_change_min_bars: int = 4
    allow_mid_song_key_changes_fullmix: bool = False

    # Expressive Markings
    pedal_debounce_ms: float = 250.0
    dynamics_hysteresis_bars: int = 4
    dynamics_min_velocity_spread: int = 10
    accent_velocity_delta: int = 20
    accent_min_velocity: int = 85
    accent_quiet_section_threshold: int = 65

    # Repeat Compression
    repeat_min_block_bars: int = 4
    repeat_similarity_threshold: float = 0.98

    # Post-processing
    transpose_semitones: int = 0
    target_key_signature: str | None = None
    simplification_level: SimplificationLevel = "original"
    human_playable: bool = False

    # Exports & Diagnostics
    show_chords: bool = True
    output_stem_max_length: int = 64
    export_formats: tuple[str, ...] = field(default=("mxl", "mid", "pdf"))
    export_grand_staff_midi: bool = True
    export_stems: bool = False
    export_diagnostics: bool = False

    # Subprocess Timeouts (seconds)
    edge_pdf_timeout_sec: int = 60
    ffmpeg_timeout_sec: int = 120
    ytdlp_timeout_sec: int = 180

    def config_fingerprint(self) -> str:
        """Compute a short deterministic hash of transcription-relevant settings."""
        relevant = {
            "schema": CACHE_SCHEMA_VERSION,
            "sample_rate_hz": self.sample_rate_hz,
            "separator_backend": self.separator_backend,
            "demucs_model_name": self.demucs_model_name,
            "piano_backend": self.piano_backend,
            "audio_chunk_sec": self.audio_chunk_sec,
            "stem_active_ratio": self.stem_active_ratio,
            "beat_tracker_backend": self.beat_tracker_backend,
            "pyin_onset_voiced_prob": self.pyin_onset_voiced_prob,
            "pyin_sustain_voiced_prob": self.pyin_sustain_voiced_prob,
        }
        payload = json.dumps(relevant, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> dict[str, object]:
        """Serialize configuration to a JSON-compatible dictionary."""
        raw = asdict(self)
        for key, value in list(raw.items()):
            if isinstance(value, Path):
                raw[key] = str(value)
        return raw


def compute_composite_cache_key(
    audio_sha256: str,
    backend_id: str,
    mode: str,
    config_fingerprint: str,
    schema_version: str = CACHE_SCHEMA_VERSION,
) -> str:
    """Compute a versioned composite cache key for transcription/stem artifacts (FR-12.1)."""
    payload = f"{audio_sha256}|{schema_version}|{backend_id}|{mode}|{config_fingerprint}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
