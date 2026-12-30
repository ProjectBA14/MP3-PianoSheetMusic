"""Beat/downbeat quantization and dominant time-signature locking."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from music21 import key, note, stream

from src.audio.transcriber import RawNoteEvent, TranscriptionResult
from src.config import ConverterConfig


@dataclass(frozen=True)
class QuantizedNote:
    """A note event snapped onto a discrete musical quarter-note grid."""

    pitch_midi: int
    onset_quarters: float
    duration_quarters: float
    velocity: int
    source_stem: str = "full_mix"


@dataclass
class QuantizedTimeline:
    """Quantized note stream paired with locked meter, tempo, and global key signature."""

    notes: list[QuantizedNote]
    tempo_bpm: float
    time_signature_str: str
    beats_per_measure: float
    total_measures: int
    detected_key_sharps: int = 0
    leading_bars_trimmed: int = 0
    phase_shift_quarters: float = 0.0


def parse_beats_per_measure(time_signature_str: str) -> float:
    """Return measure length in quarter-note beats for standard time signatures."""
    parts = time_signature_str.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid time signature string: '{time_signature_str}'")
    numerator = int(parts[0])
    denominator = int(parts[1])
    if numerator <= 0 or denominator <= 0:
        raise ValueError(f"Time signature must have positive values: '{time_signature_str}'")
    return numerator * (4.0 / denominator)


def detect_dominant_time_signature(
    beat_times_seconds: np.ndarray,
    downbeat_times_seconds: np.ndarray,
    default_time_signature: str = "4/4",
) -> str:
    """Infer dominant meter from beat/downbeat intervals and lock it."""
    if beat_times_seconds.size < 4 or downbeat_times_seconds.size < 2:
        return default_time_signature

    beats_per_bar_estimates: list[int] = []
    for idx in range(len(downbeat_times_seconds) - 1):
        start_t = float(downbeat_times_seconds[idx])
        end_t = float(downbeat_times_seconds[idx + 1])
        count = int(np.sum((beat_times_seconds >= start_t - 0.05) & (beat_times_seconds < end_t - 0.05)))
        if 2 <= count <= 8:
            beats_per_bar_estimates.append(count)

    if not beats_per_bar_estimates:
        return default_time_signature

    median_beats = float(np.median(beats_per_bar_estimates))
    if abs(median_beats - 3.0) < 0.4:
        return "3/4"
    if abs(median_beats - 6.0) < 0.5:
        return "6/8"
    return "4/4"


def _seconds_to_quarters(
    time_seconds: float,
    beat_times_seconds: np.ndarray,
    tempo_bpm: float,
) -> float:
    """Convert a timestamp in seconds to quarter-note beats without clamping early notes to 0."""
    if beat_times_seconds.size >= 2:
        beat_indices = np.arange(beat_times_seconds.size, dtype=np.float64)
        avg_beat_sec = float(np.median(np.diff(beat_times_seconds)))
        if avg_beat_sec > 0.0:
            offset_beats = float(beat_times_seconds[0]) / avg_beat_sec
            if time_seconds < float(beat_times_seconds[0]):
                return max(0.0, time_seconds / avg_beat_sec)
            if time_seconds <= float(beat_times_seconds[-1]):
                return float(np.interp(time_seconds, beat_times_seconds, beat_indices) + offset_beats)
            extra_beats = (time_seconds - float(beat_times_seconds[-1])) / avg_beat_sec
            return float(beat_indices[-1] + offset_beats + extra_beats)
    return max(0.0, time_seconds * (tempo_bpm / 60.0))


def detect_key_from_quantized_notes(notes: list[QuantizedNote]) -> int:
    """Analyze the full, un-pruned quantized note stream to determine global key signature sharps."""
    if len(notes) < 3:
        return 0
    full_stream = stream.Stream()
    for item in notes:
        full_stream.append(note.Note(item.pitch_midi, quarterLength=max(0.25, item.duration_quarters)))
    try:
        detected = full_stream.analyze("key")
        return int(detected.sharps)
    except Exception:
        return 0


def _compute_windowed_phase_shifts(
    raw_onsets_quarters: list[float],
    velocities: list[int],
    beats_per_measure: float = 4.0,
    window_bars: int = 8,
) -> tuple[list[float], list[float], float]:
    """Compute per-note 8-bar windowed phase shifts and shifted onsets."""
    if not raw_onsets_quarters:
        return raw_onsets_quarters, [], 0.0

    window_quarters = max(4.0, float(window_bars) * beats_per_measure)
    max_onset = max(raw_onsets_quarters)
    num_windows = max(1, int(math.ceil((max_onset + 1e-6) / window_quarters)))

    window_shifts: dict[int, float] = {}
    for win_idx in range(num_windows):
        win_start = win_idx * window_quarters
        win_end = (win_idx + 1) * window_quarters
        bins: dict[float, int] = {}
        strong_count = 0
        for onset_q, vel in zip(raw_onsets_quarters, velocities):
            if vel < 60 or not (win_start <= onset_q < win_end):
                continue
            phase = onset_q % 1.0
            if phase >= 0.5:
                phase -= 1.0
            bucket = round(phase * 4.0) / 4.0
            bins[bucket] = bins.get(bucket, 0) + 1
            strong_count += 1
        if strong_count >= 4 and bins:
            dominant_bucket = max(bins.items(), key=lambda kv: kv[1])[0]
            window_shifts[win_idx] = dominant_bucket if abs(dominant_bucket) >= 0.125 else 0.0
        else:
            window_shifts[win_idx] = 0.0

    shifted: list[float] = []
    per_note_shifts: list[float] = []
    for onset_q in raw_onsets_quarters:
        win_idx = min(num_windows - 1, max(0, int(onset_q // window_quarters)))
        shift = window_shifts.get(win_idx, 0.0)
        per_note_shifts.append(shift)
        shifted.append(max(0.0, round(onset_q - shift, 6)))

    avg_shift = sum(window_shifts.values()) / float(len(window_shifts))
    return shifted, per_note_shifts, avg_shift


def align_onset_phase_histogram(
    raw_onsets_quarters: list[float],
    velocities: list[int],
    beats_per_measure: float = 4.0,
    window_bars: int = 8,
) -> tuple[list[float], float]:
    """Shift beat grid per 8-bar section by dominant phase error of strong attacks (vel >= 60)."""
    shifted, _, avg_shift = _compute_windowed_phase_shifts(
        raw_onsets_quarters,
        velocities,
        beats_per_measure=beats_per_measure,
        window_bars=window_bars,
    )
    return shifted, avg_shift


def _snap_onset_with_magnetism(onset_quarters: float, grid_step: float) -> float:
    """Snap onset onto 16th/8th/beat grid with gentle beat magnetism."""
    nearest_beat = round(onset_quarters)
    if abs(onset_quarters - nearest_beat) <= 0.12:
        return max(0.0, float(nearest_beat))
    nearest_half_beat = round(onset_quarters * 2.0) / 2.0
    if abs(onset_quarters - nearest_half_beat) <= 0.10:
        return max(0.0, float(nearest_half_beat))
    return max(0.0, round(onset_quarters / grid_step) * grid_step)


def quantize_transcription(
    transcription: TranscriptionResult,
    config: ConverterConfig | None = None,
) -> QuantizedTimeline:
    """Snap raw transcription note events onto a clean musical grid with locked meter."""
    active_config = config or ConverterConfig()
    if not transcription.notes:
        raise ValueError("Cannot quantize an empty transcription (no notes detected).")

    time_sig_str = (
        detect_dominant_time_signature(
            transcription.beat_times_seconds,
            transcription.downbeat_times_seconds,
            default_time_signature=active_config.default_time_signature,
        )
        if active_config.lock_dominant_time_signature
        else active_config.default_time_signature
    )
    beats_per_measure = parse_beats_per_measure(time_sig_str)
    grid_step = 1.0 / float(active_config.quantize_grid_divisions_per_quarter)

    # First pass: convert raw timestamps to continuous quarter-notes and align phase histogram
    continuous_onsets_q: list[float] = [
        _seconds_to_quarters(raw.start_seconds, transcription.beat_times_seconds, transcription.tempo_bpm)
        for raw in transcription.notes
    ]
    velocities = [raw.velocity for raw in transcription.notes]
    shift_ok, _ = should_apply_phase_shift(continuous_onsets_q, velocities, config=active_config)
    if shift_ok:
        aligned_onsets_q, per_note_shifts, avg_phase_shift = _compute_windowed_phase_shifts(
            continuous_onsets_q,
            velocities,
            beats_per_measure=beats_per_measure,
            window_bars=8,
        )
    else:
        aligned_onsets_q = list(continuous_onsets_q)
        per_note_shifts = [0.0] * len(continuous_onsets_q)
        avg_phase_shift = 0.0

    # Per-beat error-minimizing grid selection (8th vs 16th vs optional triplet)
    beat_grid_map: dict[int, float] = {}
    onsets_by_beat: dict[int, list[float]] = {}
    for q in aligned_onsets_q:
        onsets_by_beat.setdefault(int(math.floor(q)), []).append(q)
    for b_idx, b_onsets in onsets_by_beat.items():
        beat_grid_map[b_idx] = select_beat_grid(b_onsets, transcription.tempo_bpm, config=active_config)

    raw_onsets_q: list[float] = [
        _snap_onset_with_magnetism(onset_q, beat_grid_map.get(int(math.floor(onset_q)), grid_step))
        for onset_q in aligned_onsets_q
    ]
    sorted_unique_onsets = sorted(set(raw_onsets_q))
    sixteenth_run_onsets: set[float] = set()
    consecutive_short_gaps: list[int] = []
    for idx in range(len(sorted_unique_onsets) - 1):
        gap = sorted_unique_onsets[idx + 1] - sorted_unique_onsets[idx]
        if 0.10 <= gap <= 0.30:
            consecutive_short_gaps.append(idx)
        else:
            if len(consecutive_short_gaps) >= 3:
                for g_idx in consecutive_short_gaps:
                    sixteenth_run_onsets.add(sorted_unique_onsets[g_idx])
                    sixteenth_run_onsets.add(sorted_unique_onsets[g_idx + 1])
            consecutive_short_gaps = []
    if len(consecutive_short_gaps) >= 3:
        for g_idx in consecutive_short_gaps:
            sixteenth_run_onsets.add(sorted_unique_onsets[g_idx])
            sixteenth_run_onsets.add(sorted_unique_onsets[g_idx + 1])

    dedup_map: dict[tuple[int, float, str], QuantizedNote] = {}
    max_end_quarters = 0.0

    for raw, snapped_onset, note_phase_shift in zip(transcription.notes, raw_onsets_q, per_note_shifts):
        end_q = max(
            snapped_onset + grid_step,
            _seconds_to_quarters(
                raw.end_seconds,
                transcription.beat_times_seconds,
                transcription.tempo_bpm,
            ) - note_phase_shift,
        )
        raw_dur = max(0.25, end_q - snapped_onset)
        # Default to 8th-note (0.5) duration grid unless part of 2+ consecutive 16th notes
        if snapped_onset in sixteenth_run_onsets and raw_dur < 0.40:
            duration_q = 0.25
        else:
            duration_q = max(0.5, round(raw_dur * 2.0) / 2.0)

        snapped_onset = round(snapped_onset, 6)
        duration_q = round(duration_q, 6)

        max_end_quarters = max(max_end_quarters, snapped_onset + duration_q)
        key = (raw.pitch_midi, snapped_onset, raw.source_stem)
        existing = dedup_map.get(key)
        if existing is None or raw.velocity > existing.velocity or duration_q > existing.duration_quarters:
            dedup_map[key] = QuantizedNote(
                pitch_midi=raw.pitch_midi,
                onset_quarters=snapped_onset,
                duration_quarters=duration_q,
                velocity=raw.velocity,
                source_stem=raw.source_stem,
            )

    quantized_notes = sorted(
        dedup_map.values(),
        key=lambda note: (note.onset_quarters, note.pitch_midi),
    )
    # Trim leading all-rest measures so measure 1 starts where the music starts
    earliest_bar = 0
    if quantized_notes:
        earliest_bar = int(quantized_notes[0].onset_quarters // beats_per_measure)
        if earliest_bar > 0:
            shift_q = earliest_bar * beats_per_measure
            quantized_notes = [
                QuantizedNote(
                    pitch_midi=n.pitch_midi,
                    onset_quarters=round(n.onset_quarters - shift_q, 6),
                    duration_quarters=n.duration_quarters,
                    velocity=n.velocity,
                    source_stem=n.source_stem,
                )
                for n in quantized_notes
            ]
            max_end_quarters = max(0.0, max_end_quarters - shift_q)

    total_measures = max(1, int(math.ceil(max_end_quarters / beats_per_measure)))
    detected_sharps = detect_key_from_quantized_notes(quantized_notes)
    return QuantizedTimeline(
        notes=quantized_notes,
        tempo_bpm=transcription.tempo_bpm,
        time_signature_str=time_sig_str,
        beats_per_measure=beats_per_measure,
        total_measures=total_measures,
        detected_key_sharps=detected_sharps,
        leading_bars_trimmed=earliest_bar,
        phase_shift_quarters=avg_phase_shift,
    )


def select_beat_grid(
    onsets_in_beat_q: list[float],
    tempo_bpm: float,
    config: ConverterConfig | None = None,
) -> float:
    """Select 8th (0.5q), 16th (0.25q), or optional triplet (1/3 q) grid per beat (FR-5.3)."""
    active_config = config or ConverterConfig()
    if not onsets_in_beat_q:
        return 0.5
    beat_ms = 60_000.0 / max(30.0, float(tempo_bpm))

    def _mean_residual_ms(step_q: float) -> float:
        errs = [abs(q - round(q / step_q) * step_q) * beat_ms for q in onsets_in_beat_q]
        return float(sum(errs) / len(errs))

    err_8th = _mean_residual_ms(0.5)
    err_16th = _mean_residual_ms(0.25)
    best_step = 0.5
    best_err = err_8th

    if (err_8th - err_16th) >= active_config.sixteenth_error_gain_ms:
        best_step = 0.25
        best_err = err_16th

    if active_config.enable_tuplets:
        err_triplet = _mean_residual_ms(1.0 / 3.0)
        if (best_err - err_triplet) >= active_config.sixteenth_error_gain_ms:
            best_step = 1.0 / 3.0

    return best_step


def should_apply_phase_shift(
    raw_onsets_q: list[float],
    velocities: list[int],
    config: ConverterConfig | None = None,
) -> tuple[bool, float]:
    """Check whether strong onsets agree on a directional phase shift within tolerance (FR-5.5)."""
    active_config = config or ConverterConfig()
    strong_offsets: list[float] = []
    for onset, vel in zip(raw_onsets_q, velocities):
        if vel >= active_config.phase_align_strong_velocity:
            frac = onset - math.floor(onset)
            signed = frac if frac <= 0.5 else frac - 1.0
            if abs(signed) <= active_config.phase_align_max_shift_quarters + 1e-6:
                strong_offsets.append(signed)

    if len(strong_offsets) < 3:
        return False, 0.0

    pos_count = sum(1 for d in strong_offsets if d > 1e-4)
    neg_count = sum(1 for d in strong_offsets if d < -1e-4)
    dominant = max(pos_count, neg_count)
    agreement = dominant / float(len(strong_offsets))
    if agreement < active_config.phase_align_min_agreement:
        return False, 0.0

    median_shift = float(np.median(strong_offsets))
    return True, -median_shift

