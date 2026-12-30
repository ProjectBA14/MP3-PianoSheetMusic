"""Real downbeat, tempo, meter, and anacrusis tracker (SRS v4.0 FR-4)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import librosa
import numpy as np

from src.config import ConverterConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BeatTrackResult:
    """Extracted beats, downbeats, local tempo, inferred meter, and pickup length."""

    beat_times_seconds: np.ndarray
    downbeat_times_seconds: np.ndarray
    tempo_bpm: float
    local_tempos_bpm: np.ndarray
    time_signature: tuple[int, int]
    pickup_quarters: float
    backend_used: str
    downbeat_heuristic: bool


def infer_meter_from_downbeats(
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    default_meter: tuple[int, int] = (4, 4),
) -> tuple[int, int]:
    """Infer time signature (4/4, 3/4, or 6/8) from median inter-downbeat beat count."""
    if beat_times.size < 4 or downbeat_times.size < 2:
        return default_meter

    counts: list[int] = []
    for idx in range(len(downbeat_times) - 1):
        start_t = float(downbeat_times[idx]) - 0.05
        end_t = float(downbeat_times[idx + 1]) - 0.05
        cnt = int(np.sum((beat_times >= start_t) & (beat_times < end_t)))
        if 2 <= cnt <= 8:
            counts.append(cnt)

    if not counts:
        return default_meter

    median_beats = int(round(float(np.median(counts))))
    if median_beats == 3:
        return (3, 4)
    if median_beats == 6:
        return (6, 8)
    if median_beats == 4:
        return (4, 4)
    return default_meter


def detect_pickup_quarters(
    first_note_seconds: float | None,
    downbeat_times: np.ndarray,
    tempo_bpm: float,
    time_signature: tuple[int, int] = (4, 4),
) -> float:
    """Return anacrusis duration in quarter notes when audio starts before downbeat 0."""
    if first_note_seconds is None or downbeat_times.size == 0:
        return 0.0
    first_db = float(downbeat_times[0])
    delta_sec = first_db - float(first_note_seconds)
    if delta_sec <= 0.05:
        return 0.0

    bar_q = float(time_signature[0]) * (4.0 / float(time_signature[1]))
    beat_sec = 60.0 / max(30.0, float(tempo_bpm))
    delta_q = delta_sec / beat_sec
    if 0.25 <= delta_q < bar_q - 0.125:
        return round(delta_q * 2.0) / 2.0
    return 0.0


def _track_with_beat_this(
    waveform: np.ndarray,
    sample_rate_hz: int,
    config: ConverterConfig,
) -> BeatTrackResult | None:
    """Attempt neural beat/downbeat tracking using CPJKU/beat_this."""
    try:
        from beat_this.inference import Audio2Beats
    except ImportError as exc:
        logger.warning("beat_this unavailable (%s); falling back to librosa time-varying beat tracker.", exc)
        return None

    try:
        from pathlib import Path

        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        checkpoint = config.beat_this_checkpoint or ("final0" if device == "cuda" else "small0")
        local_ckpt = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / f"beat_this-{checkpoint}.ckpt"
        ckpt_arg = str(local_ckpt) if local_ckpt.is_file() else checkpoint
        predictor = Audio2Beats(checkpoint_path=ckpt_arg, device=device)
        beats, downbeats = predictor(waveform, sample_rate_hz)
        beat_arr = np.asarray(beats, dtype=np.float64)
        db_arr = np.asarray(downbeats, dtype=np.float64)
        if beat_arr.size < 2:
            logger.warning("beat_this returned fewer than 2 beats; falling back to librosa.")
            return None

        ibis = np.diff(beat_arr)
        ibis = ibis[(ibis > 0.2) & (ibis < 2.0)]
        local_tempos = 60.0 / ibis if ibis.size > 0 else np.array([config.default_tempo_bpm], dtype=np.float64)
        tempo_bpm = float(np.median(local_tempos))
        meter = infer_meter_from_downbeats(beat_arr, db_arr)
        return BeatTrackResult(
            beat_times_seconds=beat_arr,
            downbeat_times_seconds=db_arr if db_arr.size > 0 else beat_arr[:: meter[0]],
            tempo_bpm=tempo_bpm,
            local_tempos_bpm=local_tempos,
            time_signature=meter,
            pickup_quarters=0.0,
            backend_used=f"beat_this_{checkpoint}",
            downbeat_heuristic=False,
        )
    except Exception as exc:
        logger.warning("beat_this failed (%s); falling back to librosa time-varying beat tracker.", exc)
        return None


def _track_with_librosa(
    waveform: np.ndarray,
    sample_rate_hz: int,
    config: ConverterConfig,
) -> BeatTrackResult:
    """Fallback beat tracking using librosa with trim=False and time-varying tempo."""
    hop_length = 512
    onset_env = librosa.onset.onset_strength(y=waveform, sr=sample_rate_hz, hop_length=hop_length)
    tempo_curve = librosa.feature.tempo(onset_envelope=onset_env, sr=sample_rate_hz, hop_length=hop_length, aggregate=None)
    local_tempos = np.asarray(tempo_curve, dtype=np.float64)
    local_tempos = local_tempos[(local_tempos >= 30.0) & (local_tempos <= 240.0)]

    tempo_raw, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sample_rate_hz,
        hop_length=hop_length,
        trim=False,
    )
    tempo_scalar = float(np.atleast_1d(tempo_raw)[0]) if np.size(tempo_raw) > 0 else config.default_tempo_bpm
    if not (30.0 <= tempo_scalar <= 240.0):
        tempo_scalar = config.default_tempo_bpm
    if tempo_scalar > 135.0:
        tempo_scalar /= 2.0

    beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate_hz, hop_length=hop_length).astype(np.float64)
    if beat_times.size < 4:
        duration_sec = float(waveform.size) / float(max(1, sample_rate_hz))
        beat_period = 60.0 / tempo_scalar
        beat_times = np.arange(0.0, max(duration_sec, beat_period), beat_period, dtype=np.float64)

    default_num, default_den = (int(p) for p in config.default_time_signature.split("/", 1))
    downbeat_times = beat_times[::default_num] if beat_times.size >= default_num else beat_times[:1]
    return BeatTrackResult(
        beat_times_seconds=beat_times,
        downbeat_times_seconds=downbeat_times,
        tempo_bpm=tempo_scalar,
        local_tempos_bpm=local_tempos if local_tempos.size > 0 else np.array([tempo_scalar], dtype=np.float64),
        time_signature=(default_num, default_den),
        pickup_quarters=0.0,
        backend_used="librosa_fallback",
        downbeat_heuristic=True,
    )


def track_beats_and_meter(
    waveform: np.ndarray,
    sample_rate_hz: int,
    config: ConverterConfig | None = None,
    first_note_seconds: float | None = None,
) -> BeatTrackResult:
    """Detect beats, downbeats, meter, and pickup length using beat_this or librosa fallback."""
    active_config = config or ConverterConfig()
    result: BeatTrackResult | None = None

    if active_config.beat_tracker_backend in ("auto", "beat_this"):
        result = _track_with_beat_this(waveform, sample_rate_hz, active_config)

    if result is None:
        if active_config.beat_tracker_backend == "beat_this":
            logger.warning("Explicit beat_this backend failed; using librosa fallback.")
        result = _track_with_librosa(waveform, sample_rate_hz, active_config)

    pickup_q = detect_pickup_quarters(
        first_note_seconds=first_note_seconds,
        downbeat_times=result.downbeat_times_seconds,
        tempo_bpm=result.tempo_bpm,
        time_signature=result.time_signature,
    )
    return BeatTrackResult(
        beat_times_seconds=result.beat_times_seconds,
        downbeat_times_seconds=result.downbeat_times_seconds,
        tempo_bpm=result.tempo_bpm,
        local_tempos_bpm=result.local_tempos_bpm,
        time_signature=result.time_signature,
        pickup_quarters=pickup_q,
        backend_used=result.backend_used,
        downbeat_heuristic=result.downbeat_heuristic,
    )
