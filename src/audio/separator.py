"""Audio stem separation using Demucs (htdemucs_6s) with disk caching and DSP fallback."""

from __future__ import annotations

import hashlib
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from src.config import ConverterConfig

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".mp3", ".wav", ".flac", ".ogg", ".m4a"})
STEM_NAMES: tuple[str, ...] = ("vocals", "bass", "other", "piano", "guitar", "drums")


@dataclass(frozen=True)
class StemBundle:
    """Paths to isolated audio stems and metadata."""

    source_audio_path: Path
    stems: dict[str, Path]
    sample_rate_hz: int
    used_demucs: bool
    cache_directory: Path


def validate_audio_path(audio_path: Path) -> Path:
    """Validate that the audio file exists and has a supported extension."""
    resolved_path = Path(audio_path).expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {resolved_path}")
    if resolved_path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio extension '{resolved_path.suffix}'. "
            f"Supported: {sorted(SUPPORTED_AUDIO_EXTENSIONS)}"
        )
    return resolved_path


def detect_compute_device() -> str:
    """Auto-detect CUDA GPU availability, falling back to CPU."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def rms_normalize_dbfs(waveform: np.ndarray, target_dbfs: float = -18.0) -> np.ndarray:
    """RMS-normalize an analysis copy of a waveform to target_dbfs (FR-2.1)."""
    if waveform.size == 0:
        return waveform.astype(np.float32)
    rms = float(np.sqrt(np.mean(waveform.astype(np.float64) ** 2)))
    if rms < 1e-8:
        return waveform.astype(np.float32)
    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = min(20.0, target_rms / rms)
    return np.clip(waveform * gain, -1.0, 1.0).astype(np.float32)


def is_stem_active(stem_rms: float, mix_rms: float, config: ConverterConfig | None = None) -> bool:
    """Scale-invariant mix-relative stem energy gate (FR-2.4)."""
    active_config = config or ConverterConfig()
    if mix_rms <= 1e-9:
        return False
    return (stem_rms / mix_rms) >= active_config.stem_active_ratio


def select_separator_backend(
    config: ConverterConfig | None = None,
    is_cuda: bool | None = None,
) -> str:
    """Hardware-aware SeparatorBackend selection (FR-2.3)."""
    active_config = config or ConverterConfig()
    if active_config.separator_backend != "auto":
        return active_config.separator_backend

    cuda_ok = (detect_compute_device() == "cuda") if is_cuda is None else is_cuda
    if cuda_ok:
        try:
            import audio_separator  # noqa: F401

            return "audio_separator"
        except ImportError:
            logger.warning("audio-separator not installed on GPU; falling back to demucs (%s).", active_config.demucs_model_name)
    try:
        import demucs  # noqa: F401

        return "demucs"
    except ImportError:
        logger.warning("demucs not installed; falling back to hpss stem separation.")
        return "hpss"


def score_solo_piano_confidence(
    waveform: np.ndarray,
    sample_rate_hz: int,
    filename: str = "",
    config: ConverterConfig | None = None,
) -> tuple[bool, float, str]:
    """Multi-feature solo-piano detector returning (is_solo, confidence, reason) (FR-2.2)."""
    active_config = config or ConverterConfig()
    lower_name = filename.lower()
    if any(hint in lower_name for hint in ("[piano]", "solo piano", "piano cover", "piano version")):
        logger.info("Solo-piano filename hint detected in '%s'.", filename)
        return True, 0.95, "filename_hint"

    if waveform.size == 0:
        return False, 0.0, "empty_waveform"

    norm_wave = rms_normalize_dbfs(waveform, target_dbfs=active_config.analysis_target_dbfs)
    max_samples = min(norm_wave.size, sample_rate_hz * 45)
    snippet = norm_wave[:max_samples]

    harmonic, percussive = librosa.effects.hpss(snippet)
    harm_rms = float(np.sqrt(np.mean(harmonic ** 2)))
    perc_rms = float(np.sqrt(np.mean(percussive ** 2)))
    hpss_ratio = harm_rms / (perc_rms + 1e-9)
    hpss_score = float(np.clip((hpss_ratio - 1.0) / max(1.0, active_config.solo_piano_hpss_threshold - 1.0), 0.0, 1.0))

    # Sub-bass energy ratio (< 90 Hz) — pop/rock kick+bass have sustained sub-bass
    sub_bass = _bandpass_filter(snippet, sample_rate_hz, None, 90.0)
    total_rms = float(np.sqrt(np.mean(snippet ** 2))) + 1e-9
    subbass_ratio = float(np.sqrt(np.mean(sub_bass ** 2))) / total_rms
    subbass_score = 1.0 if subbass_ratio <= active_config.solo_piano_subbass_ratio_max else float(
        np.clip(1.0 - (subbass_ratio - active_config.solo_piano_subbass_ratio_max) * 2.5, 0.0, 1.0)
    )

    # Percussive transient periodicity via autocorrelation of percussive onset envelope
    perc_env = librosa.onset.onset_strength(y=percussive, sr=sample_rate_hz)
    periodicity = 0.0
    if perc_env.size > 16 and float(np.std(perc_env)) > 1e-6:
        centered = perc_env - float(np.mean(perc_env))
        acf = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
        if acf[0] > 0:
            acf_norm = acf / acf[0]
            upper = min(len(acf_norm), 80)
            if upper > 10:
                periodicity = float(np.max(acf_norm[10:upper]))
    drum_score = 1.0 if periodicity <= active_config.solo_piano_drum_periodicity_max else float(
        np.clip(1.0 - (periodicity - active_config.solo_piano_drum_periodicity_max) * 1.8, 0.0, 1.0)
    )

    confidence = float(np.clip(0.45 * hpss_score + 0.30 * subbass_score + 0.25 * drum_score, 0.0, 1.0))
    if active_config.solo_piano_confidence_low <= confidence <= active_config.solo_piano_confidence_high:
        logger.warning(
            "Ambiguous solo_piano_confidence=%.2f (hpss=%.2f, subbass=%.2f, drum_per=%.2f). "
            "Consider passing explicit --mode solo_piano or --mode full_mix.",
            confidence,
            hpss_ratio,
            subbass_ratio,
            periodicity,
        )
    return confidence >= 0.55, confidence, f"hpss={hpss_ratio:.2f},subbass={subbass_ratio:.2f},drum={periodicity:.2f}"


def is_solo_piano_track(audio_path: Path, sample_rate_hz: int = 22050, config: ConverterConfig | None = None) -> bool:
    """Auto-detect whether an audio track is solo piano using multi-feature scoring (FR-2.2)."""
    lower_name = audio_path.name.lower()
    if any(hint in lower_name for hint in ("[piano]", "solo piano", "piano cover", "piano version")):
        return True
    waveform, loaded_sr = load_audio_mono(audio_path, sample_rate_hz=sample_rate_hz)
    is_solo, _, _ = score_solo_piano_confidence(waveform, loaded_sr, filename=audio_path.name, config=config)
    return is_solo


def enforce_duration_guardrail(
    waveform: np.ndarray,
    sample_rate_hz: int,
    config: ConverterConfig | None = None,
) -> float:
    """Return audio duration in seconds, raising ValueError if it exceeds max_audio_duration_sec."""
    active_config = config or ConverterConfig()
    duration_sec = float(waveform.size) / float(max(1, sample_rate_hz))
    if not active_config.allow_long_audio and duration_sec > active_config.max_audio_duration_sec:
        raise ValueError(
            f"Audio duration ({duration_sec:.1f}s) exceeds max_audio_duration_sec "
            f"({active_config.max_audio_duration_sec:.1f}s). Pass --force / allow_long_audio=True to override."
        )
    return duration_sec


def load_audio_mono(audio_path: Path, sample_rate_hz: int = 22050, ffmpeg_timeout_sec: int = 120) -> tuple[np.ndarray, int]:
    """Load an audio file as a mono float32 waveform, using ffmpeg fallback if needed."""
    validated_path = validate_audio_path(audio_path)
    try:
        waveform, loaded_sr = librosa.load(str(validated_path), sr=sample_rate_hz, mono=True)
        waveform = waveform.astype(np.float32)
        if waveform.size > 0:
            waveform, _ = librosa.effects.trim(waveform, top_db=30)
        return waveform, int(loaded_sr)
    except Exception as librosa_error:
        # Fallback: decode to temporary WAV via ffmpeg
        temp_wav = validated_path.with_suffix(".decoded_tmp.wav")
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(validated_path),
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate_hz),
                    str(temp_wav),
                ],
                check=True,
                timeout=ffmpeg_timeout_sec,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            waveform, loaded_sr = sf.read(str(temp_wav), dtype="float32")
            return waveform.astype(np.float32), int(loaded_sr)
        except Exception as ffmpeg_error:
            raise RuntimeError(
                f"Failed to decode audio '{validated_path}' via librosa ({librosa_error}) "
                f"and ffmpeg ({ffmpeg_error})"
            ) from ffmpeg_error
        finally:
            if temp_wav.exists():
                temp_wav.unlink(missing_ok=True)


def _compute_cache_key(audio_path: Path, model_name: str, sample_rate_hz: int) -> str:
    """Compute a deterministic cache key from file metadata, header bytes, and model."""
    stat = audio_path.stat()
    hasher = hashlib.sha256()
    hasher.update(f"{audio_path.name}:{stat.st_size}:{model_name}:{sample_rate_hz}".encode())
    with audio_path.open("rb") as handle:
        hasher.update(handle.read(65536))
    return hasher.hexdigest()[:16]


def _bandpass_filter(
    waveform: np.ndarray,
    sample_rate_hz: int,
    low_hz: float | None,
    high_hz: float | None,
) -> np.ndarray:
    """Apply a zero-NaN Butterworth filter for deterministic DSP stem approximation."""
    if waveform.size == 0:
        return waveform
    nyquist_hz = sample_rate_hz / 2.0
    if low_hz is not None and high_hz is not None:
        sos = butter(4, [low_hz / nyquist_hz, min(high_hz, nyquist_hz * 0.95) / nyquist_hz], btype="band", output="sos")
    elif high_hz is not None:
        sos = butter(4, min(high_hz, nyquist_hz * 0.95) / nyquist_hz, btype="low", output="sos")
    elif low_hz is not None:
        sos = butter(4, low_hz / nyquist_hz, btype="high", output="sos")
    else:
        return waveform
    return sosfilt(sos, waveform).astype(np.float32)


def _separate_with_demucs(
    audio_path: Path,
    output_dir: Path,
    model_name: str,
    device: str,
) -> dict[str, Path] | None:
    """Attempt stem separation with Demucs CLI/API; return None if unavailable."""
    try:
        import demucs.separate  # noqa: F401
    except ImportError:
        return None

    try:
        cmd = [
            "python",
            "-m",
            "demucs",
            "-n",
            model_name,
            "-d",
            device,
            "--clip-mode",
            "clamp",
            "-o",
            str(output_dir),
            str(audio_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        track_dir = output_dir / model_name / audio_path.stem
        stems: dict[str, Path] = {}
        for stem_name in STEM_NAMES:
            candidate = track_dir / f"{stem_name}.wav"
            if candidate.exists():
                stems[stem_name] = candidate
        return stems if stems else None
    except Exception as exc:
        logger.warning("Demucs execution failed (%s); falling back to DSP stem separation.", exc)
        return None


def _separate_with_dsp_fallback(
    audio_path: Path,
    output_dir: Path,
    sample_rate_hz: int,
) -> dict[str, Path]:
    """Deterministic HPSS + frequency-band stem separation fallback when Demucs is absent."""
    waveform, loaded_sr = load_audio_mono(audio_path, sample_rate_hz=sample_rate_hz)
    if waveform.size == 0:
        raise ValueError(f"Audio file '{audio_path}' contains zero samples.")

    harmonic, percussive = librosa.effects.hpss(waveform)
    stem_arrays: dict[str, np.ndarray] = {
        "bass": _bandpass_filter(harmonic, loaded_sr, None, 250.0),
        "vocals": _bandpass_filter(harmonic, loaded_sr, 260.0, 3500.0),
        "piano": harmonic.astype(np.float32),
        "guitar": _bandpass_filter(harmonic, loaded_sr, 180.0, 2400.0),
        "other": _bandpass_filter(harmonic, loaded_sr, 250.0, None),
        "drums": percussive.astype(np.float32),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    stem_paths: dict[str, Path] = {}
    for stem_name, stem_audio in stem_arrays.items():
        stem_path = output_dir / f"{stem_name}.wav"
        sf.write(str(stem_path), stem_audio, loaded_sr)
        stem_paths[stem_name] = stem_path
    return stem_paths


def separate_stems(
    audio_path: Path,
    config: ConverterConfig | None = None,
) -> StemBundle:
    """Separate an audio file into stems with disk caching and CPU/GPU auto-detection."""
    active_config = config or ConverterConfig()
    validated_path = validate_audio_path(audio_path)

    cache_key = _compute_cache_key(
        validated_path,
        active_config.demucs_model_name,
        active_config.sample_rate_hz,
    )
    cache_dir = active_config.stem_cache_directory / cache_key
    dsp_dir = cache_dir / "dsp"

    if active_config.use_stem_cache:
        demucs_dir = cache_dir / active_config.demucs_model_name / validated_path.stem
        for candidate_dir, is_demucs in ((demucs_dir, True), (dsp_dir, False)):
            if candidate_dir.exists():
                cached_stems = {
                    name: candidate_dir / f"{name}.wav"
                    for name in STEM_NAMES
                    if (candidate_dir / f"{name}.wav").exists()
                }
                if cached_stems:
                    return StemBundle(
                        source_audio_path=validated_path,
                        stems=cached_stems,
                        sample_rate_hz=active_config.sample_rate_hz,
                        used_demucs=is_demucs,
                        cache_directory=cache_dir,
                    )

    device = detect_compute_device()
    selected_backend = select_separator_backend(active_config, is_cuda=(device == "cuda"))
    logger.info("SeparatorBackend selected: %s (device=%s, model=%s)", selected_backend, device, active_config.demucs_model_name)
    demucs_stems = (
        _separate_with_demucs(
            validated_path,
            cache_dir,
            active_config.demucs_model_name,
            device,
        )
        if selected_backend in ("demucs", "audio_separator")
        else None
    )
    if demucs_stems:
        return StemBundle(
            source_audio_path=validated_path,
            stems=demucs_stems,
            sample_rate_hz=active_config.sample_rate_hz,
            used_demucs=True,
            cache_directory=cache_dir,
        )

    dsp_stems = _separate_with_dsp_fallback(
        validated_path,
        dsp_dir,
        active_config.sample_rate_hz,
    )
    return StemBundle(
        source_audio_path=validated_path,
        stems=dsp_stems,
        sample_rate_hz=active_config.sample_rate_hz,
        used_demucs=False,
        cache_directory=cache_dir,
    )
