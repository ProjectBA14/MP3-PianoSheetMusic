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


def is_solo_piano_track(audio_path: Path, sample_rate_hz: int = 22050) -> bool:
    """Auto-detect whether an audio track is solo piano using filename hints and HPSS ratio."""
    lower_name = audio_path.name.lower()
    if any(hint in lower_name for hint in ("[piano]", "solo piano", "piano cover", "piano version")):
        return True

    waveform, loaded_sr = load_audio_mono(audio_path, sample_rate_hz=sample_rate_hz)
    if waveform.size == 0:
        return False
    # Analyze up to the first 45 seconds for fast HPSS harmonic-to-percussive ratio
    max_samples = min(waveform.size, loaded_sr * 45)
    harmonic, percussive = librosa.effects.hpss(waveform[:max_samples])
    harm_rms = float(np.sqrt(np.mean(harmonic ** 2)))
    perc_rms = float(np.sqrt(np.mean(percussive ** 2)))
    return (harm_rms / (perc_rms + 1e-9)) >= 2.2


def load_audio_mono(audio_path: Path, sample_rate_hz: int = 22050) -> tuple[np.ndarray, int]:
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
    demucs_stems = _separate_with_demucs(
        validated_path,
        cache_dir,
        active_config.demucs_model_name,
        device,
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
