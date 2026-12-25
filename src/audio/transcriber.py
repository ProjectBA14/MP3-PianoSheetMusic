"""Automatic Music Transcription (AMT) with basic-pitch / piano_transcription_inference and DSP fallback."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import pretty_midi

from src.audio.separator import StemBundle, load_audio_mono, validate_audio_path
from src.config import ConverterConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RawNoteEvent:
    """A raw transcribed MIDI note event with continuous timestamps in seconds."""

    pitch_midi: int
    start_seconds: float
    end_seconds: float
    velocity: int
    source_stem: str = "full_mix"

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


@dataclass(frozen=True)
class PedalEvent:
    """A sustain pedal (CC64) press/release interval in seconds."""

    start_seconds: float
    end_seconds: float
    value: int = 127


@dataclass
class TranscriptionResult:
    """Output of audio-to-MIDI transcription plus extracted beat/chroma/pedal metadata."""

    notes: list[RawNoteEvent]
    tempo_bpm: float
    beat_times_seconds: np.ndarray
    downbeat_times_seconds: np.ndarray
    pedal_events: list[PedalEvent] = field(default_factory=list)
    audio_chroma: np.ndarray | None = None
    chroma_frame_times_seconds: np.ndarray | None = None
    backend_used: str = "librosa_cqt_fallback"


def _extract_audio_features(
    waveform: np.ndarray,
    sample_rate_hz: int,
    default_tempo_bpm: float = 120.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract tempo, beat times, downbeat estimates, and CQT chromagram."""
    hop_length = 512
    tempo_raw, beat_frames = librosa.beat.beat_track(
        y=waveform,
        sr=sample_rate_hz,
        hop_length=hop_length,
    )
    tempo_scalar = float(np.atleast_1d(tempo_raw)[0]) if np.size(tempo_raw) > 0 else default_tempo_bpm
    if tempo_scalar > 135.0:
        tempo_scalar /= 2.0
    if not (30.0 <= tempo_scalar <= 240.0):
        tempo_scalar = default_tempo_bpm

    beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate_hz, hop_length=hop_length)
    if beat_times.size < 4:
        duration_sec = len(waveform) / float(sample_rate_hz)
        beat_period = 60.0 / tempo_scalar
        beat_times = np.arange(0.0, max(duration_sec, beat_period), beat_period, dtype=np.float64)

    downbeat_times = beat_times[::4] if beat_times.size >= 4 else beat_times[:1]
    chroma = librosa.feature.chroma_cqt(y=waveform, sr=sample_rate_hz, hop_length=hop_length)
    chroma_times = librosa.frames_to_time(
        np.arange(chroma.shape[1]),
        sr=sample_rate_hz,
        hop_length=hop_length,
    )
    return tempo_scalar, beat_times, downbeat_times, chroma, chroma_times


def _transcribe_with_basic_pitch(audio_path: Path, source_stem: str) -> list[RawNoteEvent] | None:
    """Attempt transcription with Spotify's basic-pitch; return None if unavailable."""
    try:
        from basic_pitch.inference import predict
    except ImportError:
        return None

    try:
        _, _, note_events = predict(
            str(audio_path),
            onset_threshold=0.35,
            frame_threshold=0.25,
        )
        results: list[RawNoteEvent] = []
        for start_sec, end_sec, pitch_midi, amplitude, _ in note_events:
            velocity = int(np.clip(round(float(amplitude) * 127.0), 20, 127))
            results.append(
                RawNoteEvent(
                    pitch_midi=int(pitch_midi),
                    start_seconds=float(start_sec),
                    end_seconds=float(end_sec),
                    velocity=velocity,
                    source_stem=source_stem,
                )
            )
        return results
    except Exception as exc:
        logger.warning("basic-pitch failed on %s (%s); falling back.", audio_path, exc)
        return None


BYTEDANCE_CHECKPOINT_URL = (
    "https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
)


def _ensure_bytedance_checkpoint() -> Path:
    """Download the ByteDance piano transcription checkpoint natively on Windows if missing."""
    ckpt_dir = Path.home() / "piano_transcription_inference_data"
    ckpt_path = ckpt_dir / "note_F1=0.9677_pedal_F1=0.9186.pth"
    if ckpt_path.is_file() and ckpt_path.stat().st_size > 10_000_000:
        return ckpt_path

    import requests

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Transcriber] Downloading ByteDance PianoTranscription checkpoint to {ckpt_path} ...")
    with requests.get(BYTEDANCE_CHECKPOINT_URL, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        tmp_path = ckpt_path.with_suffix(".tmp")
        with tmp_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
        tmp_path.replace(ckpt_path)
    return ckpt_path


def _extract_pedal_events(pm: pretty_midi.PrettyMIDI) -> list[PedalEvent]:
    """Extract CC64 sustain pedal intervals from a PrettyMIDI object."""
    events: list[PedalEvent] = []
    for inst in pm.instruments:
        cc64 = sorted((cc for cc in inst.control_changes if cc.number == 64), key=lambda c: c.time)
        pedal_down_time: float | None = None
        pedal_val = 127
        for cc in cc64:
            if cc.value >= 64 and pedal_down_time is None:
                pedal_down_time = float(cc.time)
                pedal_val = int(cc.value)
            elif cc.value < 64 and pedal_down_time is not None:
                if float(cc.time) > pedal_down_time + 0.05:
                    events.append(PedalEvent(pedal_down_time, float(cc.time), pedal_val))
                pedal_down_time = None
    return events


def _audio_cache_hash(audio_path: Path) -> str:
    stat = audio_path.stat()
    hasher = hashlib.sha256()
    hasher.update(f"{audio_path.name}:{stat.st_size}".encode())
    with audio_path.open("rb") as handle:
        hasher.update(handle.read(65536))
    return hasher.hexdigest()[:16]


def _save_raw_cache(
    cache_dir: Path,
    audio_hash: str,
    notes: list[RawNoteEvent],
    pedal_events: list[PedalEvent],
    tempo_bpm: float,
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    audio_chroma: np.ndarray | None,
    chroma_times: np.ndarray | None,
    backend_used: str,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_mid_path = cache_dir / f"{audio_hash}_raw.mid"
    pedal_json_path = cache_dir / f"{audio_hash}_pedal.json"
    feat_npz_path = cache_dir / f"{audio_hash}_features.npz"

    pm = raw_notes_to_pretty_midi(notes, tempo_bpm=tempo_bpm)
    if pm.instruments and pedal_events:
        for pe in pedal_events:
            pm.instruments[0].control_changes.append(pretty_midi.ControlChange(64, pe.value, pe.start_seconds))
            pm.instruments[0].control_changes.append(pretty_midi.ControlChange(64, 0, pe.end_seconds))
    pm.write(str(raw_mid_path))

    pedal_json_path.write_text(
        json.dumps(
            {
                "backend_used": backend_used,
                "tempo_bpm": tempo_bpm,
                "pedal_events": [
                    {"start": pe.start_seconds, "end": pe.end_seconds, "value": pe.value}
                    for pe in pedal_events
                ],
            }
        ),
        encoding="utf-8",
    )
    np.savez_compressed(
        str(feat_npz_path),
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        audio_chroma=audio_chroma if audio_chroma is not None else np.zeros((12, 0), dtype=np.float32),
        chroma_times=chroma_times if chroma_times is not None else np.zeros(0, dtype=np.float32),
    )


def _load_raw_cache(cache_dir: Path, audio_hash: str, source_stem: str) -> TranscriptionResult | None:
    raw_mid_path = cache_dir / f"{audio_hash}_raw.mid"
    pedal_json_path = cache_dir / f"{audio_hash}_pedal.json"
    feat_npz_path = cache_dir / f"{audio_hash}_features.npz"
    if not (raw_mid_path.is_file() and pedal_json_path.is_file() and feat_npz_path.is_file()):
        return None

    pm = pretty_midi.PrettyMIDI(str(raw_mid_path))
    notes: list[RawNoteEvent] = []
    for inst in pm.instruments:
        for n in inst.notes:
            notes.append(
                RawNoteEvent(
                    pitch_midi=int(n.pitch),
                    start_seconds=float(n.start),
                    end_seconds=float(n.end),
                    velocity=int(n.velocity),
                    source_stem=source_stem,
                )
            )
    meta = json.loads(pedal_json_path.read_text(encoding="utf-8"))
    pedal_events = [
        PedalEvent(float(p["start"]), float(p["end"]), int(p["value"]))
        for p in meta.get("pedal_events", [])
    ]
    feats = np.load(str(feat_npz_path))
    chroma = feats["audio_chroma"]
    chroma_times = feats["chroma_times"]
    print(f"[Transcriber] Loaded cached raw MIDI ({len(notes)} notes, {len(pedal_events)} pedal events) from {raw_mid_path}")
    return TranscriptionResult(
        notes=sorted(notes, key=lambda n: (n.start_seconds, n.pitch_midi)),
        tempo_bpm=float(meta["tempo_bpm"]),
        beat_times_seconds=feats["beat_times"],
        downbeat_times_seconds=feats["downbeat_times"],
        pedal_events=pedal_events,
        audio_chroma=chroma if chroma.shape[1] > 0 else None,
        chroma_frame_times_seconds=chroma_times if chroma_times.size > 0 else None,
        backend_used=f"{meta.get('backend_used', 'cached')}_cached",
    )


def _transcribe_with_bytedance_piano(
    waveform: np.ndarray,
    sample_rate_hz: int,
    source_stem: str,
    temp_dir: Path,
) -> tuple[list[RawNoteEvent], list[PedalEvent]] | None:
    """Transcribe piano audio using ByteDance's PyTorch piano_transcription_inference model."""
    try:
        from piano_transcription_inference import PianoTranscription
    except ImportError as exc:
        logger.warning("piano_transcription_inference import failed: %s", exc)
        return None

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))
    ckpt_path = _ensure_bytedance_checkpoint()
    print(f"[Transcriber] Using ByteDance PianoTranscription (device={device})")
    transcriptor = PianoTranscription(device=device, checkpoint_path=str(ckpt_path))
    audio_16k = (
        librosa.resample(waveform, orig_sr=sample_rate_hz, target_sr=16000)
        if sample_rate_hz != 16000
        else waveform
    )
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_mid = temp_dir / f".bytedance_{source_stem}.tmp.mid"
    try:
        with torch.inference_mode():
            transcriptor.transcribe(audio_16k, str(temp_mid))
        pm = pretty_midi.PrettyMIDI(str(temp_mid))
    finally:
        temp_mid.unlink(missing_ok=True)

    results: list[RawNoteEvent] = []
    for instrument in pm.instruments:
        for note in instrument.notes:
            results.append(
                RawNoteEvent(
                    pitch_midi=int(note.pitch),
                    start_seconds=float(note.start),
                    end_seconds=float(note.end),
                    velocity=int(note.velocity),
                    source_stem=source_stem,
                )
            )
    pedal_events = _extract_pedal_events(pm)
    return results, pedal_events


def _transcribe_monophonic_pyin(
    waveform: np.ndarray,
    sample_rate_hz: int,
    source_stem: str,
    fmin_midi: int = 55,
    fmax_midi: int = 84,
) -> list[RawNoteEvent]:
    """Fast monophonic pitch tracking via librosa.pyin for isolated vocals or bass stems."""
    if waveform.size == 0 or float(np.sqrt(np.mean(waveform ** 2))) < 0.004:
        return []

    hop_length = 512
    fmin_hz = float(librosa.midi_to_hz(fmin_midi))
    fmax_hz = float(librosa.midi_to_hz(fmax_midi))
    f0, voiced_flag, voiced_prob = librosa.pyin(
        waveform,
        fmin=fmin_hz,
        fmax=fmax_hz,
        sr=sample_rate_hz,
        hop_length=hop_length,
    )
    rms = librosa.feature.rms(y=waveform, hop_length=hop_length)[0]
    rms_peak = float(np.max(rms)) if rms.size > 0 else 1.0
    if rms_peak <= 1e-6:
        return []

    frame_times = librosa.frames_to_time(np.arange(len(f0)), sr=sample_rate_hz, hop_length=hop_length)
    notes: list[RawNoteEvent] = []
    cur_pitch: int | None = None
    cur_start: float = 0.0
    cur_vels: list[int] = []

    def _flush(end_t: float) -> None:
        nonlocal cur_pitch, cur_vels
        if cur_pitch is not None and (end_t - cur_start) >= 0.06:
            avg_vel = int(np.clip(round(sum(cur_vels) / max(1, len(cur_vels))), 45, 115))
            notes.append(
                RawNoteEvent(
                    pitch_midi=cur_pitch,
                    start_seconds=cur_start,
                    end_seconds=end_t,
                    velocity=avg_vel,
                    source_stem=source_stem,
                )
            )
        cur_pitch = None
        cur_vels = []

    for idx, (freq, is_voiced, prob) in enumerate(zip(f0, voiced_flag, voiced_prob)):
        t = float(frame_times[idx])
        if not is_voiced or np.isnan(freq) or float(prob) < 0.35:
            _flush(t)
            continue
        midi_pitch = int(round(float(librosa.hz_to_midi(freq))))
        frame_rms = float(rms[idx]) if idx < len(rms) else 0.0
        vel = int(np.clip(round((frame_rms / rms_peak) * 65.0 + 48.0), 45, 115))
        if midi_pitch != cur_pitch:
            _flush(t)
            cur_pitch = midi_pitch
            cur_start = t
        cur_vels.append(vel)

    if len(frame_times) > 0:
        _flush(float(frame_times[-1]))
    return notes


def try_load_cached_transcription(
    audio_path: Path,
    config: ConverterConfig | None = None,
    prefer_full_mix: bool = False,
) -> TranscriptionResult | None:
    """Fast cache-first lookup to skip audio decode and HPSS when raw MIDI is already cached."""
    active_config = config or ConverterConfig()
    if active_config.retranscribe:
        return None
    validated_path = validate_audio_path(audio_path)
    audio_hash = _audio_cache_hash(validated_path)
    if prefer_full_mix:
        return _load_raw_cache(active_config.raw_midi_cache_directory, f"{audio_hash}_fullmix", source_stem="full_mix")
    return _load_raw_cache(active_config.raw_midi_cache_directory, audio_hash, source_stem="piano")


def _transcribe_with_cqt_fallback(
    waveform: np.ndarray,
    sample_rate_hz: int,
    source_stem: str,
    min_midi_pitch: int = 33,
    max_midi_pitch: int = 84,
) -> list[RawNoteEvent]:
    """Deterministic polyphonic CQT + onset segmentation fallback for offline transcription."""
    if waveform.size == 0 or float(np.max(np.abs(waveform))) < 1e-5:
        return []

    hop_length = 512
    n_bins = max_midi_pitch - min_midi_pitch + 1
    fmin = float(librosa.midi_to_hz(min_midi_pitch))
    cqt_mag = np.abs(
        librosa.cqt(
            y=waveform,
            sr=sample_rate_hz,
            hop_length=hop_length,
            fmin=fmin,
            n_bins=n_bins,
            bins_per_octave=12,
        )
    )

    onset_frames = librosa.onset.onset_detect(
        y=waveform,
        sr=sample_rate_hz,
        hop_length=hop_length,
        backtrack=True,
        delta=0.04,
        wait=1,
    )
    total_frames = cqt_mag.shape[1]
    if onset_frames.size == 0:
        onset_frames = np.array([0], dtype=int)
    elif onset_frames[0] > 2:
        onset_frames = np.concatenate(([0], onset_frames))

    boundaries = np.unique(np.append(onset_frames, total_frames))
    global_peak = float(np.max(cqt_mag))
    if global_peak <= 0.0:
        return []

    notes: list[RawNoteEvent] = []
    for idx in range(len(boundaries) - 1):
        start_frame = int(boundaries[idx])
        end_frame = int(boundaries[idx + 1])
        if end_frame <= start_frame:
            continue

        segment = cqt_mag[:, start_frame:end_frame]
        mean_spectrum = np.mean(segment, axis=1)
        seg_peak = float(np.max(mean_spectrum))
        if seg_peak < global_peak * 0.02:
            continue

        start_sec = float(librosa.frames_to_time(start_frame, sr=sample_rate_hz, hop_length=hop_length))
        end_sec = float(librosa.frames_to_time(end_frame, sr=sample_rate_hz, hop_length=hop_length))
        if end_sec - start_sec < 0.04:
            continue

        # Local spectral peak picking (max 6 simultaneous pitches per segment)
        threshold = max(seg_peak * 0.25, global_peak * 0.02)
        candidate_bins: list[tuple[float, int]] = []
        for bin_idx in range(n_bins):
            val = float(mean_spectrum[bin_idx])
            if val < threshold:
                continue
            left_val = float(mean_spectrum[bin_idx - 1]) if bin_idx > 0 else 0.0
            right_val = float(mean_spectrum[bin_idx + 1]) if bin_idx < n_bins - 1 else 0.0
            if val >= left_val and val >= right_val:
                candidate_bins.append((val, bin_idx))

        candidate_bins.sort(reverse=True)
        for val, bin_idx in candidate_bins[:6]:
            pitch_midi = min_midi_pitch + bin_idx
            velocity = int(np.clip(round((val / global_peak) * 95.0 + 32.0), 30, 120))
            notes.append(
                RawNoteEvent(
                    pitch_midi=pitch_midi,
                    start_seconds=start_sec,
                    end_seconds=end_sec,
                    velocity=velocity,
                    source_stem=source_stem,
                )
            )
    return notes


def transcribe_audio_file(
    audio_path: Path,
    config: ConverterConfig | None = None,
    source_stem: str = "full_mix",
) -> TranscriptionResult:
    """Transcribe a single audio file into raw MIDI events and rhythmic/chroma features."""
    active_config = config or ConverterConfig()
    validated_path = validate_audio_path(audio_path)
    audio_hash = _audio_cache_hash(validated_path)

    if not active_config.retranscribe:
        cached = _load_raw_cache(active_config.raw_midi_cache_directory, audio_hash, source_stem=source_stem)
        if cached is not None:
            return cached

    waveform, loaded_sr = load_audio_mono(validated_path, sample_rate_hz=active_config.sample_rate_hz)

    tempo_bpm, beat_times, downbeat_times, chroma, chroma_times = _extract_audio_features(
        waveform,
        loaded_sr,
        default_tempo_bpm=active_config.default_tempo_bpm,
    )

    notes: list[RawNoteEvent] | None = None
    pedal_events: list[PedalEvent] = []
    backend_used = "librosa_cqt_fallback"

    if active_config.audio_mode in ("solo_piano", "auto") or source_stem == "piano":
        try:
            bd_out = _transcribe_with_bytedance_piano(
                waveform,
                loaded_sr,
                source_stem=source_stem,
                temp_dir=validated_path.parent,
            )
            if bd_out is not None:
                notes, pedal_events = bd_out
                backend_used = "piano_transcription_inference"
        except Exception as exc:
            logger.warning("ByteDance PianoTranscription failed (%s); trying basic-pitch.", exc)

    if notes is None:
        notes = _transcribe_with_basic_pitch(validated_path, source_stem)
        if notes is not None:
            print("[Transcriber] Using BasicPitch ONNX/TF")
            backend_used = "basic_pitch"

    if notes is None:
        if not active_config.allow_cqt_fallback:
            raise RuntimeError(
                "No neural transcription backend succeeded (piano_transcription_inference / basic_pitch). "
                "Set allow_cqt_fallback=True only for offline synthetic tests."
            )
        notes = _transcribe_with_cqt_fallback(
            waveform,
            loaded_sr,
            source_stem=source_stem,
            min_midi_pitch=active_config.min_piano_midi_pitch,
            max_midi_pitch=active_config.max_piano_midi_pitch,
        )

    if backend_used in ("piano_transcription_inference", "basic_pitch"):
        _save_raw_cache(
            cache_dir=active_config.raw_midi_cache_directory,
            audio_hash=audio_hash,
            notes=notes,
            pedal_events=pedal_events,
            tempo_bpm=tempo_bpm,
            beat_times=beat_times,
            downbeat_times=downbeat_times,
            audio_chroma=chroma,
            chroma_times=chroma_times,
            backend_used=backend_used,
        )

    return TranscriptionResult(
        notes=sorted(notes, key=lambda n: (n.start_seconds, n.pitch_midi)),
        tempo_bpm=tempo_bpm,
        beat_times_seconds=beat_times,
        downbeat_times_seconds=downbeat_times,
        pedal_events=pedal_events,
        audio_chroma=chroma,
        chroma_frame_times_seconds=chroma_times,
        backend_used=backend_used,
    )


def transcribe_stem_bundle(
    stem_bundle: StemBundle,
    config: ConverterConfig | None = None,
) -> TranscriptionResult:
    """Transcribe isolated stems: pyin for vocals/bass, single ByteDance pass for piano only."""
    active_config = config or ConverterConfig()
    audio_hash = _audio_cache_hash(stem_bundle.source_audio_path)
    fullmix_key = f"{audio_hash}_fullmix"

    if not active_config.retranscribe:
        cached = _load_raw_cache(active_config.raw_midi_cache_directory, fullmix_key, source_stem="full_mix")
        if cached is not None:
            return cached

    mix_waveform, loaded_sr = load_audio_mono(
        stem_bundle.source_audio_path,
        sample_rate_hz=active_config.sample_rate_hz,
    )
    tempo_bpm, beat_times, downbeat_times, chroma, chroma_times = _extract_audio_features(
        mix_waveform,
        loaded_sr,
        default_tempo_bpm=active_config.default_tempo_bpm,
    )

    if active_config.audio_mode == "solo_piano":
        solo_result = transcribe_audio_file(
            stem_bundle.source_audio_path,
            config=active_config,
            source_stem="piano",
        )
        return TranscriptionResult(
            notes=solo_result.notes,
            tempo_bpm=tempo_bpm,
            beat_times_seconds=beat_times,
            downbeat_times_seconds=downbeat_times,
            pedal_events=solo_result.pedal_events,
            audio_chroma=chroma,
            chroma_frame_times_seconds=chroma_times,
            backend_used=solo_result.backend_used,
        )

    all_notes: list[RawNoteEvent] = []
    pedal_events: list[PedalEvent] = []
    backends: set[str] = set()

    # 1. Monophonic pyin on vocals (RH melody) & bass (LH bassline)
    for stem_name, fmin_m, fmax_m in (("vocals", 55, 84), ("bass", 28, 48)):
        stem_path = stem_bundle.stems.get(stem_name)
        if stem_path is None or not stem_path.exists():
            continue
        stem_wav, stem_sr = load_audio_mono(stem_path, sample_rate_hz=active_config.sample_rate_hz)
        stem_notes = _transcribe_monophonic_pyin(stem_wav, stem_sr, stem_name, fmin_midi=fmin_m, fmax_midi=fmax_m)
        if stem_notes:
            all_notes.extend(stem_notes)
            backends.add("pyin")
            print(f"[Transcriber] pyin extracted {len(stem_notes)} notes from '{stem_name}' stem")

    # 2. Run ByteDance PianoTranscription AT MOST ONCE, strictly on a real isolated piano stem
    piano_path = stem_bundle.stems.get("piano")
    if stem_bundle.used_demucs and piano_path is not None and piano_path.exists():
        piano_wav, piano_sr = load_audio_mono(piano_path, sample_rate_hz=active_config.sample_rate_hz)
        piano_rms = float(np.sqrt(np.mean(piano_wav ** 2))) if piano_wav.size > 0 else 0.0
        if piano_rms >= 0.008:
            try:
                bd_out = _transcribe_with_bytedance_piano(
                    piano_wav,
                    piano_sr,
                    source_stem="piano",
                    temp_dir=piano_path.parent,
                )
                if bd_out is not None:
                    piano_notes, pedal_events = bd_out
                    all_notes.extend(piano_notes)
                    backends.add("piano_transcription_inference")
            except Exception as exc:
                logger.warning("ByteDance on isolated piano stem failed (%s).", exc)

    if not all_notes:
        fallback_notes = _transcribe_with_cqt_fallback(
            mix_waveform,
            loaded_sr,
            source_stem="full_mix",
            min_midi_pitch=active_config.min_piano_midi_pitch,
            max_midi_pitch=active_config.max_piano_midi_pitch,
        )
        all_notes = fallback_notes
        backends.add("librosa_cqt_fallback")

    backend_str = "+".join(sorted(backends)) if backends else "pyin"
    _save_raw_cache(
        cache_dir=active_config.raw_midi_cache_directory,
        audio_hash=fullmix_key,
        notes=all_notes,
        pedal_events=pedal_events,
        tempo_bpm=tempo_bpm,
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        audio_chroma=chroma,
        chroma_times=chroma_times,
        backend_used=backend_str,
    )

    return TranscriptionResult(
        notes=sorted(all_notes, key=lambda n: (n.start_seconds, n.pitch_midi)),
        tempo_bpm=tempo_bpm,
        beat_times_seconds=beat_times,
        downbeat_times_seconds=downbeat_times,
        pedal_events=pedal_events,
        audio_chroma=chroma,
        chroma_frame_times_seconds=chroma_times,
        backend_used=backend_str,
    )


def raw_notes_to_pretty_midi(notes: list[RawNoteEvent], tempo_bpm: float = 120.0) -> pretty_midi.PrettyMIDI:
    """Convert RawNoteEvent objects into a PrettyMIDI container."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo_bpm)
    piano_program = pretty_midi.instrument_name_to_program("Acoustic Grand Piano")
    instrument = pretty_midi.Instrument(program=piano_program, name="Piano")
    for event in notes:
        if event.end_seconds <= event.start_seconds:
            continue
        instrument.notes.append(
            pretty_midi.Note(
                velocity=int(np.clip(event.velocity, 1, 127)),
                pitch=int(np.clip(event.pitch_midi, 21, 108)),
                start=float(max(0.0, event.start_seconds)),
                end=float(event.end_seconds),
            )
        )
    pm.instruments.append(instrument)
    return pm
