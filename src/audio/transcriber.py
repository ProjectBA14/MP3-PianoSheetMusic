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
    config: ConverterConfig | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract tempo, beat times, downbeat estimates, and CQT chromagram via beat_tracker."""
    from src.audio.beat_tracker import track_beats_and_meter

    hop_length = 512
    bt_cfg = config or ConverterConfig(default_tempo_bpm=default_tempo_bpm)
    bt_res = track_beats_and_meter(waveform, sample_rate_hz, config=bt_cfg)
    chroma = librosa.feature.chroma_cqt(y=waveform, sr=sample_rate_hz, hop_length=hop_length)
    chroma_times = librosa.frames_to_time(
        np.arange(chroma.shape[1]),
        sr=sample_rate_hz,
        hop_length=hop_length,
    )
    return bt_res.tempo_bpm, bt_res.beat_times_seconds, bt_res.downbeat_times_seconds, chroma, chroma_times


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

    ordered_notes = sorted(
        (n for n in notes if n.end_seconds > n.start_seconds),
        key=lambda n: (n.start_seconds, n.pitch_midi, n.source_stem),
    )
    pm = raw_notes_to_pretty_midi(ordered_notes, tempo_bpm=tempo_bpm)
    if pm.instruments and pedal_events:
        for pe in pedal_events:
            pm.instruments[0].control_changes.append(pretty_midi.ControlChange(64, pe.value, pe.start_seconds))
            pm.instruments[0].control_changes.append(pretty_midi.ControlChange(64, 0, pe.end_seconds))
    pm.write(str(raw_mid_path))

    # Persist per-note source_stem tags alongside exact saved note order
    note_stems_meta = [
        {"p": int(n.pitch_midi), "s": round(float(n.start_seconds), 4), "stem": n.source_stem}
        for n in ordered_notes
    ]
    pedal_json_path.write_text(
        json.dumps(
            {
                "backend_used": backend_used,
                "tempo_bpm": tempo_bpm,
                "pedal_events": [
                    {"start": pe.start_seconds, "end": pe.end_seconds, "value": pe.value}
                    for pe in pedal_events
                ],
                "note_stems": note_stems_meta,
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

    meta = json.loads(pedal_json_path.read_text(encoding="utf-8"))
    stem_lookup: dict[tuple[int, float], str] = {}
    stem_by_pitch: dict[int, list[tuple[float, str]]] = {}
    for entry in meta.get("note_stems", []):
        p_key = int(entry["p"])
        s_val = float(entry["s"])
        st_name = str(entry["stem"])
        stem_lookup[(p_key, round(s_val, 3))] = st_name
        stem_by_pitch.setdefault(p_key, []).append((s_val, st_name))

    pm = pretty_midi.PrettyMIDI(str(raw_mid_path))
    notes: list[RawNoteEvent] = []
    for inst in pm.instruments:
        for n in inst.notes:
            pitch_i = int(n.pitch)
            start_f = float(n.start)
            resolved_stem = stem_lookup.get((pitch_i, round(start_f, 3)))
            if resolved_stem is None:
                candidates = stem_by_pitch.get(pitch_i, [])
                if candidates:
                    best_s, best_stem = min(candidates, key=lambda item: abs(item[0] - start_f))
                    if abs(best_s - start_f) <= 0.025:
                        resolved_stem = best_stem
            if resolved_stem is None:
                resolved_stem = source_stem
            notes.append(
                RawNoteEvent(
                    pitch_midi=pitch_i,
                    start_seconds=start_f,
                    end_seconds=float(n.end),
                    velocity=int(n.velocity),
                    source_stem=resolved_stem,
                )
            )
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

    if active_config.piano_backend == "transkun":
        tk_notes = transcribe_with_transkun(validated_path, source_stem=source_stem)
        if tk_notes is not None:
            notes = tk_notes
            backend_used = "transkun"

    if notes is None and (active_config.audio_mode in ("solo_piano", "auto") or source_stem == "piano"):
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

    from src.audio.separator import is_stem_active

    mix_rms = float(np.sqrt(np.mean(mix_waveform ** 2))) if mix_waveform.size > 0 else 0.0

    # 1. Monophonic hysteresis pyin on vocals (RH melody) & bass (LH bassline)
    for stem_name, fmin_hz, fmax_hz in (
        ("vocals", active_config.pyin_vocal_fmin_hz, active_config.pyin_vocal_fmax_hz),
        ("bass", active_config.pyin_bass_fmin_hz, active_config.pyin_bass_fmax_hz),
    ):
        stem_path = stem_bundle.stems.get(stem_name)
        if stem_path is None or not stem_path.exists():
            continue
        stem_wav, stem_sr = load_audio_mono(stem_path, sample_rate_hz=active_config.sample_rate_hz)
        stem_rms = float(np.sqrt(np.mean(stem_wav ** 2))) if stem_wav.size > 0 else 0.0
        if not is_stem_active(stem_rms, mix_rms, active_config):
            continue
        stem_notes = transcribe_monophonic_pyin_hysteresis(
            stem_wav, stem_sr, source_stem=stem_name, fmin_hz=fmin_hz, fmax_hz=fmax_hz, config=active_config
        )
        gated_notes = apply_two_key_silence_rest_gate(stem_notes, stem_wav, stem_sr, config=active_config)
        if gated_notes:
            all_notes.extend(gated_notes)
            backends.add("pyin_hysteresis")
            print(
                f"[Transcriber] pyin_hysteresis extracted {len(gated_notes)}/{len(stem_notes)} "
                f"tonal notes from '{stem_name}' stem"
            )

    # 2. Polyphonic transcription on 'other' stem (basic-pitch[onnx] preferred, ByteDance fallback)
    other_path = stem_bundle.stems.get("other")
    if other_path is not None and other_path.exists():
        other_wav, other_sr = load_audio_mono(other_path, sample_rate_hz=active_config.sample_rate_hz)
        other_rms = float(np.sqrt(np.mean(other_wav ** 2))) if other_wav.size > 0 else 0.0
        if is_stem_active(other_rms, mix_rms, active_config):
            other_notes: list[RawNoteEvent] | None = _transcribe_with_basic_pitch(other_path, source_stem="other")
            if other_notes is not None:
                backends.add("basic_pitch_other")
                print(f"[Transcriber] basic-pitch extracted {len(other_notes)} raw notes from 'other' stem")
            else:
                logger.warning(
                    "basic-pitch[onnx] unavailable for polyphonic 'other' stem transcription; "
                    "falling back to ByteDance PianoTranscription."
                )
                try:
                    bd_other = _transcribe_with_bytedance_piano(
                        other_wav,
                        other_sr,
                        source_stem="other",
                        temp_dir=other_path.parent,
                    )
                    if bd_other is not None:
                        other_notes, _ = bd_other
                        backends.add("bytedance_other")
                        print(f"[Transcriber] ByteDance extracted {len(other_notes)} raw notes from 'other' stem")
                except Exception as exc:
                    logger.warning("ByteDance on 'other' stem failed (%s).", exc)
                    other_notes = None

            if other_notes:
                gated_other = apply_two_key_silence_rest_gate(other_notes, other_wav, other_sr, config=active_config)
                all_notes.extend(gated_other)
                print(
                    f"[Transcriber] Two-key rest gate kept {len(gated_other)}/{len(other_notes)} "
                    f"tonal notes from 'other' stem"
                )

    # 3. Run ByteDance PianoTranscription on a real isolated piano stem when present and active
    piano_path = stem_bundle.stems.get("piano")
    if stem_bundle.used_demucs and piano_path is not None and piano_path.exists():
        piano_wav, piano_sr = load_audio_mono(piano_path, sample_rate_hz=active_config.sample_rate_hz)
        piano_rms = float(np.sqrt(np.mean(piano_wav ** 2))) if piano_wav.size > 0 else 0.0
        if is_stem_active(piano_rms, mix_rms, active_config):
            try:
                bd_out = _transcribe_with_bytedance_piano(
                    piano_wav,
                    piano_sr,
                    source_stem="piano",
                    temp_dir=piano_path.parent,
                )
                if bd_out is not None:
                    piano_notes, pedal_events = bd_out
                    gated_piano = apply_two_key_silence_rest_gate(piano_notes, piano_wav, piano_sr, config=active_config)
                    all_notes.extend(gated_piano)
                    backends.add("piano_transcription_inference")
                    print(
                        f"[Transcriber] Piano stem kept {len(gated_piano)}/{len(piano_notes)} tonal notes"
                    )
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


def transcribe_monophonic_pyin_hysteresis(
    waveform: np.ndarray,
    sample_rate_hz: int,
    source_stem: str,
    fmin_hz: float,
    fmax_hz: float,
    config: ConverterConfig | None = None,
) -> list[RawNoteEvent]:
    """Transcribe monophonic vocals/bass with hysteresis voicing, median filter & onset splitting (FR-3.2)."""
    from scipy.signal import medfilt

    active_config = config or ConverterConfig()
    if waveform.size == 0:
        return []

    hop_length = 512
    f0, _, voiced_probs = librosa.pyin(
        waveform,
        fmin=fmin_hz,
        fmax=fmax_hz,
        sr=sample_rate_hz,
        hop_length=hop_length,
    )
    if f0 is None or voiced_probs is None or len(f0) == 0:
        return []

    # Median-filter valid f0 contours to suppress vibrato/portamento jitter
    kernel = max(1, active_config.pyin_median_filter_frames | 1)
    midi_raw = np.where(np.isfinite(f0), librosa.hz_to_midi(np.maximum(f0, 1e-3)), np.nan)
    valid_mask = np.isfinite(midi_raw)
    if int(np.sum(valid_mask)) >= kernel:
        filled = np.interp(np.arange(len(midi_raw)), np.flatnonzero(valid_mask), midi_raw[valid_mask])
        smoothed = medfilt(filled, kernel_size=kernel)
        midi_seq = np.where(valid_mask, smoothed, np.nan)
    else:
        midi_seq = midi_raw

    # Backtracked onsets split repeated syllables/plucks on the same pitch
    onset_frames = set(
        int(fr)
        for fr in librosa.onset.onset_detect(y=waveform, sr=sample_rate_hz, hop_length=hop_length, backtrack=True)
    )
    frame_sec = float(hop_length) / float(sample_rate_hz)
    onset_th = active_config.pyin_onset_voiced_prob
    sustain_th = active_config.pyin_sustain_voiced_prob

    events: list[RawNoteEvent] = []
    cur_pitch: int | None = None
    cur_start: float = 0.0
    for idx in range(len(midi_seq)):
        prob = float(voiced_probs[idx]) if np.isfinite(voiced_probs[idx]) else 0.0
        m_val = midi_seq[idx]
        if cur_pitch is None:
            if np.isfinite(m_val) and prob >= onset_th:
                cur_pitch = int(round(float(m_val)))
                cur_start = idx * frame_sec
        else:
            new_pitch = int(round(float(m_val))) if np.isfinite(m_val) else None
            is_onset_split = idx in onset_frames and (idx * frame_sec - cur_start) >= 0.08
            should_end = (new_pitch is None) or (prob < sustain_th) or (new_pitch != cur_pitch) or is_onset_split
            if should_end:
                end_t = idx * frame_sec
                if end_t - cur_start >= 0.06:
                    events.append(RawNoteEvent(cur_pitch, cur_start, end_t, 82, source_stem=source_stem))
                if new_pitch is not None and prob >= onset_th:
                    cur_pitch = new_pitch
                    cur_start = end_t
                else:
                    cur_pitch = None
    if cur_pitch is not None:
        end_t = len(midi_seq) * frame_sec
        if end_t - cur_start >= 0.06:
            events.append(RawNoteEvent(cur_pitch, cur_start, end_t, 82, source_stem=source_stem))
    return events


def deduplicate_seam_notes(
    notes: list[RawNoteEvent],
    tolerance_seconds: float = 0.05,
) -> list[RawNoteEvent]:
    """Deduplicate overlapping seam notes from chunked overlap-add piano transcription (FR-3.1)."""
    ordered = sorted(notes, key=lambda n: (n.start_seconds, n.pitch_midi, -n.velocity))
    kept: list[RawNoteEvent] = []
    for cand in ordered:
        duplicate = False
        for existing in reversed(kept):
            if cand.start_seconds - existing.start_seconds > tolerance_seconds:
                break
            if existing.pitch_midi == cand.pitch_midi and abs(existing.start_seconds - cand.start_seconds) <= tolerance_seconds:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def export_stem_midis(
    notes: list[RawNoteEvent],
    output_dir: Path,
    clean_stem_name: str,
    tempo_bpm: float = 120.0,
) -> dict[str, Path]:
    """Export per-stem MIDIs under <output_dir>/stems/<clean_name>_<stem>.mid (FR-3.4)."""
    from collections import defaultdict

    by_stem: dict[str, list[RawNoteEvent]] = defaultdict(list)
    for n in notes:
        by_stem[n.source_stem].append(n)

    stems_dir = Path(output_dir) / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}
    for stem_name, stem_notes in sorted(by_stem.items()):
        out_path = stems_dir / f"{clean_stem_name}_{stem_name}.mid"
        pm = raw_notes_to_pretty_midi(stem_notes, tempo_bpm=tempo_bpm)
        pm.write(str(out_path))
        exported[stem_name] = out_path
    return exported


def apply_two_key_silence_rest_gate(
    notes: list[RawNoteEvent],
    waveform: np.ndarray,
    sample_rate_hz: int,
    config: ConverterConfig | None = None,
) -> list[RawNoteEvent]:
    """Enforce a two-key silence/rest gate (RMS energy + spectral flatness tonality).

    A note is kept only if at least one frame inside its duration has BOTH:
      1. RMS >= max(rest_gate_abs_rms_floor, rest_gate_rms_ratio * peak_rms)
      2. spectral_flatness <= rest_gate_spectral_flatness_max
    Genuine musical rests and unpitched noise/cymbal bleed remain rests.
    """
    if not notes or waveform.size == 0:
        return []

    active_config = config or ConverterConfig()
    hop_length = 512
    rms = librosa.feature.rms(y=waveform, hop_length=hop_length)[0]
    flatness = librosa.feature.spectral_flatness(y=waveform, hop_length=hop_length)[0]
    if rms.size == 0 or flatness.size == 0:
        return []

    peak_rms = float(np.max(rms))
    if peak_rms <= active_config.rest_gate_abs_rms_floor:
        return []

    rms_thresh = max(active_config.rest_gate_abs_rms_floor, active_config.rest_gate_rms_ratio * peak_rms)
    flat_thresh = active_config.rest_gate_spectral_flatness_max
    tonal_active = (rms >= rms_thresh) & (flatness <= flat_thresh)
    frame_sec = float(hop_length) / float(max(1, sample_rate_hz))
    n_frames = len(tonal_active)

    kept: list[RawNoteEvent] = []
    for ev in notes:
        f_start = max(0, int(ev.start_seconds / frame_sec))
        f_end = min(n_frames, max(f_start + 1, int(np.ceil(ev.end_seconds / frame_sec))))
        if f_start >= n_frames:
            continue
        if bool(np.any(tonal_active[f_start:f_end])):
            kept.append(ev)
    return kept


def merge_fullmix_notes_by_priority(
    notes: list[RawNoteEvent],
    tempo_bpm: float = 120.0,
    config: ConverterConfig | None = None,
    key_pitch_classes: set[int] | None = None,
    beats_per_bar: float = 4.0,
) -> list[RawNoteEvent]:
    """Merge labeled non-drum stems into one priority-scored stream before voice splitting.

    Tier-2 full-mix rules:
    1. Vocal-active bars: suppress raw polyphonic 'other' notes; keep vocals + bass + harmony.
    2. Vocal-silent breaks: keep ONLY the high-confidence top-voice skyline melody from 'other'.
    3. Consonance & clash filter on 'other':
       - Drop out-of-key 'other' notes unless velocity >= config.other_chromatic_min_velocity.
       - Strictly drop any 'other' note forming a simultaneous minor-2nd (1 semitone) clash
         with an active vocals, bass, or harmony note.

    Priority 1 (locked): active lead (vocals when active, else skyline of other/piano)
                         + strong-beat bass root.
    Priority 2: clean chord tones / accompaniment from harmony, piano, off-beat bass.
    Priority 3 (dropped): duplicate octaves near P1 notes, <fullmix_min_blip_ms blips, quiet bleed.
    """
    if not notes:
        return []

    active_config = config or ConverterConfig()
    sec_per_q = 60.0 / max(30.0, float(tempo_bpm))
    bar_dur_sec = max(0.5, float(beats_per_bar) * sec_per_q)
    min_blip_sec = active_config.fullmix_min_blip_ms / 1000.0
    bleed_floor = active_config.fullmix_bleed_velocity_floor
    vocal_win = active_config.fullmix_vocal_active_window_sec
    dedup_tol = active_config.fullmix_dedup_onset_tolerance_sec
    strong_beat_tol_q = active_config.fullmix_bass_strong_beat_tolerance_q
    clash_tol = active_config.other_clash_tolerance_sec
    skyline_bucket_sec = max(0.04, active_config.other_skyline_bucket_sec)

    vocal_notes = [n for n in notes if n.source_stem == "vocals"]
    vocal_spans = [(n.start_seconds, n.end_seconds) for n in vocal_notes]
    vocal_active_bars = {int(n.start_seconds // bar_dur_sec) for n in vocal_notes}
    reference_consonance_notes = [
        n for n in notes if n.source_stem in ("vocals", "bass", "harmony") and n.end_seconds > n.start_seconds
    ]

    def _is_vocal_active_at(t_sec: float) -> bool:
        if active_config.fullmix_suppress_other_during_vocals:
            if int(t_sec // bar_dur_sec) in vocal_active_bars:
                return True
        for vs, ve in vocal_spans:
            if (vs - vocal_win) <= t_sec <= (ve + vocal_win):
                return True
        return False

    def _clashes_minor_second(cand: RawNoteEvent) -> bool:
        cand_pc = cand.pitch_midi % 12
        for ref in reference_consonance_notes:
            overlaps = (cand.start_seconds < ref.end_seconds + clash_tol) and (
                ref.start_seconds < cand.end_seconds + clash_tol
            )
            if not overlaps:
                continue
            abs_diff = abs(cand.pitch_midi - ref.pitch_midi)
            pc_diff = (cand_pc - (ref.pitch_midi % 12)) % 12
            if abs_diff == 1 or pc_diff in (1, 11):
                return True
        return False

    # Pre-filter 'other' notes through vocal suppression, key filter, and minor-2nd clash filter
    other_break_candidates: list[RawNoteEvent] = []
    for ev in notes:
        if ev.source_stem != "other" or ev.end_seconds <= ev.start_seconds:
            continue
        # 1. Suppress raw 'other' notes during vocal-active bars
        if active_config.fullmix_suppress_other_during_vocals and _is_vocal_active_at(ev.start_seconds):
            continue
        # High-confidence velocity gate for break melody
        if ev.velocity < active_config.other_break_min_velocity:
            continue
        if ev.duration_seconds < min_blip_sec:
            continue
        # 3a. Key/chromatic filter on 'other' notes
        if key_pitch_classes is not None and (ev.pitch_midi % 12) not in key_pitch_classes:
            if ev.velocity < active_config.other_chromatic_min_velocity:
                continue
        # 3b. Strict minor-2nd clash filter against vocals, bass, and harmony
        if _clashes_minor_second(ev):
            continue
        other_break_candidates.append(ev)

    # 2. Keep ONLY the top-voice skyline melody from 'other' during vocal-silent breaks
    if active_config.fullmix_other_skyline_only:
        skyline_buckets: dict[int, RawNoteEvent] = {}
        for ev in other_break_candidates:
            bucket = int(round(ev.start_seconds / skyline_bucket_sec))
            prev = skyline_buckets.get(bucket)
            if prev is None or ev.pitch_midi > prev.pitch_midi or (
                ev.pitch_midi == prev.pitch_midi and ev.velocity > prev.velocity
            ):
                skyline_buckets[bucket] = ev
        kept_other_ids = {id(ev) for ev in skyline_buckets.values()}
    else:
        kept_other_ids = {id(ev) for ev in other_break_candidates}

    # Also identify top-voice piano notes in instrumental breaks (if piano stem exists)
    piano_break_buckets: dict[int, RawNoteEvent] = {}
    for ev in notes:
        if ev.source_stem == "piano" and not _is_vocal_active_at(ev.start_seconds):
            bucket = int(round(ev.start_seconds / skyline_bucket_sec))
            prev = piano_break_buckets.get(bucket)
            if prev is None or ev.pitch_midi > prev.pitch_midi:
                piano_break_buckets[bucket] = ev
    promoted_break_ids = kept_other_ids | {id(ev) for ev in piano_break_buckets.values()}

    scored: list[tuple[int, RawNoteEvent]] = []
    for ev in notes:
        if ev.end_seconds <= ev.start_seconds:
            continue
        if ev.source_stem == "other" and id(ev) not in kept_other_ids:
            continue

        is_vocal = ev.source_stem == "vocals"
        is_bass = ev.source_stem == "bass"
        is_promoted_lead = id(ev) in promoted_break_ids
        is_strong_bass = False
        if is_bass:
            beat_pos = (ev.start_seconds / sec_per_q) % 2.0
            is_strong_bass = min(beat_pos, 2.0 - beat_pos) <= strong_beat_tol_q

        # Priority 3 filters: short blips & quiet bleed (never drop locked vocal/promoted lead)
        if not (is_vocal or is_promoted_lead):
            if ev.duration_seconds < min_blip_sec:
                continue
            if ev.velocity < bleed_floor:
                continue

        if is_vocal or is_promoted_lead or is_strong_bass:
            prio = 1
            out_ev = ev
        else:
            prio = 2
            out_ev = ev
        scored.append((prio, out_ev))

    # Deduplicate same pitch/octave duplicates near Priority 1 notes (keep higher priority first)
    scored.sort(key=lambda item: (item[0], item[1].start_seconds, -item[1].velocity, -item[1].pitch_midi))
    kept: list[tuple[int, RawNoteEvent]] = []
    for prio, cand in scored:
        duplicate = False
        for k_prio, existing in kept:
            if abs(cand.start_seconds - existing.start_seconds) > dedup_tol:
                continue
            if cand.pitch_midi == existing.pitch_midi:
                duplicate = True
                break
            if prio > k_prio and abs(cand.pitch_midi - existing.pitch_midi) == 12 and (cand.pitch_midi % 12) == (existing.pitch_midi % 12):
                duplicate = True
                break
        if not duplicate:
            kept.append((prio, cand))

    result = [ev for _, ev in kept]
    result.sort(key=lambda n: (n.start_seconds, n.pitch_midi))
    return result


def transcribe_with_pop2piano(
    audio_path: Path,
    config: ConverterConfig | None = None,
) -> TranscriptionResult | None:
    """Transcribe a full-mix audio file into a piano arrangement via sweetcocoa/pop2piano.

    Windows Python 3.12 constraint: bypasses essentia completely by subclassing
    Pop2PianoFeatureExtractor directly and injecting beat timestamps from beat_tracker.py.
    Returns None (after logging a WARNING) if transformers/weights are unavailable or fail.
    """
    active_config = config or ConverterConfig()
    validated_path = validate_audio_path(audio_path)
    audio_hash = _audio_cache_hash(validated_path)
    pop_cache_key = f"{audio_hash}_pop2piano_{active_config.pop2piano_composer}"

    if not active_config.retranscribe:
        cached = _load_raw_cache(active_config.raw_midi_cache_directory, pop_cache_key, source_stem="piano")
        if cached is not None:
            return cached

    try:
        import torch
        from transformers import Pop2PianoForConditionalGeneration
        from transformers.models.pop2piano.feature_extraction_pop2piano import Pop2PianoFeatureExtractor
        from transformers.models.pop2piano.tokenization_pop2piano import Pop2PianoTokenizer
    except Exception as exc:
        logger.warning("Pop2Piano unavailable (%s); falling back to demucs full-mix pipeline.", exc)
        return None

    class _BeatTrackerPop2PianoFeatureExtractor(Pop2PianoFeatureExtractor):
        """Essentia-free Pop2PianoFeatureExtractor using MusicProgram's beat_tracker.py."""

        _injected_beats: np.ndarray = np.array([], dtype=np.float64)
        _injected_bpm: float = 120.0

        def extract_rhythm(self, audio: np.ndarray):
            beats = np.asarray(self._injected_beats, dtype=np.float64)
            if beats.size < 4:
                dur = float(audio.size) / float(max(1, self.sampling_rate))
                step = 60.0 / max(40.0, float(self._injected_bpm))
                beats = np.arange(0.0, max(step * 4.0, dur), step, dtype=np.float64)
            intervals = np.diff(beats) if beats.size >= 2 else np.array([0.5], dtype=np.float64)
            return float(self._injected_bpm), beats, 1.0, np.array([], dtype=np.float64), intervals

    try:
        # Load audio at 44.1 kHz mono (exact Pop2Piano input spec)
        wav_44k, sr_44k = load_audio_mono(validated_path, sample_rate_hz=active_config.pop2piano_sample_rate_hz)
        if wav_44k.size == 0:
            logger.warning("Pop2Piano received empty waveform; falling back to demucs pipeline.")
            return None

        # Compute beat/downbeat/tempo/chroma features using our existing beat_tracker.py
        wav_analysis = (
            librosa.resample(wav_44k, orig_sr=sr_44k, target_sr=active_config.sample_rate_hz)
            if sr_44k != active_config.sample_rate_hz
            else wav_44k
        )
        tempo_bpm, beat_times, downbeat_times, chroma, chroma_times = _extract_audio_features(
            wav_analysis,
            active_config.sample_rate_hz,
            default_tempo_bpm=active_config.default_tempo_bpm,
            config=active_config,
        )

        # Normalize composer style id ("composer1" .. "composer21")
        composer_id = active_config.pop2piano_composer.strip().lower()
        if not composer_id.startswith("composer"):
            composer_id = f"composer{composer_id}" if composer_id.isdigit() else "composer1"

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Pop2Piano] Loading {active_config.pop2piano_model_id} (composer={composer_id}, device={device})...")
        model = Pop2PianoForConditionalGeneration.from_pretrained(active_config.pop2piano_model_id)
        model.to(device)
        model.eval()
        tokenizer = Pop2PianoTokenizer.from_pretrained(active_config.pop2piano_model_id)
        fe = _BeatTrackerPop2PianoFeatureExtractor.from_pretrained(active_config.pop2piano_model_id)
        fe._injected_beats = beat_times
        fe._injected_bpm = tempo_bpm

        print(f"[Pop2Piano] Extracting beat-aligned mel features (essentia bypassed, {len(beat_times)} beats, {tempo_bpm:.1f} BPM)...")
        # Resample via librosa's built-in soxr_hq so Pop2Piano never needs optional 'resampy'
        target_fe_sr = int(getattr(fe, "sampling_rate", active_config.sample_rate_hz))
        wav_for_fe = (
            librosa.resample(wav_44k, orig_sr=sr_44k, target_sr=target_fe_sr)
            if sr_44k != target_fe_sr
            else wav_44k
        )
        inputs = fe(audio=wav_for_fe, sampling_rate=target_fe_sr, resample=False, return_tensors="pt")
        input_features = inputs["input_features"]
        num_chunks = int(input_features.shape[0])
        batch_size = max(1, min(int(active_config.pop2piano_chunk_bars), 8 if device == "cpu" else 16))

        token_outputs: list = []
        print(f"[Pop2Piano] Generating piano tokens for {num_chunks} bar-pairs (batch_size={batch_size})...")
        with torch.inference_mode():
            for start in range(0, num_chunks, batch_size):
                end = min(num_chunks, start + batch_size)
                chunk_feats = input_features[start:end].to(device)
                gen_tokens = model.generate(input_features=chunk_feats, composer=composer_id)
                token_outputs.append(gen_tokens.cpu())

        # Pad generated chunks to identical sequence width before batch_decode
        max_len = max(int(t.shape[1]) for t in token_outputs)
        pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        padded_chunks = []
        for t in token_outputs:
            if int(t.shape[1]) < max_len:
                pad_w = max_len - int(t.shape[1])
                t = torch.nn.functional.pad(t, (0, pad_w), value=pad_id)
            padded_chunks.append(t)
        all_tokens = torch.cat(padded_chunks, dim=0)

        decoded = tokenizer.batch_decode(token_ids=all_tokens, feature_extractor_output=inputs)
        pm_list = decoded["pretty_midi_objects"] if "pretty_midi_objects" in decoded else []
        if not pm_list or pm_list[0] is None:
            logger.warning("Pop2Piano returned no MIDI objects; falling back to demucs pipeline.")
            return None

        pm = pm_list[0]
        raw_notes: list[RawNoteEvent] = []
        for inst in pm.instruments:
            for nt in inst.notes:
                if float(nt.end) > float(nt.start):
                    raw_notes.append(
                        RawNoteEvent(
                            pitch_midi=int(np.clip(nt.pitch, 21, 108)),
                            start_seconds=float(max(0.0, nt.start)),
                            end_seconds=float(nt.end),
                            velocity=int(np.clip(nt.velocity, 25, 120)),
                            source_stem="piano",
                        )
                    )
        if not raw_notes:
            logger.warning("Pop2Piano decoded 0 notes; falling back to demucs pipeline.")
            return None

        raw_notes.sort(key=lambda n: (n.start_seconds, n.pitch_midi))
        backend_str = f"pop2piano_{composer_id}"
        print(f"[Pop2Piano] Generated {len(raw_notes)} piano notes (backend={backend_str})")

        _save_raw_cache(
            cache_dir=active_config.raw_midi_cache_directory,
            audio_hash=pop_cache_key,
            notes=raw_notes,
            pedal_events=[],
            tempo_bpm=tempo_bpm,
            beat_times=beat_times,
            downbeat_times=downbeat_times,
            audio_chroma=chroma,
            chroma_times=chroma_times,
            backend_used=backend_str,
        )
        return TranscriptionResult(
            notes=raw_notes,
            tempo_bpm=tempo_bpm,
            beat_times_seconds=beat_times,
            downbeat_times_seconds=downbeat_times,
            pedal_events=[],
            audio_chroma=chroma,
            chroma_frame_times_seconds=chroma_times,
            backend_used=backend_str,
        )
    except Exception as exc:
        logger.warning("Pop2Piano inference failed (%s); falling back to demucs full-mix pipeline.", exc)
        return None


def transcribe_with_transkun(
    audio_path: Path,
    source_stem: str = "piano",
) -> list[RawNoteEvent] | None:
    """Optional Transkun semi-CRF Transformer piano AMT backend (FR-3.1)."""
    import shutil
    import subprocess
    import tempfile

    exe = shutil.which("transkun")
    if exe is None:
        logger.warning("transkun not installed; falling back to bytedance piano backend.")
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        out_mid = Path(tmpdir) / "transkun_out.mid"
        try:
            subprocess.run(
                [exe, str(audio_path), str(out_mid)],
                check=True,
                timeout=300,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            pm = pretty_midi.PrettyMIDI(str(out_mid))
            out: list[RawNoteEvent] = []
            for inst in pm.instruments:
                for n in inst.notes:
                    out.append(RawNoteEvent(int(n.pitch), float(n.start), float(n.end), int(n.velocity), source_stem))
            return out
        except Exception as exc:
            logger.warning("transkun execution failed (%s); falling back to bytedance piano backend.", exc)
            return None
