"""Tests for hysteresis pyin, voice-led chord harmony, and --export-stems MIDI output."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi

from src.audio.transcriber import RawNoteEvent, export_stem_midis, transcribe_monophonic_pyin_hysteresis
from src.config import ConverterConfig
from src.symbolic.chord_engine import DetectedChordEvent, generate_voice_led_harmony_notes


def test_generate_voice_led_harmony_notes_stays_in_c3_g4() -> None:
    chords = [
        DetectedChordEvent(1, 0.0, "C", 0, "", 0, False),
        DetectedChordEvent(2, 0.0, "Am", 9, "m", 9, False),
        DetectedChordEvent(3, 0.0, "F", 5, "", 5, False),
        DetectedChordEvent(4, 0.0, "G", 7, "", 7, False),
    ]
    notes = generate_voice_led_harmony_notes(chords, beats_per_bar=4.0, tempo_bpm=120.0)
    assert len(notes) == 12  # 4 triads x 3 notes
    assert all(48 <= m <= 67 for m, _, _, _ in notes)


def test_export_stem_midis_writes_separate_files(tmp_path: Path) -> None:
    notes = [
        RawNoteEvent(64, 0.0, 0.5, 90, source_stem="vocals"),
        RawNoteEvent(40, 0.0, 1.0, 85, source_stem="bass"),
        RawNoteEvent(55, 0.0, 1.0, 68, source_stem="harmony"),
    ]
    out = export_stem_midis(notes, tmp_path, "test_song", tempo_bpm=120.0)
    assert set(out.keys()) == {"vocals", "bass", "harmony"}
    for stem_path in out.values():
        assert stem_path.is_file()
        pm = pretty_midi.PrettyMIDI(str(stem_path))
        assert len(pm.instruments[0].notes) == 1


def test_pyin_hysteresis_transcribes_clean_sine_vocal() -> None:
    sr = 22050
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    wave = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)  # A4 (MIDI 69)
    events = transcribe_monophonic_pyin_hysteresis(
        wave, sr, source_stem="vocals", fmin_hz=196.0, fmax_hz=1046.5, config=ConverterConfig()
    )
    assert len(events) >= 1
    assert any(abs(e.pitch_midi - 69) <= 1 for e in events)


def test_raw_cache_persists_per_note_source_stem_tags(tmp_path: Path) -> None:
    from src.audio.transcriber import _load_raw_cache, _save_raw_cache

    notes = [
        RawNoteEvent(64, 0.0, 0.5, 90, source_stem="vocals"),
        RawNoteEvent(40, 0.0, 1.0, 85, source_stem="bass"),
        RawNoteEvent(67, 1.0, 1.5, 88, source_stem="vocals"),
    ]
    _save_raw_cache(
        cache_dir=tmp_path,
        audio_hash="test_hash",
        notes=notes,
        pedal_events=[],
        tempo_bpm=120.0,
        beat_times=np.arange(0.0, 4.0, 0.5),
        downbeat_times=np.arange(0.0, 4.0, 2.0),
        audio_chroma=None,
        chroma_times=None,
        backend_used="pyin_hysteresis",
    )
    loaded = _load_raw_cache(tmp_path, "test_hash", source_stem="full_mix")
    assert loaded is not None
    stem_by_pitch = {n.pitch_midi: n.source_stem for n in loaded.notes}
    assert stem_by_pitch == {64: "vocals", 40: "bass", 67: "vocals"}
