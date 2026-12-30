"""Unit tests verifying Tier-1 and Tier-2 real-benchmark fixes."""

from __future__ import annotations

import re

import numpy as np
from music21 import clef, key, musicxml, note, spanner, stream

from src.audio.transcriber import (
    RawNoteEvent,
    apply_two_key_silence_rest_gate,
    merge_fullmix_notes_by_priority,
)
from src.config import ConverterConfig
from src.engraving.exporter import sanitize_output_filename, sanitize_score_title
from src.symbolic.chord_engine import (
    are_enharmonic_key_signatures,
    detect_and_attach_chords,
    normalize_enharmonic_key_sharps,
)
from src.symbolic.cleaner import apply_ottava_brackets


def test_enharmonic_key_normalization_and_twins() -> None:
    assert normalize_enharmonic_key_sharps(7) == -5  # C# -> Db
    assert normalize_enharmonic_key_sharps(-7) == 5  # Cb -> B
    assert normalize_enharmonic_key_sharps(6) == -6  # F# -> Gb canonical
    assert normalize_enharmonic_key_sharps(-1) == -1
    assert normalize_enharmonic_key_sharps(2) == 2

    assert are_enharmonic_key_signatures(7, -5)
    assert are_enharmonic_key_signatures(6, -6)
    assert are_enharmonic_key_signatures(5, -7)
    assert not are_enharmonic_key_signatures(0, 2)


def test_fullmix_holds_single_stable_key_signature() -> None:
    score = stream.Score()
    rh = stream.Part(id="RightHand")
    lh = stream.Part(id="LeftHand")

    # First 8 bars strongly in C major, next 8 bars strongly in F# major / Gb major
    for m_idx in range(16):
        rm = stream.Measure(number=m_idx + 1)
        lm = stream.Measure(number=m_idx + 1)
        if m_idx < 8:
            rm.append(note.Note("E5", quarterLength=4.0))
            lm.append(note.Note("C3", quarterLength=4.0))
        else:
            rm.append(note.Note("Bb5", quarterLength=4.0))
            lm.append(note.Note("Gb3", quarterLength=4.0))
        rh.append(rm)
        lh.append(lm)

    score.insert(0.0, rh)
    score.insert(0.0, lh)

    cfg = ConverterConfig(allow_mid_song_key_changes_fullmix=False)
    detect_and_attach_chords(score, config=cfg, tempo_bpm=120.0, is_full_mix=True)

    rh_ks = list(rh.recurse().getElementsByClass(key.KeySignature))
    lh_ks = list(lh.recurse().getElementsByClass(key.KeySignature))
    assert len(rh_ks) == 1
    assert len(lh_ks) == 1


def test_display_title_not_truncated_and_output_stem_capped() -> None:
    long_title = "Emberfire - HOYO-MiX from The Song Burning in the Embers Genshin Impact"
    display = sanitize_score_title(long_title)
    out_stem = sanitize_output_filename(long_title, max_length=64)

    assert display == long_title
    assert len(display) > 64
    assert len(out_stem) <= 64
    assert all(32 <= ord(c) < 127 for c in out_stem)


def test_ottava_threshold_and_sounding_pitch_xml() -> None:
    cfg = ConverterConfig()
    assert cfg.ottava_treble_threshold_midi >= 88
    assert cfg.ottava_treble_min_high_notes >= 4

    # 1. Short high peaks (only 2 E6 notes per bar) should NOT trigger 8va
    part_short = stream.Part(id="RHShort")
    for m_num in (1, 2):
        m = stream.Measure(number=m_num)
        m.insert(0.0, clef.TrebleClef())
        m.append([
            note.Note("C5", quarterLength=1.0),
            note.Note("E6", quarterLength=1.0),
            note.Note("G5", quarterLength=1.0),
            note.Note("E6", quarterLength=1.0),
        ])
        part_short.append(m)
    apply_ottava_brackets(part_short, is_treble=True, config=cfg)
    assert len(list(part_short.getElementsByClass(spanner.Ottava))) == 0

    # 2. Sustained >= 4 E6 notes across 2 bars triggers 8va WITHOUT shifting XML pitch to octave 7
    s = stream.Score()
    part_high = stream.Part(id="RHHigh")
    for m_num in (1, 2):
        m = stream.Measure(number=m_num)
        if m_num == 1:
            m.insert(0.0, clef.TrebleClef())
        for _ in range(4):
            m.append(note.Note("E6", quarterLength=1.0))
        part_high.append(m)
    apply_ottava_brackets(part_high, is_treble=True, config=cfg)
    assert len(list(part_high.getElementsByClass(spanner.Ottava))) == 1
    s.insert(0.0, part_high)

    xml = musicxml.m21ToXml.GeneralObjectExporter(s).parse().decode("utf-8")
    octaves = [int(o) for o in re.findall(r"<octave>(\d+)</octave>", xml)]
    assert octaves and all(o == 6 for o in octaves), f"Expected sounding octave 6, got {octaves}"
    assert "octave-shift" in xml


def test_two_key_silence_rest_gate() -> None:
    sr = 22050
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    # 0.0-1.0s silence, 1.0-2.0s white noise, 2.0-3.0s tonal 440Hz sine
    rng = np.random.default_rng(42)
    silence = np.zeros(sr, dtype=np.float32)
    noise = (0.25 * rng.standard_normal(sr)).astype(np.float32)
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav = np.concatenate([silence, noise, tone])

    candidates = [
        RawNoteEvent(69, 0.2, 0.7, 80, source_stem="other"),  # silence -> drop
        RawNoteEvent(69, 1.2, 1.7, 80, source_stem="other"),  # noise -> drop
        RawNoteEvent(69, 2.2, 2.7, 80, source_stem="other"),  # tonal -> keep
    ]
    kept = apply_two_key_silence_rest_gate(candidates, wav, sr)
    assert len(kept) == 1
    assert abs(kept[0].start_seconds - 2.2) < 1e-6


def test_merge_fullmix_notes_by_priority() -> None:
    cfg = ConverterConfig()
    notes = [
        # Active vocal melody at 0.0s (Priority 1)
        RawNoteEvent(72, 0.0, 0.5, 90, source_stem="vocals"),
        # Duplicate lower octave of vocal in 'other' at 0.0s (Priority 3 -> drop)
        RawNoteEvent(60, 0.0, 0.5, 70, source_stem="other"),
        # Short <60ms blip in 'other' (Priority 3 -> drop)
        RawNoteEvent(64, 0.2, 0.24, 70, source_stem="other"),
        # Quiet bleed in 'other' (Priority 3 -> drop)
        RawNoteEvent(67, 0.2, 0.6, 20, source_stem="other"),
        # Clean harmony chord tone (Priority 2 -> keep)
        RawNoteEvent(55, 0.0, 1.0, 58, source_stem="harmony"),
        # Strong-beat bass root at 0.0s (Priority 1 -> keep)
        RawNoteEvent(36, 0.0, 0.5, 85, source_stem="bass"),
        # Instrumental break at 10.0s (no vocals active) -> top note of 'other' promoted to P1
        RawNoteEvent(76, 10.0, 10.5, 80, source_stem="other"),
        RawNoteEvent(67, 10.0, 10.5, 72, source_stem="other"),
    ]
    merged = merge_fullmix_notes_by_priority(notes, tempo_bpm=120.0, config=cfg)

    pitches_at_0 = sorted(n.pitch_midi for n in merged if abs(n.start_seconds) < 0.05)
    assert 72 in pitches_at_0  # vocal locked
    assert 36 in pitches_at_0  # strong bass locked
    assert 55 in pitches_at_0  # harmony kept
    assert 60 not in pitches_at_0  # octave duplicate dropped

    # Blip and quiet bleed dropped
    assert not any(n.pitch_midi == 64 for n in merged)
    assert not any(n.pitch_midi == 67 and n.start_seconds < 1.0 for n in merged)

    # Instrumental break notes survive past vocal region
    assert any(n.pitch_midi == 76 and abs(n.start_seconds - 10.0) < 0.05 for n in merged)


def test_other_suppressed_during_vocal_active_bars() -> None:
    cfg = ConverterConfig()
    # At 120 BPM 4/4, bar 0 spans [0.0s, 2.0s). Vocal is active at 0.0s.
    notes = [
        RawNoteEvent(74, 0.0, 0.5, 88, source_stem="vocals"),   # D5 in bar 0
        RawNoteEvent(66, 0.5, 1.0, 92, source_stem="other"),    # F#4 in same vocal-active bar -> drop
        RawNoteEvent(69, 1.2, 1.7, 95, source_stem="other"),    # A4 in same vocal-active bar -> drop
        RawNoteEvent(50, 0.0, 1.0, 80, source_stem="bass"),     # D3 strong bass -> keep
        RawNoteEvent(57, 0.0, 1.0, 58, source_stem="harmony"),  # A3 harmony -> keep
    ]
    merged = merge_fullmix_notes_by_priority(notes, tempo_bpm=120.0, config=cfg, beats_per_bar=4.0)
    assert not any(n.source_stem == "other" for n in merged)
    assert any(n.source_stem == "vocals" for n in merged)
    assert any(n.source_stem == "bass" for n in merged)
    assert any(n.source_stem == "harmony" for n in merged)


def test_other_skyline_only_during_instrumental_breaks() -> None:
    cfg = ConverterConfig()
    # Bar 5 ([10.0s, 12.0s)) has no vocals: keep ONLY the highest pitch (skyline) from 'other'
    notes = [
        RawNoteEvent(62, 10.0, 10.5, 80, source_stem="other"),  # D4 lower chord tone -> drop
        RawNoteEvent(66, 10.0, 10.5, 82, source_stem="other"),  # F#4 inner voice -> drop
        RawNoteEvent(74, 10.0, 10.5, 85, source_stem="other"),  # D5 top skyline -> keep
    ]
    merged = merge_fullmix_notes_by_priority(notes, tempo_bpm=120.0, config=cfg, beats_per_bar=4.0)
    kept_other = [n for n in merged if n.source_stem == "other"]
    assert len(kept_other) == 1
    assert kept_other[0].pitch_midi == 74


def test_other_chromatic_and_minor_second_clash_filter() -> None:
    cfg = ConverterConfig(other_chromatic_min_velocity=85)
    d_major_pcs = {2, 4, 6, 7, 9, 11, 1}  # D E F# G A B C#
    notes = [
        # Out-of-key quiet C natural (pc=0, vel=70 < 85) -> drop
        RawNoteEvent(72, 10.0, 10.5, 70, source_stem="other"),
        # Out-of-key loud F natural (pc=5, vel=92 >= 85) with no clash -> keep
        RawNoteEvent(77, 12.0, 12.5, 92, source_stem="other"),
        # Active bass D3 (50) at 14.0s; 'other' Eb4 (63, vel=95) clashes by minor 2nd/b9 -> strictly drop
        RawNoteEvent(50, 14.0, 15.0, 82, source_stem="bass"),
        RawNoteEvent(63, 14.0, 14.5, 95, source_stem="other"),
        # Active harmony A3 (57) at 16.0s; 'other' A#4 (70, vel=100) clashes -> strictly drop
        RawNoteEvent(57, 16.0, 17.0, 58, source_stem="harmony"),
        RawNoteEvent(70, 16.0, 16.5, 100, source_stem="other"),
        # Consonant diatonic A4 (69) at 18.0s over D3 bass -> keep
        RawNoteEvent(50, 18.0, 19.0, 82, source_stem="bass"),
        RawNoteEvent(69, 18.0, 18.5, 80, source_stem="other"),
    ]
    merged = merge_fullmix_notes_by_priority(
        notes,
        tempo_bpm=120.0,
        config=cfg,
        key_pitch_classes=d_major_pcs,
        beats_per_bar=4.0,
    )
    other_pitches = sorted(n.pitch_midi for n in merged if n.source_stem == "other")
    assert other_pitches == [69, 77]
