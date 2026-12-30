"""Unit tests for notation hygiene (cleaner.py) and Grand Staff voice splitting (voice_splitter.py)."""

from __future__ import annotations

from music21 import note, spanner, stream

from src.audio.transcriber import RawNoteEvent
from src.config import ConverterConfig
from src.symbolic.cleaner import (
    apply_ottava_brackets,
    clamp_and_fold_register,
    clean_quantized_notes,
    consolidate_micro_rests_in_part,
    declutter_raw_notes,
    detect_rolled_chord_onsets,
    filter_overtone_ghosts,
    split_awkward_durations_with_ties,
)
from src.symbolic.quantizer import QuantizedNote, QuantizedTimeline, align_onset_phase_histogram
from src.symbolic.voice_splitter import build_grand_staff_score, split_voices_two_pass


def test_filter_overtone_ghosts_removes_low_velocity_harmonics() -> None:
    cfg = ConverterConfig()
    notes = [
        QuantizedNote(pitch_midi=48, onset_quarters=0.0, duration_quarters=1.0, velocity=100),  # C3 fundamental
        QuantizedNote(pitch_midi=60, onset_quarters=0.0, duration_quarters=1.0, velocity=30),   # +12 ghost (<0.35*100)
        QuantizedNote(pitch_midi=67, onset_quarters=0.0, duration_quarters=1.0, velocity=25),   # +19 ghost
        QuantizedNote(pitch_midi=72, onset_quarters=0.0, duration_quarters=1.0, velocity=20),   # +24 ghost
        QuantizedNote(pitch_midi=60, onset_quarters=1.0, duration_quarters=1.0, velocity=95),   # Real loud octave
        QuantizedNote(pitch_midi=48, onset_quarters=1.0, duration_quarters=1.0, velocity=100),
    ]
    filtered = filter_overtone_ghosts(notes, config=cfg)
    pitches_at_0 = [n.pitch_midi for n in filtered if n.onset_quarters == 0.0]
    pitches_at_1 = sorted(n.pitch_midi for n in filtered if n.onset_quarters == 1.0)
    assert pitches_at_0 == [48]
    assert pitches_at_1 == [48, 60]


def test_clamp_and_fold_register_keeps_notes_in_a1_c6() -> None:
    cfg = ConverterConfig()
    notes = [
        QuantizedNote(pitch_midi=21, onset_quarters=0.0, duration_quarters=1.0, velocity=80),  # A0 -> fold up to A1 (33)
        QuantizedNote(pitch_midi=96, onset_quarters=1.0, duration_quarters=1.0, velocity=80),  # C7 -> fold down to C6 (84)
    ]
    folded = clamp_and_fold_register(notes, config=cfg)
    assert folded[0].pitch_midi == 33
    assert folded[1].pitch_midi == 84


def test_consolidate_micro_rests_merges_sixteenth_rest() -> None:
    part = stream.Part()
    m = stream.Measure(number=1)
    m.insert(0.0, note.Note("C4", quarterLength=0.75))
    m.insert(0.75, note.Rest(quarterLength=0.25))
    m.insert(1.0, note.Note("D4", quarterLength=3.0))
    part.append(m)

    consolidate_micro_rests_in_part(part, max_rest_quarters=0.25)
    rests = list(m.getElementsByClass(note.Rest))
    notes = list(m.getElementsByClass(note.Note))
    assert len(rests) == 0
    assert float(notes[0].duration.quarterLength) == 1.0


def test_apply_ottava_brackets_on_two_high_bars() -> None:
    cfg = ConverterConfig()
    # Moderate high bars (A5/B5) stay cleanly on the treble staff without 8va
    mid_high = stream.Part()
    for bar_num in (1, 2):
        m = stream.Measure(number=bar_num)
        m.insert(0.0, note.Note(81, quarterLength=2.0))  # A5
        m.insert(2.0, note.Note(83, quarterLength=2.0))  # B5
        mid_high.append(m)
    apply_ottava_brackets(mid_high, is_treble=True, config=cfg)
    assert len(list(mid_high.getElementsByClass(spanner.Ottava))) == 0

    # Sustained extreme high bars (>= 4 notes >= E6=88 per bar) trigger 8va
    part = stream.Part()
    for bar_num in (1, 2):
        m = stream.Measure(number=bar_num)
        for beat in (0.0, 1.0, 2.0, 3.0):
            m.insert(beat, note.Note(88, quarterLength=1.0))  # E6
        part.append(m)

    apply_ottava_brackets(part, is_treble=True, config=cfg)
    ottavas = list(part.getElementsByClass(spanner.Ottava))
    assert len(ottavas) == 1
    assert ottavas[0].type == "8va"


def test_two_pass_voice_splitter_and_grand_staff_builder() -> None:
    cfg = ConverterConfig()
    notes = [
        # Pass A stem-routed
        QuantizedNote(pitch_midi=67, onset_quarters=0.0, duration_quarters=1.0, velocity=90, source_stem="vocals"),
        QuantizedNote(pitch_midi=36, onset_quarters=0.0, duration_quarters=2.0, velocity=95, source_stem="bass"),
        # Pass B solo piano
        QuantizedNote(pitch_midi=72, onset_quarters=1.0, duration_quarters=1.0, velocity=90, source_stem="piano"),
        QuantizedNote(pitch_midi=43, onset_quarters=1.0, duration_quarters=1.0, velocity=75, source_stem="piano"),
    ]
    rh, lh = split_voices_two_pass(notes, config=cfg)
    assert [n.pitch_midi for n in rh] == [67, 72]
    assert [n.pitch_midi for n in lh] == [36, 43]

    timeline = QuantizedTimeline(
        notes=notes,
        tempo_bpm=120.0,
        time_signature_str="4/4",
        beats_per_measure=4.0,
        total_measures=1,
    )
    score = build_grand_staff_score(timeline, rh, lh, config=cfg)
    assert len(score.parts) == 2
    assert len(list(score.parts[0].getElementsByClass(stream.Measure))) == 1
    assert len(list(score.parts[1].getElementsByClass(stream.Measure))) == 1


def test_build_grand_staff_preserves_multi_beat_offsets() -> None:
    cfg = ConverterConfig()
    notes = [
        QuantizedNote(pitch_midi=64, onset_quarters=0.0, duration_quarters=0.5, velocity=90, source_stem="piano"),
        QuantizedNote(pitch_midi=67, onset_quarters=0.5, duration_quarters=0.5, velocity=90, source_stem="piano"),
        QuantizedNote(pitch_midi=72, onset_quarters=1.0, duration_quarters=0.5, velocity=90, source_stem="piano"),
        QuantizedNote(pitch_midi=76, onset_quarters=2.0, duration_quarters=1.0, velocity=90, source_stem="piano"),
        QuantizedNote(pitch_midi=48, onset_quarters=0.0, duration_quarters=2.0, velocity=85, source_stem="piano"),
        QuantizedNote(pitch_midi=43, onset_quarters=2.0, duration_quarters=2.0, velocity=85, source_stem="piano"),
    ]
    rh, lh = split_voices_two_pass(notes, config=cfg)
    timeline = QuantizedTimeline(
        notes=notes,
        tempo_bpm=120.0,
        time_signature_str="4/4",
        beats_per_measure=4.0,
        total_measures=1,
    )
    score = build_grand_staff_score(timeline, rh, lh, config=cfg)
    rh_offsets = [float(n.offset) for n in score.parts[0].getElementsByClass(stream.Measure)[0].notes]
    lh_offsets = [float(n.offset) for n in score.parts[1].getElementsByClass(stream.Measure)[0].notes]
    assert rh_offsets == [0.0, 0.5, 1.0, 2.0]
    assert lh_offsets == [0.0, 2.0]


def test_declutter_raw_notes_40ms_clustering_and_velocity_gate() -> None:
    raw = [
        RawNoteEvent(pitch_midi=60, start_seconds=1.000, end_seconds=1.500, velocity=85),
        RawNoteEvent(pitch_midi=64, start_seconds=1.020, end_seconds=1.520, velocity=80),  # within 40ms roll
        RawNoteEvent(pitch_midi=67, start_seconds=1.035, end_seconds=1.535, velocity=82),  # within 40ms roll
        RawNoteEvent(pitch_midi=72, start_seconds=1.000, end_seconds=1.400, velocity=18),  # velocity < 22 ghost
    ]
    cleaned = declutter_raw_notes(raw, tempo_bpm=120.0)
    assert len(cleaned) == 3
    assert all(abs(n.start_seconds - 1.000) < 1e-6 for n in cleaned)
    assert all(n.velocity >= 22 for n in cleaned)


def test_solo_piano_preserves_full_88_key_range_without_octave_folding() -> None:
    cfg = ConverterConfig()
    notes = [
        QuantizedNote(pitch_midi=21, onset_quarters=0.0, duration_quarters=1.0, velocity=80),   # A0
        QuantizedNote(pitch_midi=100, onset_quarters=0.0, duration_quarters=1.0, velocity=85),  # E7
    ]
    solo_cleaned = clean_quantized_notes(notes, config=cfg, is_solo_piano=True)
    assert [n.pitch_midi for n in solo_cleaned] == [21, 100]


def test_onset_phase_histogram_alignment_fixes_quarter_shift() -> None:
    raw_onsets = [0.25, 1.25, 2.25, 3.25, 4.25]
    velocities = [90, 88, 92, 85, 91]
    aligned, shift = align_onset_phase_histogram(raw_onsets, velocities)
    assert abs(shift - 0.25) < 1e-6
    assert aligned == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_zero_triple_dotted_notes_after_tie_splitting() -> None:
    score = stream.Score()
    part = stream.Part()
    m = stream.Measure(number=1)
    m.insert(0.0, note.Note("C4", quarterLength=3.75))  # double/triple-dotted duration
    m.insert(3.75, note.Note("D4", quarterLength=0.25))
    part.append(m)
    score.insert(0.0, part)

    split_awkward_durations_with_ties(score)
    for n in score.recurse().notes:
        assert n.duration.dots < 3


def test_expressive_markings_dynamics_accents_and_arpeggios() -> None:
    from music21 import articulations, dynamics, expressions

    rolled_raw = [
        RawNoteEvent(pitch_midi=57, start_seconds=0.027, end_seconds=0.37, velocity=100),  # A3
        RawNoteEvent(pitch_midi=62, start_seconds=0.027, end_seconds=0.37, velocity=97),   # D4
        RawNoteEvent(pitch_midi=50, start_seconds=0.030, end_seconds=0.37, velocity=102),  # D3 (3ms jitter)
        RawNoteEvent(pitch_midi=66, start_seconds=0.057, end_seconds=0.37, velocity=82),   # F#4
        RawNoteEvent(pitch_midi=69, start_seconds=0.108, end_seconds=0.37, velocity=103),  # A4
    ]
    rolled_onsets = detect_rolled_chord_onsets(rolled_raw)
    assert len(rolled_onsets) == 1
    snapped = declutter_raw_notes(rolled_raw, tempo_bpm=81.0)
    assert len({round(n.start_seconds, 4) for n in snapped}) == 1

    notes = [
        QuantizedNote(pitch_midi=69, onset_quarters=0.0, duration_quarters=1.0, velocity=112, source_stem="piano"),
        QuantizedNote(pitch_midi=64, onset_quarters=1.0, duration_quarters=1.0, velocity=70, source_stem="piano"),
        QuantizedNote(pitch_midi=45, onset_quarters=0.0, duration_quarters=2.0, velocity=80, source_stem="piano"),
        QuantizedNote(pitch_midi=52, onset_quarters=0.0, duration_quarters=2.0, velocity=82, source_stem="piano"),
        QuantizedNote(pitch_midi=57, onset_quarters=0.0, duration_quarters=2.0, velocity=85, source_stem="piano"),
    ]
    rh, lh = split_voices_two_pass(notes, config=ConverterConfig())
    timeline = QuantizedTimeline(
        notes=notes,
        tempo_bpm=120.0,
        time_signature_str="4/4",
        beats_per_measure=4.0,
        total_measures=1,
    )
    score = build_grand_staff_score(
        timeline,
        rh,
        lh,
        config=ConverterConfig(),
        rolled_chord_onsets_seconds=rolled_onsets,
    )
    assert len(list(score.recurse().getElementsByClass(dynamics.Dynamic))) >= 1
    assert any(
        any(isinstance(a, articulations.Accent) for a in n.articulations)
        for n in score.parts[0].recurse().notes
    )
    assert any(
        any(isinstance(ex, expressions.ArpeggioMark) for ex in n.expressions)
        for n in score.recurse().notes
    )


def test_homophonic_chord_to_single_note_inserts_zero_orphan_rests() -> None:
    # 2-note chord -> 1-note -> 2-note chord -> 1-note filling the entire 4/4 bar
    notes = [
        QuantizedNote(pitch_midi=64, onset_quarters=0.0, duration_quarters=1.0, velocity=85, source_stem="piano"),
        QuantizedNote(pitch_midi=67, onset_quarters=0.0, duration_quarters=1.0, velocity=85, source_stem="piano"),
        QuantizedNote(pitch_midi=69, onset_quarters=1.0, duration_quarters=1.0, velocity=85, source_stem="piano"),
        QuantizedNote(pitch_midi=64, onset_quarters=2.0, duration_quarters=1.0, velocity=85, source_stem="piano"),
        QuantizedNote(pitch_midi=72, onset_quarters=2.0, duration_quarters=1.0, velocity=85, source_stem="piano"),
        QuantizedNote(pitch_midi=71, onset_quarters=3.0, duration_quarters=1.0, velocity=85, source_stem="piano"),
    ]
    rh, lh = split_voices_two_pass(notes, config=ConverterConfig())
    timeline = QuantizedTimeline(
        notes=notes,
        tempo_bpm=120.0,
        time_signature_str="4/4",
        beats_per_measure=4.0,
        total_measures=1,
    )
    score = build_grand_staff_score(timeline, rh, lh, config=ConverterConfig())
    rh_rests = list(score.parts[0].recurse().getElementsByClass(note.Rest))
    assert rh_rests == []
