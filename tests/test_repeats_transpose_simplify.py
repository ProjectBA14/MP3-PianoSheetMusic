"""Unit tests for repeat compression, synchronized transposition, and score simplification."""

from __future__ import annotations

from music21 import bar, chord, clef, harmony, key, note, spanner, stream

from src.config import ConverterConfig
from src.symbolic.repeat_finder import compress_repeats
from src.symbolic.simplifier import ensure_human_playable, simplify_score
from src.symbolic.transposer import transpose_score


def _build_repeated_score(with_different_ending: bool = False) -> stream.Score:
    score = stream.Score()
    rh = stream.Part(id="RightHand")
    lh = stream.Part(id="LeftHand")

    pitches_4bar = [60, 62, 64, 65]
    all_pitches = pitches_4bar + (pitches_4bar[:-1] + [67] if with_different_ending else pitches_4bar)

    for idx, p in enumerate(all_pitches, start=1):
        m_rh = stream.Measure(number=idx)
        m_lh = stream.Measure(number=idx)
        if idx == 1:
            m_rh.insert(0.0, clef.TrebleClef())
            m_lh.insert(0.0, clef.BassClef())
        m_rh.insert(0.0, note.Note(p, quarterLength=4.0))
        m_lh.insert(0.0, note.Note(p - 24, quarterLength=4.0))
        rh.append(m_rh)
        lh.append(m_lh)

    score.insert(0.0, rh)
    score.insert(0.0, lh)
    return score


def test_repeat_finder_collapses_consecutive_4bar_repeat() -> None:
    score = _build_repeated_score(with_different_ending=False)
    compressed, report = compress_repeats(score, config=ConverterConfig())
    assert report.original_measure_count == 8
    assert report.compressed_measure_count == 4
    assert report.repeat_blocks_collapsed == 1

    rh_measures = list(compressed.parts[0].getElementsByClass(stream.Measure))
    assert isinstance(rh_measures[0].leftBarline, bar.Repeat)
    assert isinstance(rh_measures[-1].rightBarline, bar.Repeat)


def test_repeat_finder_creates_volta_endings_when_tail_differs() -> None:
    score = _build_repeated_score(with_different_ending=True)
    compressed, report = compress_repeats(score, config=ConverterConfig())
    assert report.original_measure_count == 8
    assert report.compressed_measure_count == 5
    assert report.volta_endings_created == 1
    voltas = list(compressed.parts[0].getElementsByClass(spanner.RepeatBracket))
    assert len(voltas) == 2


def test_transposer_updates_notes_key_signature_and_chord_symbols_in_lockstep() -> None:
    score = stream.Score()
    rh = stream.Part(id="RightHand")
    m = stream.Measure(number=1)
    m.insert(0.0, key.KeySignature(0))  # C major
    m.insert(0.0, harmony.ChordSymbol("C/E"))
    m.insert(0.0, note.Note("C4", quarterLength=2.0))
    m.insert(2.0, harmony.ChordSymbol("Am"))
    m.insert(2.0, note.Note("A4", quarterLength=2.0))
    rh.append(m)
    score.insert(0.0, rh)

    transposed = transpose_score(score, semitones=2)
    t_m = list(transposed.parts[0].getElementsByClass(stream.Measure))[0]

    ks = list(t_m.getElementsByClass(key.KeySignature))[0]
    assert ks.sharps == 2  # D major

    notes = list(t_m.getElementsByClass(note.Note))
    assert [n.pitch.midi for n in notes] == [62, 71]  # D4, B4

    chords = [cs.figure for cs in t_m.getElementsByClass(harmony.ChordSymbol)]
    assert chords == ["D/F#", "Bm"]


def test_simplifier_prunes_hand_span_and_applies_eighth_floor() -> None:
    score = stream.Score()
    rh = stream.Part(id="RightHand")
    lh = stream.Part(id="LeftHand")

    m_rh = stream.Measure(number=1)
    m_rh.insert(0.0, harmony.ChordSymbol("C"))
    # Wide 17-semitone chord + 16th-note subdivisions
    m_rh.insert(0.0, chord.Chord([60, 64, 67, 77], quarterLength=0.25))
    m_rh.insert(0.25, note.Note(72, quarterLength=0.25))
    m_rh.insert(0.5, note.Note(74, quarterLength=3.5))
    rh.append(m_rh)

    m_lh = stream.Measure(number=1)
    m_lh.insert(0.0, chord.Chord([36, 43, 48, 55], quarterLength=1.0))  # 19-semitone span
    m_lh.insert(1.0, note.Note(43, quarterLength=1.0))  # Off-beat arpeggio
    m_lh.insert(2.0, note.Note(48, quarterLength=2.0))
    lh.append(m_lh)

    score.insert(0.0, rh)
    score.insert(0.0, lh)

    beginner = simplify_score(score, level="beginner", max_hand_span_semitones=12)
    b_rh = list(beginner.parts[0].getElementsByClass(stream.Measure))[0]
    b_lh = list(beginner.parts[1].getElementsByClass(stream.Measure))[0]

    # Chord symbols remain intact
    assert len(list(b_rh.getElementsByClass(harmony.ChordSymbol))) == 1
    # All RH note durations >= 0.5 (8th-note floor)
    assert all(
        float(n.duration.quarterLength) >= 0.5
        for n in b_rh.notes
        if not isinstance(n, harmony.ChordSymbol)
    )
    # LH span <= 12 semitones and off-beat arpeggio at offset 1.0 removed
    for elem in b_lh.notes:
        if isinstance(elem, chord.Chord):
            pitches = [p.midi for p in elem.pitches]
            assert max(pitches) - min(pitches) <= 12
        assert abs(float(elem.offset) % 2.0) < 1e-6


def test_ensure_human_playable_caps_span_and_note_count() -> None:
    score = stream.Score()
    rh = stream.Part(id="RightHand")
    lh = stream.Part(id="LeftHand")

    m_rh = stream.Measure(number=1)
    m_rh.insert(0.0, harmony.ChordSymbol("C"))
    m_rh.insert(0.0, chord.Chord([55, 60, 64, 67, 79], quarterLength=1.0))  # 5 notes, 24-semitone span
    m_rh.insert(1.0, note.Note(96, quarterLength=1.0))  # Extreme rapid jump
    rh.append(m_rh)

    m_lh = stream.Measure(number=1)
    m_lh.insert(0.0, chord.Chord([36, 40, 43, 48, 55], quarterLength=2.0))  # 5 notes, 19-semitone span
    lh.append(m_lh)

    score.insert(0.0, rh)
    score.insert(0.0, lh)

    playable = ensure_human_playable(score, max_hand_span_semitones=12, max_rh_notes=3, max_lh_notes=3)
    for part in playable.parts:
        for el in part.recurse().notes:
            if isinstance(el, harmony.ChordSymbol):
                continue
            if isinstance(el, chord.Chord):
                pitches = [p.midi for p in el.pitches]
                assert len(pitches) <= 3
                assert max(pitches) - min(pitches) <= 12
    # ChordSymbol preserved
    assert len(list(playable.recurse().getElementsByClass(harmony.ChordSymbol))) == 1
