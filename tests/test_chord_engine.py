"""Unit tests for the hybrid symbolic + audio chord engine."""

from __future__ import annotations

from music21 import chord, clef, harmony, note, stream

from src.config import ConverterConfig
from src.symbolic.chord_engine import detect_and_attach_chords


def _make_two_part_score(
    bar_specs: list[tuple[list[tuple[int, float, float]], list[tuple[int, float, float]]]],
) -> stream.Score:
    score = stream.Score()
    rh = stream.Part(id="RightHand")
    lh = stream.Part(id="LeftHand")
    for idx, (rh_items, lh_items) in enumerate(bar_specs, start=1):
        m_rh = stream.Measure(number=idx)
        m_lh = stream.Measure(number=idx)
        if idx == 1:
            m_rh.insert(0.0, clef.TrebleClef())
            m_lh.insert(0.0, clef.BassClef())
        for pitch_midi, offset_q, dur_q in rh_items:
            m_rh.insert(offset_q, note.Note(pitch_midi, quarterLength=dur_q))
        for pitch_midi, offset_q, dur_q in lh_items:
            m_lh.insert(offset_q, note.Note(pitch_midi, quarterLength=dur_q))
        rh.append(m_rh)
        lh.append(m_lh)
    score.insert(0.0, rh)
    score.insert(0.0, lh)
    return score


def test_chord_engine_detects_standard_progression_with_slash_chord() -> None:
    # Bar 1: C major (C3 bass, E4-G4-C5)
    # Bar 2: A minor (A2 bass, E4-A4-C5)
    # Bar 3: F major (F2 bass, F4-A4-C5)
    # Bar 4: C/E slash chord (E3 bass, C4-G4-C5)
    bars = [
        ([(64, 0.0, 4.0), (67, 0.0, 4.0), (72, 0.0, 4.0)], [(48, 0.0, 4.0)]),
        ([(64, 0.0, 4.0), (69, 0.0, 4.0), (72, 0.0, 4.0)], [(45, 0.0, 4.0)]),
        ([(65, 0.0, 4.0), (69, 0.0, 4.0), (72, 0.0, 4.0)], [(41, 0.0, 4.0)]),
        ([(60, 0.0, 4.0), (67, 0.0, 4.0), (72, 0.0, 4.0)], [(52, 0.0, 4.0)]),
    ]
    score = _make_two_part_score(bars)
    events = detect_and_attach_chords(score, config=ConverterConfig())
    symbols = [e.symbol for e in events]
    assert symbols[0] == "C"
    assert symbols[1] == "Am"
    assert symbols[2] == "F"
    assert symbols[3] == "C/E"

    attached = list(score.parts[0].recurse().getElementsByClass(harmony.ChordSymbol))
    assert len(attached) >= 4


def test_chord_engine_detects_pedal_point_slash_chords() -> None:
    # 3 consecutive bars with static E2 (40) bass pedal while upper triads shift E -> A -> B
    bars = [
        ([(64, 0.0, 4.0), (68, 0.0, 4.0), (71, 0.0, 4.0)], [(40, 0.0, 4.0)]),  # E/E -> E
        ([(69, 0.0, 4.0), (73, 0.0, 4.0), (76, 0.0, 4.0)], [(40, 0.0, 4.0)]),  # A/E
        ([(71, 0.0, 4.0), (75, 0.0, 4.0), (78, 0.0, 4.0)], [(40, 0.0, 4.0)]),  # B/E
    ]
    score = _make_two_part_score(bars)
    events = detect_and_attach_chords(score, config=ConverterConfig())
    symbols = [e.symbol for e in events]
    assert symbols[0] == "E"
    assert symbols[1] == "A/E"
    assert symbols[2] == "B/E"
    assert all(e.is_pedal_bass for e in events)


def test_chord_engine_ignores_ornamental_16th_runs() -> None:
    # Bar 1: solid C major chord + off-beat 16th-note chromatic passing tones
    rh_notes = [
        (64, 0.0, 4.0),
        (67, 0.0, 4.0),
        (72, 0.0, 4.0),
        # Rapid 16th-note ornamental run off the beat
        (66, 0.25, 0.25),
        (68, 0.50, 0.25),
        (70, 0.75, 0.25),
        (73, 1.25, 0.25),
    ]
    lh_notes = [(48, 0.0, 4.0)]
    score = _make_two_part_score([(rh_notes, lh_notes)])
    events = detect_and_attach_chords(score, config=ConverterConfig())
    assert events[0].symbol == "C"


def test_chord_engine_handles_flat_key_chords_without_music21_crash() -> None:
    # Bar 1: Bbmaj7 (Bb2 bass, D4-F4-A4-Bb4)
    # Bar 2: Eb/Bb slash chord (Bb2 bass, Eb4-G4-Bb4)
    bars = [
        ([(62, 0.0, 4.0), (65, 0.0, 4.0), (69, 0.0, 4.0), (70, 0.0, 4.0)], [(46, 0.0, 4.0)]),
        ([(63, 0.0, 4.0), (67, 0.0, 4.0), (70, 0.0, 4.0)], [(46, 0.0, 4.0)]),
    ]
    score = _make_two_part_score(bars)
    events = detect_and_attach_chords(score, config=ConverterConfig())
    assert len(events) >= 1
    attached = [cs.figure for cs in score.parts[0].recurse().getElementsByClass(harmony.ChordSymbol)]
    assert len(attached) >= 1


def test_chord_engine_inserts_mid_song_key_signature_on_modulation() -> None:
    from music21 import key

    # 8 bars in C major (C-F-G-C x2) followed by 8 bars in E major (E-A-B-E x2)
    c_bars = [
        ([(60, 0.0, 4.0), (64, 0.0, 4.0), (67, 0.0, 4.0)], [(48, 0.0, 4.0)]),
        ([(65, 0.0, 4.0), (69, 0.0, 4.0), (72, 0.0, 4.0)], [(41, 0.0, 4.0)]),
        ([(62, 0.0, 4.0), (67, 0.0, 4.0), (71, 0.0, 4.0)], [(43, 0.0, 4.0)]),
        ([(60, 0.0, 4.0), (64, 0.0, 4.0), (67, 0.0, 4.0)], [(48, 0.0, 4.0)]),
    ] * 2
    e_bars = [
        ([(64, 0.0, 4.0), (68, 0.0, 4.0), (71, 0.0, 4.0)], [(40, 0.0, 4.0)]),
        ([(69, 0.0, 4.0), (73, 0.0, 4.0), (76, 0.0, 4.0)], [(45, 0.0, 4.0)]),
        ([(66, 0.0, 4.0), (71, 0.0, 4.0), (75, 0.0, 4.0)], [(47, 0.0, 4.0)]),
        ([(64, 0.0, 4.0), (68, 0.0, 4.0), (71, 0.0, 4.0)], [(40, 0.0, 4.0)]),
    ] * 2
    score = _make_two_part_score(c_bars + e_bars)
    detect_and_attach_chords(score, config=ConverterConfig())

    rh_ks = list(score.parts[0].recurse().getElementsByClass(key.KeySignature))
    lh_ks = list(score.parts[1].recurse().getElementsByClass(key.KeySignature))
    assert len(rh_ks) >= 2
    assert len(lh_ks) >= 2
    assert any(ks.sharps == 4 for ks in rh_ks)
    assert any(ks.sharps == 4 for ks in lh_ks)
