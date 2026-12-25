"""Post-processing score simplifier (hand-span capping, inner-voice thinning, 8th-note floor)."""

from __future__ import annotations

import copy

from music21 import chord, harmony, note, stream

from src.config import SimplificationLevel


def _prune_chord_to_span(
    pitches_midi: list[int],
    max_notes: int,
    max_span_semitones: int,
    keep_highest: bool,
) -> list[int]:
    """Reduce a chord to <= max_notes within <= max_span_semitones."""
    unique = sorted(set(pitches_midi))
    if not unique:
        return []

    anchor = unique[-1] if keep_highest else unique[0]
    within_span = [p for p in unique if abs(p - anchor) <= max_span_semitones]
    if not within_span:
        within_span = [anchor]

    if len(within_span) <= max_notes:
        return within_span

    if keep_highest:
        # Keep top melody note + lowest supporting note(s) within span
        return sorted([within_span[0]] + within_span[-(max_notes - 1):]) if max_notes > 1 else [within_span[-1]]
    # LH: keep bass root + closest upper note(s)
    return within_span[:max_notes]


def _quantize_measure_to_eighth_floor(measure: stream.Measure, is_left_hand: bool) -> None:
    """Snap sub-8th-note rhythms to >= 0.5 quarterLength and thin busy LH arpeggios."""
    elements = sorted(
        [e for e in measure.notes if not isinstance(e, harmony.ChordSymbol)],
        key=lambda e: float(e.offset),
    )
    if not elements:
        return

    beats_per_bar = float(measure.barDuration.quarterLength) if measure.barDuration else 4.0
    snapped_slots: dict[float, note.NotRest] = {}

    for elem in elements:
        raw_offset = float(elem.offset)
        snapped_offset = round(raw_offset * 2.0) / 2.0  # 8th-note grid (0.5)
        if snapped_offset >= beats_per_bar:
            continue

        # In beginner LH, thin off-beat arpeggio notes (keep Beat 1 and Beat 3 anchors)
        if is_left_hand and abs(snapped_offset % 2.0) > 1e-6:
            continue

        if snapped_offset not in snapped_slots:
            snapped_slots[snapped_offset] = elem

    for elem in elements:
        measure.remove(elem)

    # Remove existing rests and rebuild clean non-overlapping 8th/half-note measure
    for rest_elem in list(measure.getElementsByClass(note.Rest)):
        measure.remove(rest_elem)

    sorted_offsets = sorted(snapped_slots.keys())
    cursor = 0.0
    for idx, onset in enumerate(sorted_offsets):
        if onset > cursor + 1e-6:
            measure.insert(cursor, note.Rest(quarterLength=round(onset - cursor, 6)))
            cursor = onset
        elem = snapped_slots[onset]
        next_onset = sorted_offsets[idx + 1] if idx + 1 < len(sorted_offsets) else beats_per_bar
        target_dur = max(0.5, round(float(elem.duration.quarterLength) * 2.0) / 2.0)
        dur = min(target_dur, round(next_onset - onset, 6), round(beats_per_bar - cursor, 6))
        if dur <= 0.0:
            continue
        elem.duration.quarterLength = dur
        measure.insert(cursor, elem)
        cursor = round(cursor + dur, 6)

    if cursor < beats_per_bar - 1e-6:
        measure.insert(cursor, note.Rest(quarterLength=round(beats_per_bar - cursor, 6)))


def ensure_human_playable(
    score: stream.Score,
    max_hand_span_semitones: int = 12,
    max_rh_notes: int = 3,
    max_lh_notes: int = 3,
    max_fast_leap_semitones: int = 15,
) -> stream.Score:
    """Guarantee a score is playable by two normal human hands (<=1 octave span, <=3 notes/hand, no impossible leaps)."""
    playable = copy.deepcopy(score)

    for part_idx, part in enumerate(playable.parts):
        is_left_hand = part_idx > 0
        max_notes = max_lh_notes if is_left_hand else max_rh_notes
        prev_anchor_midi: int | None = None
        prev_end_abs_q: float = -10.0

        for measure in part.getElementsByClass(stream.Measure):
            m_offset = float(measure.offset)
            containers = [measure] + list(measure.getElementsByClass(stream.Voice))
            for container in containers:
                sounding = sorted(
                    [el for el in container.notes if not isinstance(el, harmony.ChordSymbol)],
                    key=lambda e: float(e.offset),
                )
                for elem in sounding:
                    abs_onset = m_offset + float(elem.offset)
                    gap_q = abs_onset - prev_end_abs_q
                    dur_q = float(elem.duration.quarterLength)

                    if isinstance(elem, chord.Chord):
                        pruned = _prune_chord_to_span(
                            [p.midi for p in elem.pitches],
                            max_notes=max_notes,
                            max_span_semitones=max_hand_span_semitones,
                            keep_highest=not is_left_hand,
                        )
                        if len(pruned) == 1:
                            rep = note.Note(pruned[0], quarterLength=dur_q)
                            rep.volume = elem.volume
                            rep.tie = elem.tie
                            rep.articulations = list(elem.articulations)
                            rep.expressions = list(elem.expressions)
                            container.replace(elem, rep)
                            target_el: note.NotRest = rep
                        else:
                            elem.pitches = [note.Note(p).pitch for p in pruned]
                            target_el = elem
                    else:
                        target_el = elem

                    # Smooth extreme rapid single-hand leaps (> 15 semitones across <= 16th-note gap)
                    cur_pitches = (
                        [target_el.pitch.midi]
                        if isinstance(target_el, note.Note)
                        else [p.midi for p in target_el.pitches]
                    )
                    cur_anchor = cur_pitches[-1] if not is_left_hand else cur_pitches[0]
                    if (
                        prev_anchor_midi is not None
                        and gap_q <= 0.25
                        and abs(cur_anchor - prev_anchor_midi) > max_fast_leap_semitones
                    ):
                        shift = -12 if cur_anchor > prev_anchor_midi else 12
                        if isinstance(target_el, note.Note):
                            target_el.pitch.midi = max(21, min(108, target_el.pitch.midi + shift))
                        elif isinstance(target_el, chord.Chord):
                            new_midis = [max(21, min(108, p.midi + shift)) for p in target_el.pitches]
                            target_el.pitches = [note.Note(m).pitch for m in sorted(set(new_midis))]
                        cur_anchor = (
                            target_el.pitch.midi
                            if isinstance(target_el, note.Note)
                            else (target_el.pitches[-1].midi if not is_left_hand else target_el.pitches[0].midi)
                        )

                    prev_anchor_midi = cur_anchor
                    prev_end_abs_q = max(prev_end_abs_q, abs_onset + dur_q)

    return playable


def simplify_score(
    score: stream.Score,
    level: SimplificationLevel = "intermediate",
    max_hand_span_semitones: int = 12,
) -> stream.Score:
    """Simplify a finalized Grand Staff score without re-running audio transcription."""
    if level not in ("original", "intermediate", "beginner"):
        raise ValueError(f"Unsupported simplification level: '{level}'")
    if level == "original":
        return copy.deepcopy(score)

    simplified = copy.deepcopy(score)
    rh_max_notes = 1 if level == "beginner" else 2
    lh_max_notes = 2 if level == "beginner" else 3

    for part_idx, part in enumerate(simplified.parts):
        is_left_hand = part_idx > 0
        max_notes = lh_max_notes if is_left_hand else rh_max_notes

        for measure in part.getElementsByClass(stream.Measure):
            for elem in list(measure.notes):
                if isinstance(elem, harmony.ChordSymbol):
                    continue
                if isinstance(elem, chord.Chord):
                    pruned = _prune_chord_to_span(
                        [p.midi for p in elem.pitches],
                        max_notes=max_notes,
                        max_span_semitones=max_hand_span_semitones,
                        keep_highest=not is_left_hand,
                    )
                    if len(pruned) == 1:
                        replacement = note.Note(pruned[0], quarterLength=elem.duration.quarterLength)
                        replacement.volume = elem.volume
                        measure.replace(elem, replacement)
                    else:
                        elem.pitches = [note.Note(p).pitch for p in pruned]

            if level == "beginner":
                _quantize_measure_to_eighth_floor(measure, is_left_hand=is_left_hand)

    return simplified
