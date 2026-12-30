"""Notation hygiene: overtone ghost filtering, octave folding, micro-rest consolidation, and 8va/8vb brackets."""

from __future__ import annotations

from music21 import chord, harmony, key, note, spanner, stream, tie

from src.audio.transcriber import RawNoteEvent
from src.config import ConverterConfig
from src.symbolic.quantizer import QuantizedNote


def detect_rolled_chord_onsets(notes: list[RawNoteEvent]) -> list[float]:
    """Detect arpeggiated/rolled chords (3+ notes spanning 18ms-100ms) tolerating small MIDI jitter."""
    if len(notes) < 3:
        return []
    sorted_notes = sorted(notes, key=lambda n: (n.start_seconds, n.pitch_midi))
    rolled_onsets: list[float] = []
    idx = 0
    while idx < len(sorted_notes):
        group = [sorted_notes[idx]]
        next_idx = idx + 1
        while next_idx < len(sorted_notes) and (sorted_notes[next_idx].start_seconds - group[0].start_seconds) <= 0.100:
            group.append(sorted_notes[next_idx])
            next_idx += 1

        if len(group) >= 3:
            span = group[-1].start_seconds - group[0].start_seconds
            unique_pitches = len({n.pitch_midi for n in group})
            lowest_note = min(group, key=lambda n: n.pitch_midi)
            highest_note = max(group, key=lambda n: n.pitch_midi)
            if span >= 0.018 and unique_pitches >= 3 and abs(highest_note.start_seconds - lowest_note.start_seconds) >= 0.018:
                # Skip flagging chords inside rapid dense scalar runs (>= 5 distinct onsets within +-0.5s)
                anchor_t = group[0].start_seconds
                nearby_onsets = {
                    round(n.start_seconds, 2)
                    for n in sorted_notes
                    if abs(n.start_seconds - anchor_t) <= 0.50 and abs(n.start_seconds - anchor_t) > 0.100
                }
                if len(nearby_onsets) < 5:
                    rolled_onsets.append(anchor_t)
        idx = next_idx
    return rolled_onsets


def declutter_raw_notes(
    notes: list[RawNoteEvent],
    tempo_bpm: float = 120.0,
) -> list[RawNoteEvent]:
    """Stage 1 4-stage pre-quantization filter: 40ms/roll clustering, adaptive velocity, <55ms blips, overtones."""
    if not notes:
        return []

    rolled_anchors = detect_rolled_chord_onsets(notes)
    sorted_notes = sorted(notes, key=lambda n: (n.start_seconds, -n.velocity, n.pitch_midi))

    # 1. Onset Clustering (40ms normal, up to 100ms when inside a detected rolled chord)
    clusters: list[list[RawNoteEvent]] = []
    for item in sorted_notes:
        if clusters:
            anchor = clusters[-1][0].start_seconds
            is_in_roll = any(abs(anchor - ra) <= 0.020 for ra in rolled_anchors)
            tol = 0.100 if is_in_roll else 0.040
            if (item.start_seconds - anchor) <= tol:
                clusters[-1].append(item)
                continue
        clusters.append([item])

    clustered: list[RawNoteEvent] = []
    for group in clusters:
        anchor_start = min(n.start_seconds for n in group)
        for n in group:
            clustered.append(
                RawNoteEvent(
                    pitch_midi=n.pitch_midi,
                    start_seconds=anchor_start,
                    end_seconds=max(anchor_start + 0.02, n.end_seconds),
                    velocity=n.velocity,
                    source_stem=n.source_stem,
                )
            )

    # 2. Adaptive Velocity Gate (< 22 or < 0.28 * local 2-bar mean, floored at 18)
    two_bar_sec = max(2.0, (8.0 * 60.0) / max(30.0, tempo_bpm))
    half_win = two_bar_sec / 2.0
    vel_filtered: list[RawNoteEvent] = []
    for idx, cand in enumerate(clustered):
        local_vels = [
            other.velocity
            for other in clustered
            if abs(other.start_seconds - cand.start_seconds) <= half_win
        ]
        local_mean = sum(local_vels) / float(len(local_vels)) if local_vels else float(cand.velocity)
        adaptive_thresh = max(18.0, 0.28 * local_mean)
        if cand.velocity < 22 or float(cand.velocity) < adaptive_thresh:
            continue
        vel_filtered.append(cand)

    # 3. Micro-Duration Blip Removal (< 55ms unless loud >= 65 and part of a scalar run)
    blip_filtered: list[RawNoteEvent] = []
    for idx, cand in enumerate(vel_filtered):
        if cand.duration_seconds >= 0.055:
            blip_filtered.append(cand)
            continue
        has_loud_neighbor = False
        if cand.velocity >= 65:
            for j in (idx - 1, idx + 1):
                if 0 <= j < len(vel_filtered):
                    nb = vel_filtered[j]
                    if nb.velocity >= 65 and 0.04 <= abs(nb.start_seconds - cand.start_seconds) <= 0.16:
                        has_loud_neighbor = True
                        break
        if has_loud_neighbor:
            blip_filtered.append(cand)

    # 4. Overtone Ghost Suppression (+12, +19, +24 semitones above simultaneous louder note, vel < 0.40 * fund)
    keep_flags = [True] * len(blip_filtered)
    for idx, cand in enumerate(blip_filtered):
        for other_idx in range(len(blip_filtered)):
            if other_idx == idx or not keep_flags[other_idx]:
                continue
            fund = blip_filtered[other_idx]
            if abs(cand.start_seconds - fund.start_seconds) > 0.040:
                continue
            if (cand.pitch_midi - fund.pitch_midi) in (12, 19, 24) and cand.velocity < 0.40 * fund.velocity:
                keep_flags[idx] = False
                break

    return [item for item, keep in zip(blip_filtered, keep_flags) if keep]


def filter_overtone_ghosts(
    notes: list[QuantizedNote],
    config: ConverterConfig | None = None,
) -> list[QuantizedNote]:
    """Remove low-velocity harmonic overtone ghosts (+12, +19, +24 semitones) above louder fundamentals."""
    active_config = config or ConverterConfig()
    if not notes:
        return []

    sorted_notes = sorted(notes, key=lambda n: (n.onset_quarters, n.pitch_midi))
    keep_flags = [True] * len(sorted_notes)

    for idx, candidate in enumerate(sorted_notes):
        for other_idx in range(idx):
            fundamental = sorted_notes[other_idx]
            if not keep_flags[other_idx]:
                continue
            if abs(candidate.onset_quarters - fundamental.onset_quarters) > active_config.overtone_onset_tolerance_quarters:
                continue
            interval = candidate.pitch_midi - fundamental.pitch_midi
            if interval in active_config.overtone_intervals_semitones:
                if candidate.velocity <= fundamental.velocity * active_config.overtone_velocity_ratio_threshold:
                    keep_flags[idx] = False
                    break

    return [item for item, keep in zip(sorted_notes, keep_flags) if keep]


def clamp_and_fold_register(
    notes: list[QuantizedNote],
    config: ConverterConfig | None = None,
) -> list[QuantizedNote]:
    """Fold out-of-range pitches by octaves into the playable piano register (A1-C6)."""
    active_config = config or ConverterConfig()
    min_pitch = active_config.min_piano_midi_pitch
    max_pitch = active_config.max_piano_midi_pitch

    folded: list[QuantizedNote] = []
    for item in notes:
        pitch = item.pitch_midi
        while pitch < min_pitch:
            pitch += 12
        while pitch > max_pitch:
            pitch -= 12
        folded.append(
            QuantizedNote(
                pitch_midi=pitch,
                onset_quarters=item.onset_quarters,
                duration_quarters=item.duration_quarters,
                velocity=item.velocity,
                source_stem=item.source_stem,
            )
        )
    return folded


def clean_quantized_notes(
    notes: list[QuantizedNote],
    config: ConverterConfig | None = None,
    is_solo_piano: bool = False,
) -> list[QuantizedNote]:
    """Apply overtone ghost filtering and (for non-solo-piano) playable register octave folding."""
    active_config = config or ConverterConfig()
    without_ghosts = filter_overtone_ghosts(notes, config=active_config)
    if is_solo_piano and not active_config.fold_register_for_solo_piano:
        # Preserve full 88-key A0-C8 range on solo piano
        return [
            item
            for item in without_ghosts
            if active_config.solo_piano_min_midi_pitch <= item.pitch_midi <= active_config.solo_piano_max_midi_pitch
        ]
    return clamp_and_fold_register(without_ghosts, config=active_config)


STANDARD_REST_DURATIONS: tuple[float, ...] = (4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.25)


def _split_clean_rest_durations(total_quarters: float) -> list[float]:
    """Decompose a rest length into clean standard durations without double-dotted rests."""
    remaining = round(total_quarters * 4.0) / 4.0
    parts: list[float] = []
    for unit in STANDARD_REST_DURATIONS:
        while remaining >= unit - 1e-6:
            parts.append(unit)
            remaining = round(remaining - unit, 6)
    return parts


def consolidate_micro_rests_in_part(
    part: stream.Part,
    max_rest_quarters: float = 0.25,
) -> None:
    """Merge micro-rests into preceding notes and eliminate double-dotted rests."""
    for measure in part.getElementsByClass(stream.Measure):
        elements = list(measure.notesAndRests)
        if not elements:
            continue

        to_remove: list[note.Rest] = []
        last_sounding: note.Note | chord.Chord | None = None

        for elem in elements:
            if isinstance(elem, harmony.ChordSymbol):
                continue
            if isinstance(elem, (note.Note, chord.Chord)):
                last_sounding = elem
            elif isinstance(elem, note.Rest):
                rest_len = float(elem.duration.quarterLength)
                is_double_dotted = round(rest_len * 4.0) / 4.0 not in STANDARD_REST_DURATIONS
                if last_sounding is not None and (0.0 < rest_len <= max_rest_quarters or is_double_dotted):
                    last_sounding.duration.quarterLength = round(
                        float(last_sounding.duration.quarterLength) + rest_len, 6
                    )
                    to_remove.append(elem)
                else:
                    last_sounding = None

        for rest_elem in to_remove:
            measure.remove(rest_elem)

        # Normalize any remaining non-standard rests into clean standard rest durations
        for rest_elem in list(measure.getElementsByClass(note.Rest)):
            rest_len = float(rest_elem.duration.quarterLength)
            if round(rest_len, 6) not in STANDARD_REST_DURATIONS and rest_len > 0.0:
                offset_q = float(rest_elem.offset)
                measure.remove(rest_elem)
                cursor = offset_q
                for clean_dur in _split_clean_rest_durations(rest_len):
                    measure.insert(cursor, note.Rest(quarterLength=clean_dur))
                    cursor = round(cursor + clean_dur, 6)


def respell_score_to_key_polarity(
    score: stream.Score,
    keys_per_measure: list[key.Key],
) -> None:
    """Ensure all note spellings in each measure match the active local key's sharp/flat polarity."""
    if not keys_per_measure:
        return
    for part in score.parts:
        for idx, measure in enumerate(part.getElementsByClass(stream.Measure)):
            active_key = keys_per_measure[min(idx, len(keys_per_measure) - 1)]
            prefer_sharps = active_key.sharps >= 0
            for elem in measure.notes:
                if isinstance(elem, harmony.ChordSymbol):
                    continue
                pitches = [elem.pitch] if isinstance(elem, note.Note) else list(elem.pitches)
                for p in pitches:
                    if p.accidental is None:
                        continue
                    if prefer_sharps and p.accidental.alter < 0:
                        enh = p.getEnharmonic()
                        p.name = enh.name
                        p.octave = enh.octave
                    elif not prefer_sharps and p.accidental.alter > 0:
                        enh = p.getEnharmonic()
                        p.name = enh.name
                        p.octave = enh.octave


def strip_leading_empty_measures(score: stream.Score) -> int:
    """Remove leading all-rest measures across all parts so measure 1 begins with notes."""
    parts = list(score.parts)
    if not parts:
        return 0
    part_measures = [list(p.getElementsByClass(stream.Measure)) for p in parts]
    min_len = min(len(ms) for ms in part_measures)
    leading_empty = 0
    for idx in range(min_len):
        has_note = any(
            any(not isinstance(elem, harmony.ChordSymbol) for elem in ms[idx].notes)
            for ms in part_measures
        )
        if has_note:
            break
        leading_empty += 1

    if leading_empty == 0 or leading_empty >= min_len:
        return 0

    # Preserve measure 1 metadata (clef, key, time sig, tempo) onto the new measure 1
    from music21 import clef, meter, tempo

    for part, ms in zip(parts, part_measures):
        new_first = ms[leading_empty]
        for meta_cls in (clef.Clef, meter.TimeSignature, key.KeySignature, tempo.MetronomeMark):
            if not new_first.getElementsByClass(meta_cls):
                for item in ms[0].getElementsByClass(meta_cls):
                    new_first.insert(0.0, item)
        for old_m in ms[:leading_empty]:
            part.remove(old_m)
        for num, m in enumerate(part.getElementsByClass(stream.Measure), start=1):
            m.number = num
    return leading_empty


def strip_trailing_empty_measures(score: stream.Score) -> int:
    """Remove trailing all-rest measures across all parts so the score ends on real music."""
    parts = list(score.parts)
    if not parts:
        return 0
    part_measures = [list(p.getElementsByClass(stream.Measure)) for p in parts]
    min_len = min(len(ms) for ms in part_measures)
    if min_len <= 1:
        return 0

    trailing_empty = 0
    for idx in range(min_len - 1, -1, -1):
        has_note = any(
            any(not isinstance(elem, harmony.ChordSymbol) for elem in ms[idx].notes)
            for ms in part_measures
        )
        if has_note:
            break
        trailing_empty += 1

    if trailing_empty == 0 or trailing_empty >= min_len:
        return 0

    for part, ms in zip(parts, part_measures):
        for old_m in ms[len(ms) - trailing_empty :]:
            part.remove(old_m)
    return trailing_empty


def enforce_eighth_note_grid_and_legato_fill(score: stream.Score) -> None:
    """Clean note offsets/durations per measure without stacking beats, capping <=4 RH / <=3 LH."""
    for part_idx, part in enumerate(score.parts):
        max_simultaneous = 4 if part_idx == 0 else 3
        for measure in part.getElementsByClass(stream.Measure):
            bar_len = float(measure.barDuration.quarterLength) if measure.barDuration else 4.0
            sounding = sorted(
                [e for e in measure.notes if not isinstance(e, harmony.ChordSymbol)],
                key=lambda e: float(e.offset),
            )
            if not sounding:
                continue

            # Capture offsets BEFORE measure.remove(elem) because music21 resets offset to 0.0 on removal
            sounding_with_offsets = [(float(e.offset), e) for e in sounding]

            # Remove all notes and rests from measure (keeping clefs, signatures, chords, tempo)
            for elem in sounding:
                measure.remove(elem)
            for rest_elem in list(measure.getElementsByClass(note.Rest)):
                measure.remove(rest_elem)

            # Group notes ONLY if their quantized offsets are strictly identical (< 1e-4)
            grouped_slots: dict[float, list[note.NotRest]] = {}
            for raw_offset, elem in sounding_with_offsets:
                onset = round(round(raw_offset * 4.0) / 4.0, 4)
                if onset >= bar_len:
                    continue
                matched_key = next((k for k in grouped_slots if abs(k - onset) < 1e-4), None)
                if matched_key is None:
                    grouped_slots[onset] = [elem]
                else:
                    grouped_slots[matched_key].append(elem)

            sorted_onsets = sorted(grouped_slots.keys())
            # Eliminate spurious leading 16th rest at bar start by shifting the first attack to Beat 1
            if sorted_onsets and 0.0 < sorted_onsets[0] <= 0.25:
                first_group = grouped_slots.pop(sorted_onsets[0])
                grouped_slots.setdefault(0.0, []).extend(first_group)
                sorted_onsets = sorted(grouped_slots.keys())
            built_elements: list[tuple[float, note.NotRest]] = []
            cursor = 0.0

            for idx, onset in enumerate(sorted_onsets):
                gap = round(onset - cursor, 6)
                if gap > 0.25:
                    for clean_rest in _split_clean_rest_durations(gap):
                        measure.insert(cursor, note.Rest(quarterLength=clean_rest))
                        cursor = round(cursor + clean_rest, 6)
                elif gap > 1e-6 and built_elements:
                    # Legato fill only for micro-rests <= 0.25q
                    _, prev_elem = built_elements[-1]
                    prev_elem.duration.quarterLength = round(float(prev_elem.duration.quarterLength) + gap, 6)
                    cursor = onset
                elif gap > 1e-6:
                    for clean_rest in _split_clean_rest_durations(gap):
                        measure.insert(cursor, note.Rest(quarterLength=clean_rest))
                        cursor = round(cursor + clean_rest, 6)

                group = grouped_slots[onset]
                pitch_vel_dur: dict[int, tuple[int, float]] = {}
                for g in group:
                    vel = int(g.volume.velocity or 80)
                    dur_val = float(g.duration.quarterLength)
                    pitches = [g.pitch.midi] if isinstance(g, note.Note) else [p.midi for p in g.pitches]
                    for p_midi in pitches:
                        prev = pitch_vel_dur.get(p_midi)
                        if prev is None or vel > prev[0]:
                            pitch_vel_dur[p_midi] = (vel, dur_val)

                # Cap simultaneous notes per hand keeping highest-velocity notes
                ranked = sorted(pitch_vel_dur.items(), key=lambda kv: (-kv[1][0], kv[0]))[:max_simultaneous]
                unique_pitches = sorted(kv[0] for kv in ranked)
                avg_vel = int(round(sum(kv[1][0] for kv in ranked) / len(ranked)))
                raw_dur = max(kv[1][1] for kv in ranked)

                next_onset = sorted_onsets[idx + 1] if idx + 1 < len(sorted_onsets) else bar_len
                max_avail = round(next_onset - cursor, 6)
                snapped_dur = max(0.25, round(raw_dur * 4.0) / 4.0)
                if 0.0 < round(max_avail - snapped_dur, 6) <= 0.25:
                    snapped_dur = max_avail
                dur = min(snapped_dur, max_avail)
                if dur <= 0.0 or not unique_pitches:
                    continue

                merged_elem: note.NotRest = (
                    note.Note(unique_pitches[0], quarterLength=dur)
                    if len(unique_pitches) == 1
                    else chord.Chord(unique_pitches, quarterLength=dur)
                )
                merged_elem.volume.velocity = avg_vel
                measure.insert(cursor, merged_elem)
                built_elements.append((cursor, merged_elem))
                cursor = round(cursor + dur, 6)

            if cursor < bar_len - 1e-6:
                rem = round(bar_len - cursor, 6)
                if rem <= 0.25 and built_elements:
                    _, last_elem = built_elements[-1]
                    last_elem.duration.quarterLength = round(float(last_elem.duration.quarterLength) + rem, 6)
                else:
                    for clean_rest in _split_clean_rest_durations(rem):
                        measure.insert(cursor, note.Rest(quarterLength=clean_rest))
                        cursor = round(cursor + clean_rest, 6)


CLEAN_NOTE_DURATIONS: tuple[float, ...] = (4.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.25)


def _decompose_clean_note_durations(total_quarters: float) -> list[float]:
    """Decompose any duration into clean note values with zero triple-dotted (dots >= 3) notes."""
    remaining = round(total_quarters * 4.0) / 4.0
    parts: list[float] = []
    for unit in CLEAN_NOTE_DURATIONS:
        while remaining >= unit - 1e-6:
            parts.append(unit)
            remaining = round(remaining - unit, 6)
    return parts or [0.25]


def split_awkward_durations_with_ties(score: stream.Score) -> None:
    """Eliminate triple-dotted notes (dots >= 3) and split awkward Beat-3 crossings with clean ties."""
    for part in score.parts:
        for measure in part.getElementsByClass(stream.Measure):
            bar_len = float(measure.barDuration.quarterLength) if measure.barDuration else 4.0
            sounding = [e for e in list(measure.notes) if not isinstance(e, harmony.ChordSymbol)]
            for elem in sounding:
                onset = float(elem.offset)
                dur = float(elem.duration.quarterLength)
                rounded_dur = round(dur * 4.0) / 4.0
                crosses_beat3_awkwardly = (
                    bar_len >= 4.0
                    and onset < 2.0 - 1e-6
                    and (onset + rounded_dur) > 2.0 + 1e-6
                    and rounded_dur not in (2.0, 3.0, 4.0)
                )
                needs_split = (rounded_dur not in CLEAN_NOTE_DURATIONS) or crosses_beat3_awkwardly
                if not needs_split:
                    continue

                measure.remove(elem)
                if crosses_beat3_awkwardly:
                    first_span = round(2.0 - onset, 6)
                    second_span = round(rounded_dur - first_span, 6)
                    pieces = _decompose_clean_note_durations(first_span) + _decompose_clean_note_durations(second_span)
                else:
                    pieces = _decompose_clean_note_durations(rounded_dur)

                cursor = onset
                for p_idx, piece_dur in enumerate(pieces):
                    if isinstance(elem, note.Note):
                        piece_el: note.NotRest = note.Note(elem.pitch, quarterLength=piece_dur)
                    else:
                        piece_el = chord.Chord(elem.pitches, quarterLength=piece_dur)
                    piece_el.volume = elem.volume
                    if len(pieces) > 1:
                        if p_idx == 0:
                            piece_el.tie = tie.Tie("start")
                        elif p_idx == len(pieces) - 1:
                            piece_el.tie = tie.Tie("stop")
                        else:
                            piece_el.tie = tie.Tie("continue")
                    measure.insert(cursor, piece_el)
                    cursor = round(cursor + piece_dur, 6)


def _measure_pitches(measure: stream.Measure) -> list[int]:
    pitches: list[int] = []
    for elem in measure.notes:
        if isinstance(elem, note.Note):
            pitches.append(elem.pitch.midi)
        elif isinstance(elem, chord.Chord):
            pitches.extend(p.midi for p in elem.pitches)
    return pitches


def apply_ottava_brackets(
    part: stream.Part,
    is_treble: bool,
    config: ConverterConfig | None = None,
) -> None:
    """Wrap sustained extreme register passages (2+ bars) in 8va or 8vb Ottava spanners."""
    active_config = config or ConverterConfig()
    measures = list(part.getElementsByClass(stream.Measure))
    min_bars = active_config.ottava_min_consecutive_bars

    run_notes: list[note.NotRest] = []
    run_bar_count = 0

    def _flush_run() -> None:
        nonlocal run_notes, run_bar_count
        if run_bar_count >= min_bars and len(run_notes) >= 2:
            ottava_type = "8va" if is_treble else "8vb"
            # transposing=False keeps MusicXML <pitch> at sounding pitch so Verovio
            # shifts visual noteheads INTO the staff rather than double-shifting them off.
            part.insert(0, spanner.Ottava(run_notes, type=ottava_type, transposing=False))
        run_notes = []
        run_bar_count = 0

    for measure in measures:
        pitches = _measure_pitches(measure)
        if not pitches:
            _flush_run()
            continue

        mean_pitch = sum(pitches) / float(len(pitches))
        if is_treble:
            high_count = sum(1 for p in pitches if p >= active_config.ottava_treble_threshold_midi)
            qualifies = (
                mean_pitch >= active_config.ottava_treble_mean_threshold_midi
                or high_count >= active_config.ottava_treble_min_high_notes
            )
        else:
            low_ratio = sum(1 for p in pitches if p <= active_config.ottava_bass_threshold_midi) / float(len(pitches))
            qualifies = mean_pitch <= float(active_config.ottava_bass_threshold_midi) or low_ratio >= 0.50

        if qualifies:
            run_bar_count += 1
            run_notes.extend([el for el in measure.recurse().notes if not isinstance(el, harmony.ChordSymbol)])
        else:
            _flush_run()

    _flush_run()


def split_measure_note_for_meter(
    onset_q: float,
    duration_q: float,
    time_signature: tuple[int, int] = (4, 4),
) -> list[tuple[float, float]]:
    """Split an intra-bar note duration at meter-appropriate boundaries (FR-5.4)."""
    num, den = time_signature
    bar_q = float(num) * (4.0 / float(den))
    start = max(0.0, onset_q)
    end = min(bar_q, start + duration_q)
    if end <= start + 1e-6:
        return []

    dur = end - start
    if (num, den) == (4, 4):
        if abs(dur - 4.0) < 1e-4 and abs(start) < 1e-4:
            return [(start, dur)]
        if abs(dur - 2.0) < 1e-4 and (abs(start) < 1e-4 or abs(start - 2.0) < 1e-4):
            return [(start, dur)]
        if start < 2.0 - 1e-4 and end > 2.0 + 1e-4:
            return [(start, 2.0 - start), (2.0, end - 2.0)]
        return [(start, dur)]

    if (num, den) == (3, 4):
        return [(start, dur)]

    if (num, den) == (6, 8):
        if abs(dur - 3.0) < 1e-4 and abs(start) < 1e-4:
            return [(start, dur)]
        if start < 1.5 - 1e-4 and end > 1.5 + 1e-4:
            return [(start, 1.5 - start), (1.5, end - 1.5)]
        return [(start, dur)]

    return [(start, dur)]


def split_note_across_barlines(
    midi_pitch: int,
    global_onset_q: float,
    duration_q: float,
    velocity: int,
    time_signature: tuple[int, int] = (4, 4),
    source_stem: str = "piano",
) -> list[tuple[int, "NoteEventIR"]]:
    """Split a note spanning barlines into tied (measure_index, NoteEventIR) segments (FR-5.4)."""
    from src.symbolic.ir import NoteEventIR

    num, den = time_signature
    bar_q = float(num) * (4.0 / float(den))
    if duration_q <= 1e-6:
        return []

    raw_segments: list[tuple[int, float, float]] = []
    remaining = float(duration_q)
    cursor_q = float(global_onset_q)

    while remaining > 1e-6:
        m_idx = int(cursor_q // bar_q)
        local_onset = cursor_q - (m_idx * bar_q)
        take = min(remaining, bar_q - local_onset)
        for seg_onset, seg_dur in split_measure_note_for_meter(local_onset, take, time_signature):
            raw_segments.append((m_idx, round(seg_onset, 6), round(seg_dur, 6)))
        cursor_q += take
        remaining -= take

    out: list[tuple[int, NoteEventIR]] = []
    total = len(raw_segments)
    for idx, (m_idx, local_onset, seg_dur) in enumerate(raw_segments):
        if total == 1:
            t_type = "none"
        elif idx == 0:
            t_type = "start"
        elif idx == total - 1:
            t_type = "stop"
        else:
            t_type = "continue"
        out.append(
            (
                m_idx,
                NoteEventIR(
                    midi_pitch=midi_pitch,
                    onset_q=local_onset,
                    duration_q=seg_dur,
                    velocity=velocity,
                    tie_type=t_type,  # type: ignore[arg-type]
                    source_stem=source_stem,
                ),
            )
        )
    return out


def compute_ottava_spans_ir(
    ir: "PianoScoreIR",
    config: ConverterConfig | None = None,
) -> list["OttavaSpanIR"]:
    """Compute measure-boundary-snapped OttavaSpanIR runs (FR-8.3)."""
    from src.symbolic.ir import OttavaSpanIR

    active_config = config or ConverterConfig()
    spans: list[OttavaSpanIR] = []
    min_bars = active_config.ottava_min_consecutive_bars

    for hand in ("rh", "lh"):
        is_treble = hand == "rh"
        run_start: int | None = None
        run_end: int | None = None
        run_len = 0

        def _flush() -> None:
            nonlocal run_start, run_end, run_len
            if run_start is not None and run_end is not None and run_len >= min_bars:
                spans.append(
                    OttavaSpanIR(
                        hand=hand,  # type: ignore[arg-type]
                        ottava_type="8va" if is_treble else "8vb",
                        start_measure_index=run_start,
                        end_measure_index=run_end,
                    )
                )
            run_start = None
            run_end = None
            run_len = 0

        for m_ir in ir.measures:
            voices = m_ir.rh_voices if is_treble else m_ir.lh_voices
            pitches = [n.midi_pitch for v in voices for n in v]
            if not pitches:
                _flush()
                continue
            mean_pitch = sum(pitches) / float(len(pitches))
            if is_treble:
                high_count = sum(1 for p in pitches if p >= active_config.ottava_treble_threshold_midi)
                qualifies = (
                    mean_pitch >= active_config.ottava_treble_mean_threshold_midi
                    or high_count >= active_config.ottava_treble_min_high_notes
                )
            else:
                low_ratio = sum(1 for p in pitches if p <= active_config.ottava_bass_threshold_midi) / float(len(pitches))
                qualifies = mean_pitch <= float(active_config.ottava_bass_threshold_midi) or low_ratio >= 0.50

            if qualifies:
                if run_start is None:
                    run_start = m_ir.index
                run_end = m_ir.index
                run_len += 1
            else:
                _flush()
        _flush()

    return spans
