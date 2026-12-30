"""Two-pass Treble (Right Hand) & Bass (Left Hand) voice separation and Grand Staff builder."""

from __future__ import annotations

from collections import defaultdict

from music21 import chord, clef, instrument, key, layout, metadata, meter, note, stream, tempo

from src.audio.transcriber import PedalEvent
from src.config import ConverterConfig
from src.symbolic.cleaner import (
    apply_ottava_brackets,
    consolidate_micro_rests_in_part,
    enforce_eighth_note_grid_and_legato_fill,
    split_awkward_durations_with_ties,
    strip_leading_empty_measures,
    strip_trailing_empty_measures,
)
from src.symbolic.expressive import (
    attach_arpeggio_marks,
    attach_dynamics_and_accents,
    attach_sustain_pedal_markings,
)
from src.symbolic.quantizer import QuantizedNote, QuantizedTimeline, parse_beats_per_measure


def split_voices_two_pass(
    notes: list[QuantizedNote],
    config: ConverterConfig | None = None,
) -> tuple[list[QuantizedNote], list[QuantizedNote]]:
    """Split quantized notes into Right-Hand (Treble) and Left-Hand (Bass) streams."""
    active_config = config or ConverterConfig()
    rh_notes: list[QuantizedNote] = []
    lh_notes: list[QuantizedNote] = []
    unassigned: list[QuantizedNote] = []

    # Pass A: Route isolated vocals/bass stems directly
    for item in notes:
        if item.source_stem == "vocals":
            rh_notes.append(item)
        elif item.source_stem == "bass":
            lh_notes.append(item)
        else:
            unassigned.append(item)

    if not unassigned:
        return rh_notes, lh_notes

    # Pass B: Symbolic Skyline + Continuity Penalty for solo piano / instrumental stems
    frames: dict[float, list[QuantizedNote]] = defaultdict(list)
    for item in unassigned:
        frames[round(item.onset_quarters, 6)].append(item)

    prev_melody_pitch: int | None = None
    prev_melody_velocity: int = 80
    prev_bass_pitch: int | None = None

    for onset_q in sorted(frames.keys()):
        frame_notes = sorted(frames[onset_q], key=lambda n: n.pitch_midi)
        if len(frame_notes) == 1:
            single = frame_notes[0]
            if single.pitch_midi >= 60:
                rh_notes.append(single)
                prev_melody_pitch = single.pitch_midi
                prev_melody_velocity = single.velocity
            else:
                lh_notes.append(single)
                prev_bass_pitch = single.pitch_midi
            continue

        # 1. Select RH lead melody note above G3 (55) using Skyline + jump penalty
        melody_candidates = [n for n in frame_notes if n.pitch_midi >= active_config.melody_min_midi_pitch]
        chosen_melody: QuantizedNote | None = None
        if melody_candidates:
            best_score = float("-inf")
            for cand in melody_candidates:
                jump_penalty = 0.0
                if (
                    prev_melody_pitch is not None
                    and abs(cand.pitch_midi - prev_melody_pitch) > active_config.melody_jump_penalty_semitones
                    and cand.velocity < prev_melody_velocity
                ):
                    jump_penalty = active_config.melody_jump_penalty_weight
                score = float(cand.pitch_midi) + (cand.velocity * 0.05) - jump_penalty
                if score > best_score:
                    best_score = score
                    chosen_melody = cand

        if chosen_melody is not None:
            rh_notes.append(chosen_melody)
            prev_melody_pitch = chosen_melody.pitch_midi
            prev_melody_velocity = chosen_melody.velocity

        # 2. Select LH bass anchor (lowest pitch <= C3 or below Middle C)
        is_strong_beat = abs((onset_q % 2.0)) < 1e-6
        bass_candidates = [
            n for n in frame_notes if n is not chosen_melody and n.pitch_midi < 60
        ]
        chosen_bass: QuantizedNote | None = None
        if bass_candidates:
            best_bass_score = float("-inf")
            for cand in bass_candidates:
                # Penalize rapid octave pops (+12 semitones short note right after bass anchor)
                octave_pop_penalty = 0.0
                if (
                    prev_bass_pitch is not None
                    and cand.pitch_midi - prev_bass_pitch == 12
                    and cand.duration_quarters < 0.5
                    and not is_strong_beat
                ):
                    octave_pop_penalty = 15.0
                bass_score = (
                    float(60 - cand.pitch_midi)
                    + (cand.duration_quarters * 4.0)
                    + (4.0 if is_strong_beat else 0.0)
                    - octave_pop_penalty
                )
                if bass_score > best_bass_score:
                    best_bass_score = bass_score
                    chosen_bass = cand

        if chosen_bass is not None:
            lh_notes.append(chosen_bass)
            prev_bass_pitch = chosen_bass.pitch_midi

        # 3. Route remaining inner harmony notes
        for item in frame_notes:
            if item is chosen_melody or item is chosen_bass:
                continue
            if item.pitch_midi >= 60:
                rh_notes.append(item)
            else:
                lh_notes.append(item)

    # 4. Collision-aware re-routing of wide simultaneous RH clusters (> max_hand_span_semitones)
    return reroute_wide_rh_clusters_collision_aware(rh_notes, lh_notes, config=active_config)


def _populate_part_measures(
    part: stream.Part,
    notes: list[QuantizedNote],
    beats_per_measure: float,
    total_measures: int,
    time_signature_str: str,
    tempo_bpm: float,
    clef_obj: clef.Clef,
) -> None:
    """Fill a music21 Part with clean, non-overlapping Measures, chords, and rests."""
    by_measure: dict[int, dict[float, list[QuantizedNote]]] = defaultdict(lambda: defaultdict(list))
    for item in notes:
        measure_idx = int(item.onset_quarters // beats_per_measure)
        local_onset = round(item.onset_quarters - (measure_idx * beats_per_measure), 6)
        by_measure[measure_idx][local_onset].append(item)

    for measure_idx in range(total_measures):
        measure = stream.Measure(number=measure_idx + 1)
        if measure_idx == 0:
            measure.insert(0.0, clef_obj)
            measure.insert(0.0, meter.TimeSignature(time_signature_str))
            if isinstance(clef_obj, clef.TrebleClef):
                mm = tempo.MetronomeMark(text=f"Tempo {int(round(tempo_bpm))} BPM", number=round(tempo_bpm))
                measure.insert(0.0, mm)

        onset_groups = by_measure.get(measure_idx, {})
        sorted_onsets = sorted(onset_groups.keys())
        cursor = 0.0

        for idx, onset in enumerate(sorted_onsets):
            if onset > cursor + 1e-6:
                gap = round(onset - cursor, 6)
                measure.insert(cursor, note.Rest(quarterLength=gap))
                cursor = onset

            group = onset_groups[onset]
            next_onset = sorted_onsets[idx + 1] if idx + 1 < len(sorted_onsets) else beats_per_measure
            max_allowed_dur = max(0.25, round(next_onset - onset, 6))
            raw_dur = max(n.duration_quarters for n in group)
            dur = min(raw_dur, max_allowed_dur, round(beats_per_measure - cursor, 6))
            if dur <= 0.0:
                continue

            unique_pitches = sorted({n.pitch_midi for n in group})
            avg_vel = int(round(sum(n.velocity for n in group) / len(group)))
            if len(unique_pitches) == 1:
                elem: note.NotRest = note.Note(unique_pitches[0], quarterLength=dur)
            else:
                elem = chord.Chord(unique_pitches, quarterLength=dur)
            elem.volume.velocity = avg_vel
            measure.insert(cursor, elem)
            cursor = round(cursor + dur, 6)

        if cursor < beats_per_measure - 1e-6:
            remaining = round(beats_per_measure - cursor, 6)
            measure.insert(cursor, note.Rest(quarterLength=remaining))

        part.append(measure)


def split_dense_treble_into_two_voices(rh_part: stream.Part) -> None:
    """Only split a Treble measure into 2 voices when events genuinely overlap in time.

    Homophonic chord-to-single-note transitions (e.g. 2-note chord -> 1-note melody -> 2-note chord)
    stay in ONE single voice so no orphan rests appear beneath single notes when there is no silence.
    """
    from music21 import harmony

    for measure in rh_part.getElementsByClass(stream.Measure):
        sounding = sorted(
            [e for e in measure.notes if not isinstance(e, harmony.ChordSymbol)],
            key=lambda e: float(e.offset),
        )
        if len(sounding) < 2:
            continue

        # Detect whether any two events actually overlap in time (true independent polyphony)
        has_time_overlap = any(
            float(sounding[i].offset) + float(sounding[i].duration.quarterLength) > float(sounding[i + 1].offset) + 1e-6
            for i in range(len(sounding) - 1)
        )
        if not has_time_overlap:
            continue

        # If every event is strictly non-overlapping homophonic notes/chords, skip splitting.
        bar_len = float(measure.barDuration.quarterLength) if measure.barDuration else 4.0
        v1 = stream.Voice(id="1")
        v2 = stream.Voice(id="2")

        events_with_offsets = [(float(e.offset), e) for e in sounding]
        for e in sounding:
            measure.remove(e)
        for r in list(measure.getElementsByClass(note.Rest)):
            measure.remove(r)

        v1_cursor = 0.0
        v2_cursor = 0.0
        for off, elem in events_with_offsets:
            dur = float(elem.duration.quarterLength)
            if off >= v1_cursor - 1e-6:
                if off > v1_cursor + 1e-6:
                    v1.insert(v1_cursor, note.Rest(quarterLength=round(off - v1_cursor, 6)))
                elem.stemDirection = "up"
                v1.insert(off, elem)
                v1_cursor = round(off + dur, 6)
            else:
                if off > v2_cursor + 1e-6:
                    v2.insert(v2_cursor, note.Rest(quarterLength=round(off - v2_cursor, 6)))
                elem.stemDirection = "down"
                v2.insert(off, elem)
                v2_cursor = round(off + dur, 6)

        if v1_cursor < bar_len - 1e-6:
            v1.insert(v1_cursor, note.Rest(quarterLength=round(bar_len - v1_cursor, 6)))
        if v2_cursor > 0.0 and v2_cursor < bar_len - 1e-6:
            v2.insert(v2_cursor, note.Rest(quarterLength=round(bar_len - v2_cursor, 6)))

        measure.insert(0.0, v1)
        if len(v2.notes) > 0:
            measure.insert(0.0, v2)


def build_grand_staff_score(
    timeline: QuantizedTimeline,
    rh_notes: list[QuantizedNote],
    lh_notes: list[QuantizedNote],
    config: ConverterConfig | None = None,
    title: str = "Piano Transcription",
    pedal_events: list[PedalEvent] | None = None,
    beat_times_seconds: object | None = None,
    rolled_chord_onsets_seconds: list[float] | None = None,
) -> stream.Score:
    """Construct a clean Grand Staff music21 Score with Treble & Bass parts and ottava brackets."""
    active_config = config or ConverterConfig()
    beats_per_measure = parse_beats_per_measure(timeline.time_signature_str)

    score = stream.Score()
    score.metadata = metadata.Metadata()
    clean_title = title.strip() or "Piano Transcription"
    if clean_title.lower() == "1 fragment":
        clean_title = "Piano Transcription"
    score.metadata.title = clean_title

    rh_part = stream.Part(id="RightHand")
    rh_part.partName = ""
    rh_part.partAbbreviation = ""
    rh_part.insert(0.0, instrument.Piano())

    lh_part = stream.Part(id="LeftHand")
    lh_part.partName = ""
    lh_part.partAbbreviation = ""
    lh_part.insert(0.0, instrument.Piano())

    _populate_part_measures(
        rh_part,
        rh_notes,
        beats_per_measure,
        timeline.total_measures,
        timeline.time_signature_str,
        timeline.tempo_bpm,
        clef.TrebleClef(),
    )
    _populate_part_measures(
        lh_part,
        lh_notes,
        beats_per_measure,
        timeline.total_measures,
        timeline.time_signature_str,
        timeline.tempo_bpm,
        clef.BassClef(),
    )

    if timeline.detected_key_sharps != 0:
        for part in (rh_part, lh_part):
            first_m = list(part.getElementsByClass(stream.Measure))[0]
            first_m.insert(0.0, key.KeySignature(timeline.detected_key_sharps))

    consolidate_micro_rests_in_part(rh_part, max_rest_quarters=active_config.micro_rest_max_quarters)
    consolidate_micro_rests_in_part(lh_part, max_rest_quarters=active_config.micro_rest_max_quarters)

    score.insert(0.0, rh_part)
    score.insert(0.0, lh_part)
    score.insert(0.0, layout.StaffGroup([rh_part, lh_part], name="Piano", symbol="brace", barTogether=True))

    extra_trimmed_bars = strip_leading_empty_measures(score)
    strip_trailing_empty_measures(score)
    enforce_eighth_note_grid_and_legato_fill(score)
    split_awkward_durations_with_ties(score)
    split_dense_treble_into_two_voices(rh_part)

    # Apply Ottava brackets AFTER all note-mutating passes so spanner object references remain intact
    apply_ottava_brackets(rh_part, is_treble=True, config=active_config)
    apply_ottava_brackets(lh_part, is_treble=False, config=active_config)

    total_bar_shift = timeline.leading_bars_trimmed + extra_trimmed_bars
    attach_sustain_pedal_markings(
        lh_part,
        pedal_events,
        timeline.tempo_bpm,
        beats_per_measure,
        beat_times_seconds=beat_times_seconds,
        leading_bars_trimmed=total_bar_shift,
        phase_shift_quarters=timeline.phase_shift_quarters,
    )
    attach_dynamics_and_accents(score)
    attach_arpeggio_marks(
        score,
        rolled_chord_onsets_seconds,
        timeline.tempo_bpm,
        beats_per_measure,
        beat_times_seconds=beat_times_seconds,
    )
    return score


def reroute_wide_rh_clusters_collision_aware(
    rh_notes: list[QuantizedNote],
    lh_notes: list[QuantizedNote],
    config: ConverterConfig | None = None,
) -> tuple[list[QuantizedNote], list[QuantizedNote]]:
    """Re-route overflow RH notes (>12 semitone span) to LH only if span & fast-leap stay playable (FR-6.2)."""
    from collections import defaultdict

    active_config = config or ConverterConfig()
    rh_by_onset: dict[float, list[QuantizedNote]] = defaultdict(list)
    lh_by_onset: dict[float, list[QuantizedNote]] = defaultdict(list)
    for n in rh_notes:
        rh_by_onset[round(n.onset_quarters, 4)].append(n)
    for n in lh_notes:
        lh_by_onset[round(n.onset_quarters, 4)].append(n)

    new_rh: list[QuantizedNote] = []
    new_lh: list[QuantizedNote] = list(lh_notes)
    sorted_onsets = sorted(rh_by_onset.keys())

    prev_lh_center: float | None = None
    prev_lh_onset = -10.0

    for onset in sorted_onsets:
        lh_here = lh_by_onset.get(onset, [])
        if lh_here:
            prev_lh_center = sum(n.pitch_midi for n in lh_here) / float(len(lh_here))
            prev_lh_onset = onset

        cluster = sorted(rh_by_onset[onset], key=lambda n: n.pitch_midi)
        while len(cluster) >= 2 and (cluster[-1].pitch_midi - cluster[0].pitch_midi) > active_config.max_hand_span_semitones:
            candidate = cluster[0]
            lh_pitches = [n.pitch_midi for n in lh_here] + [candidate.pitch_midi]
            lh_span_ok = (max(lh_pitches) - min(lh_pitches)) <= active_config.max_hand_span_semitones
            gap_q = onset - prev_lh_onset
            leap_ok = True
            if prev_lh_center is not None and 0.0 <= gap_q <= active_config.fast_leap_window_quarters:
                leap_ok = abs(candidate.pitch_midi - prev_lh_center) <= active_config.max_fast_leap_semitones

            if lh_span_ok and leap_ok:
                cluster.pop(0)
                new_lh.append(candidate)
                lh_here.append(candidate)
                prev_lh_center = sum(n.pitch_midi for n in lh_here) / float(len(lh_here))
                prev_lh_onset = onset
            else:
                # Keep outer melody + highest harmony; drop redundant inner doubling
                if len(cluster) > 2:
                    cluster.pop(1)
                else:
                    cluster.pop(0)
        new_rh.extend(cluster)

    return (
        sorted(new_rh, key=lambda n: (n.onset_quarters, n.pitch_midi)),
        sorted(new_lh, key=lambda n: (n.onset_quarters, n.pitch_midi)),
    )
