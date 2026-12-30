"""Adapter isolating music21 conversion at the engraving boundary (SRS v4.0)."""

from __future__ import annotations

import logging
from collections import defaultdict

from music21 import (
    articulations,
    chord,
    clef,
    dynamics,
    expressions,
    harmony,
    instrument,
    key,
    layout,
    metadata,
    meter,
    note,
    spanner,
    stream,
    tempo,
    tie,
)

from src.symbolic.ir import (
    ChordSymbolIR,
    DynamicIR,
    KeySigEvent,
    MeasureIR,
    NoteEventIR,
    PianoScoreIR,
    TempoEvent,
    TimeSigEvent,
)

logger = logging.getLogger(__name__)


def _to_m21_chord_label(figure: str) -> str:
    """Convert ASCII flat symbols (e.g. 'Bbmaj7') to music21 '-' syntax ('B-maj7')."""
    text = figure.replace("\u266e", "").replace("♮", "").strip()
    if "/" in text:
        main_part, bass_part = text.split("/", 1)
        return f"{_to_m21_chord_label(main_part)}/{_to_m21_chord_label(bass_part)}"
    if len(text) >= 2 and text[1] == "b":
        return f"{text[0]}-{text[2:]}"
    return text


def _build_m21_note_or_chord(events: list[NoteEventIR]) -> note.Note | chord.Chord:
    """Build a music21 Note or Chord from simultaneous IR events."""
    dur = max(0.0625, min(float(ev.duration_q) for ev in events))
    avg_vel = int(round(sum(ev.velocity for ev in events) / len(events)))
    has_arp = any(ev.is_arpeggiated for ev in events)
    has_acc = any(ev.is_accented for ev in events)

    if len(events) == 1:
        ev = events[0]
        obj: note.Note | chord.Chord = note.Note(ev.midi_pitch, quarterLength=dur)
        obj.volume.velocity = max(1, min(127, ev.velocity))
        if ev.tie_type != "none":
            obj.tie = tie.Tie(ev.tie_type)
    else:
        pitches = sorted({ev.midi_pitch for ev in events})
        obj = chord.Chord(pitches, quarterLength=dur)
        obj.volume.velocity = max(1, min(127, avg_vel))
        tie_types = {ev.tie_type for ev in events if ev.tie_type != "none"}
        if len(tie_types) == 1:
            obj.tie = tie.Tie(next(iter(tie_types)))

    if has_arp:
        obj.expressions.append(expressions.ArpeggioMark("normal"))
    if has_acc:
        obj.articulations.append(articulations.Accent())
    return obj


def _populate_voice_stream(target: stream.Measure | stream.Voice, events: list[NoteEventIR], bar_duration_q: float) -> list[note.NotRest]:
    """Populate a measure or voice stream with notes/chords and clean rests."""
    grouped: dict[float, list[NoteEventIR]] = defaultdict(list)
    for ev in events:
        grouped[round(ev.onset_q, 4)].append(ev)

    created: list[note.NotRest] = []
    cursor = 0.0
    for onset in sorted(grouped.keys()):
        if onset >= bar_duration_q - 1e-4:
            continue
        gap = onset - cursor
        if gap > 1e-3:
            target.insert(cursor, note.Rest(quarterLength=round(gap, 4)))
        group = grouped[onset]
        obj = _build_m21_note_or_chord(group)
        if onset + obj.quarterLength > bar_duration_q + 1e-4:
            obj.quarterLength = max(0.0625, round(bar_duration_q - onset, 4))
        target.insert(onset, obj)
        created.append(obj)
        cursor = max(cursor, onset + float(obj.quarterLength))

    if bar_duration_q - cursor > 1e-3:
        target.insert(cursor, note.Rest(quarterLength=round(bar_duration_q - cursor, 4)))
    return created


def ir_to_music21_score(ir: PianoScoreIR) -> stream.Score:
    """Convert a canonical PianoScoreIR into a Grand Staff music21.stream.Score."""
    score = stream.Score()
    score.metadata = metadata.Metadata()
    score.metadata.title = ir.title

    rh_part = stream.Part(id="RightHand")
    rh_part.partName = "Piano"
    rh_part.insert(0.0, instrument.Piano())
    lh_part = stream.Part(id="LeftHand")
    lh_part.partName = ""
    lh_part.insert(0.0, instrument.Piano())

    ts_by_measure = {ts.measure_index: ts for ts in ir.time_signatures}
    ks_by_measure = {ks.measure_index: ks for ks in ir.key_signatures}
    primary_bpm = ir.tempo_map[0].bpm if ir.tempo_map else 120.0

    rh_measure_notes: dict[int, list[note.NotRest]] = {}
    lh_measure_notes: dict[int, list[note.NotRest]] = {}

    for m_idx, m_ir in enumerate(ir.measures):
        is_pickup = m_idx == 0 and ir.pickup_quarters > 0.0
        m_num = 0 if is_pickup else (m_ir.index if ir.pickup_quarters == 0.0 else m_ir.index)
        rh_m = stream.Measure(number=m_num)
        lh_m = stream.Measure(number=m_num)

        if m_idx == 0:
            rh_m.insert(0.0, clef.TrebleClef())
            lh_m.insert(0.0, clef.BassClef())
            mm = tempo.MetronomeMark(text=f"Tempo {int(round(primary_bpm))} BPM", number=round(primary_bpm))
            mm.style.absoluteY = 52
            rh_m.insert(0.0, mm)
            if is_pickup:
                ts0 = ir.active_time_signature(0)
                rh_m.paddingLeft = max(0.0, ts0.measure_duration_q - m_ir.duration_q)
                lh_m.paddingLeft = rh_m.paddingLeft

        if m_ir.index in ts_by_measure or m_idx == 0:
            ts_ev = ts_by_measure.get(m_ir.index, ir.active_time_signature(m_ir.index))
            rh_m.insert(0.0, meter.TimeSignature(ts_ev.ratio_string))
            lh_m.insert(0.0, meter.TimeSignature(ts_ev.ratio_string))

        if m_ir.index in ks_by_measure or m_idx == 0:
            ks_ev = ks_by_measure.get(m_ir.index, ir.active_key_signature(m_ir.index))
            rh_m.insert(0.0, key.KeySignature(ks_ev.fifths))
            lh_m.insert(0.0, key.KeySignature(ks_ev.fifths))

        # Populate RH voices
        non_empty_rh = [v for v in m_ir.rh_voices if v]
        if len(non_empty_rh) <= 1:
            created_rh = _populate_voice_stream(rh_m, non_empty_rh[0] if non_empty_rh else [], m_ir.duration_q)
        else:
            created_rh = []
            for v_idx, v_events in enumerate(non_empty_rh, start=1):
                voice = stream.Voice(id=str(v_idx))
                created_rh.extend(_populate_voice_stream(voice, v_events, m_ir.duration_q))
                rh_m.insert(0.0, voice)
        rh_measure_notes[m_ir.index] = created_rh

        # Populate LH voices
        non_empty_lh = [v for v in m_ir.lh_voices if v]
        if len(non_empty_lh) <= 1:
            created_lh = _populate_voice_stream(lh_m, non_empty_lh[0] if non_empty_lh else [], m_ir.duration_q)
        else:
            created_lh = []
            for v_idx, v_events in enumerate(non_empty_lh, start=1):
                voice = stream.Voice(id=str(v_idx))
                created_lh.extend(_populate_voice_stream(voice, v_events, m_ir.duration_q))
                lh_m.insert(0.0, voice)
        lh_measure_notes[m_ir.index] = created_lh

        # Attach chord symbols to RightHand measure
        for cs_ir in m_ir.chords:
            try:
                cs_obj = harmony.ChordSymbol(_to_m21_chord_label(cs_ir.figure))
                cs_obj.placement = "above"
                rh_m.insert(cs_ir.onset_q, cs_obj)
            except Exception as exc:
                logger.warning("Skipping invalid chord symbol '%s' in bar %d: %s", cs_ir.figure, m_ir.index, exc)

        # Attach dynamics
        for dyn_ir in m_ir.dynamics:
            dyn_obj = dynamics.Dynamic(dyn_ir.marking)
            rh_m.insert(dyn_ir.onset_q, dyn_obj)

        rh_part.append(rh_m)
        lh_part.append(lh_m)

    # Attach measure-boundary-snapped Ottava spanners directly on the Part stream (FR-8.3)
    # transposing=False keeps MusicXML <pitch> at sounding pitch so Verovio/MuseScore
    # shift the visual notehead INTO the staff instead of double-shifting off it.
    for ott in ir.ottava_spans:
        note_map = rh_measure_notes if ott.hand == "rh" else lh_measure_notes
        target_part = rh_part if ott.hand == "rh" else lh_part
        spanned_notes: list[note.NotRest] = []
        for idx in range(ott.start_measure_index, ott.end_measure_index + 1):
            spanned_notes.extend(note_map.get(idx, []))
        if len(spanned_notes) >= 2:
            target_part.insert(0.0, spanner.Ottava(spanned_notes, type=ott.ottava_type, transposing=False))

    score.insert(0.0, rh_part)
    score.insert(0.0, lh_part)
    score.insert(0.0, layout.StaffGroup([rh_part, lh_part], name="Piano", symbol="brace"))
    return score


def music21_score_to_ir(score: stream.Score) -> PianoScoreIR:
    """Convert a Grand Staff music21.stream.Score into a canonical PianoScoreIR."""
    parts = list(score.parts)
    if not parts:
        return PianoScoreIR(title=str(score.metadata.title if score.metadata and score.metadata.title else "Untitled"))

    rh_part = parts[0]
    lh_part = parts[1] if len(parts) > 1 else None
    title = str(score.metadata.title) if score.metadata and score.metadata.title else "Untitled"

    ir = PianoScoreIR(title=title)
    rh_measures = list(rh_part.getElementsByClass(stream.Measure))
    lh_measures = list(lh_part.getElementsByClass(stream.Measure)) if lh_part else []

    for mm in rh_part.recurse().getElementsByClass(tempo.MetronomeMark):
        if mm.number is not None:
            ir.tempo_map.append(TempoEvent(offset_q=float(mm.getOffsetInHierarchy(rh_part)), bpm=float(mm.number)))
    if not ir.tempo_map:
        ir.tempo_map.append(TempoEvent(offset_q=0.0, bpm=120.0))

    running_q = 0.0
    for idx, rh_m in enumerate(rh_measures):
        lh_m = lh_measures[idx] if idx < len(lh_measures) else None
        for ts in rh_m.getElementsByClass(meter.TimeSignature):
            ir.time_signatures.append(TimeSigEvent(measure_index=idx, numerator=int(ts.numerator), denominator=int(ts.denominator)))
        for ks in rh_m.getElementsByClass(key.KeySignature):
            ir.key_signatures.append(KeySigEvent(measure_index=idx, fifths=int(ks.sharps), mode="major"))

        active_ts = ir.active_time_signature(idx)
        bar_dur = float(rh_m.duration.quarterLength) if rh_m.duration.quarterLength > 0 else active_ts.measure_duration_q
        if idx == 0 and getattr(rh_m, "paddingLeft", 0.0) > 0:
            ir.pickup_quarters = max(0.0, active_ts.measure_duration_q - float(rh_m.paddingLeft))

        def _extract_voices(m_obj: stream.Measure | None) -> list[list[NoteEventIR]]:
            if m_obj is None:
                return [[]]
            voices = list(m_obj.getElementsByClass(stream.Voice))
            containers = voices if voices else [m_obj]
            out_voices: list[list[NoteEventIR]] = []
            for container in containers:
                ev_list: list[NoteEventIR] = []
                for elem in container.notes:
                    if isinstance(elem, harmony.ChordSymbol):
                        continue
                    onset = float(elem.offset)
                    dur = float(elem.quarterLength)
                    vel = int(elem.volume.velocity) if elem.volume and elem.volume.velocity is not None else 80
                    t_type = elem.tie.type if elem.tie is not None else "none"
                    is_arp = any(isinstance(e, expressions.ArpeggioMark) for e in elem.expressions)
                    is_acc = any(isinstance(a, articulations.Accent) for a in elem.articulations)
                    if isinstance(elem, note.Note):
                        ev_list.append(NoteEventIR(int(elem.pitch.midi), onset, dur, vel, t_type, is_arp, is_acc))
                    elif isinstance(elem, chord.Chord):
                        for p in elem.pitches:
                            ev_list.append(NoteEventIR(int(p.midi), onset, dur, vel, t_type, is_arp, is_acc))
                out_voices.append(ev_list)
            return out_voices or [[]]

        chords_ir = [
            ChordSymbolIR(onset_q=float(cs.offset), figure=str(cs.figure))
            for cs in rh_m.getElementsByClass(harmony.ChordSymbol)
        ]
        dyns_ir = [
            DynamicIR(onset_q=float(d.offset), marking=str(d.value))
            for d in rh_m.getElementsByClass(dynamics.Dynamic)
        ]

        ir.measures.append(
            MeasureIR(
                index=idx,
                start_q=running_q,
                duration_q=bar_dur,
                rh_voices=_extract_voices(rh_m),
                lh_voices=_extract_voices(lh_m),
                chords=chords_ir,
                dynamics=dyns_ir,
            )
        )
        running_q += bar_dur

    if not ir.time_signatures:
        ir.time_signatures.append(TimeSigEvent(measure_index=0, numerator=4, denominator=4))
    if not ir.key_signatures:
        ir.key_signatures.append(KeySigEvent(measure_index=0, fifths=0, mode="major"))
    return ir
