"""Hybrid symbolic + audio chroma chord recognition with local key windows and pedal-point detection."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from music21 import chord, harmony, key, note, pitch, stream

from src.config import ConverterConfig
from src.symbolic.cleaner import respell_score_to_key_polarity

PITCH_CLASS_NAMES_SHARP: tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
)
PITCH_CLASS_NAMES_FLAT: tuple[str, ...] = (
    "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"
)

# Chord templates as pitch-class intervals from root
CHORD_TEMPLATES: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7),         # Major triad
    "m": (0, 3, 7),        # Minor triad
    "7": (0, 4, 7, 10),    # Dominant 7th
    "maj7": (0, 4, 7, 11), # Major 7th
    "m7": (0, 3, 7, 10),   # Minor 7th
    "dim": (0, 3, 6),      # Diminished
    "sus4": (0, 5, 7),     # Suspended 4th
}


@dataclass(frozen=True)
class DetectedChordEvent:
    """A detected chord symbol anchored to a measure and beat offset."""

    measure_number: int
    offset_quarters: float
    symbol: str
    root_pc: int
    quality: str
    bass_pc: int | None = None
    is_pedal_bass: bool = False


def _pc_to_name(pc: int, prefer_flats: bool = False) -> str:
    names = PITCH_CLASS_NAMES_FLAT if prefer_flats else PITCH_CLASS_NAMES_SHARP
    return names[pc % 12]


def _extract_filtered_notes_in_range(
    score: stream.Score,
    measure_idx: int,
    start_offset: float,
    end_offset: float,
    min_ornament_dur: float,
) -> list[tuple[int, float, float, float]]:
    """Return (midi_pitch, onset_in_bar, duration, beat_strength) filtering ornamental runs."""
    extracted: list[tuple[int, float, float, float]] = []
    for part in score.parts:
        measures = list(part.getElementsByClass(stream.Measure))
        if measure_idx >= len(measures):
            continue
        measure = measures[measure_idx]
        for elem in measure.recurse().notes:
            if isinstance(elem, harmony.ChordSymbol):
                continue
            onset = float(elem.offset)
            dur = float(elem.duration.quarterLength)
            if onset < start_offset - 1e-6 or onset >= end_offset - 1e-6:
                continue

            is_strong_beat = abs(onset % 1.0) < 1e-6
            sustains_past_beat = (onset + dur) > (int(onset) + 1.0 + 1e-6)
            if dur < min_ornament_dur and not is_strong_beat and not sustains_past_beat:
                continue

            beat_strength = 1.5 if abs(onset) < 1e-6 else (1.25 if abs(onset - 2.0) < 1e-6 else 1.0)
            if isinstance(elem, note.Note):
                extracted.append((elem.pitch.midi, onset, dur, beat_strength))
            elif isinstance(elem, chord.Chord):
                for p in elem.pitches:
                    extracted.append((p.midi, onset, dur, beat_strength))
    return extracted


def normalize_enharmonic_key_sharps(sharps: int) -> int:
    """Normalize key signature fifths to the enharmonic spelling with fewest accidentals.

    C# major (7#) -> Db major (5b)
    Cb major (7b) -> B major (5#)
    F# major (6#) -> Gb major (6b)  [consistent canonical choice for 6-accidental twin]
    """
    if sharps >= 7:
        return sharps - 12
    if sharps <= -7:
        return sharps + 12
    if sharps == 6:
        return -6
    return sharps


def normalize_enharmonic_key(k: key.Key) -> key.Key:
    """Return an enharmonically equivalent key.Key using fewest accidentals."""
    norm_sharps = normalize_enharmonic_key_sharps(k.sharps)
    if norm_sharps == k.sharps:
        return k
    ks = key.KeySignature(norm_sharps)
    return ks.asKey(mode=k.mode)


def are_enharmonic_key_signatures(sharps_a: int, sharps_b: int) -> bool:
    """Return True when two key signatures are identical or enharmonic twins (e.g. C# <-> Db)."""
    return (sharps_a - sharps_b) % 12 == 0


def detect_local_keys(
    score: stream.Score,
    window_bars: int = 8,
) -> list[key.Key]:
    """Run Krumhansl-Schmuckler key detection on sliding overlapping N-bar windows."""
    parts = list(score.parts)
    if not parts:
        return [key.Key("C")]
    num_measures = len(list(parts[0].getElementsByClass(stream.Measure)))
    if num_measures == 0:
        return [key.Key("C")]

    half_win = max(1, window_bars // 2)
    local_keys: list[key.Key] = []

    for idx in range(num_measures):
        win_start = max(0, idx - half_win)
        win_end = min(num_measures, idx + half_win)
        window_stream = stream.Stream()
        for part in parts:
            measures = list(part.getElementsByClass(stream.Measure))[win_start:win_end]
            for m in measures:
                for elem in m.notes:
                    if isinstance(elem, note.Note):
                        window_stream.append(note.Note(elem.pitch, quarterLength=elem.duration.quarterLength))
                    elif isinstance(elem, chord.Chord):
                        window_stream.append(chord.Chord(elem.pitches, quarterLength=elem.duration.quarterLength))
        if len(window_stream.notes) >= 3:
            try:
                detected = normalize_enharmonic_key(window_stream.analyze("key"))
                local_keys.append(detected)
                continue
            except Exception:
                pass
        local_keys.append(local_keys[-1] if local_keys else key.Key("C"))

    return local_keys


def _compute_pitch_class_histogram(
    notes_data: list[tuple[int, float, float, float]],
    exclude_lowest_bass: bool = False,
) -> tuple[np.ndarray, int | None]:
    """Compute weighted 12-bin pitch-class histogram and lowest bass pitch class."""
    hist = np.zeros(12, dtype=np.float64)
    if not notes_data:
        return hist, None

    lowest_midi = min(item[0] for item in notes_data)
    lowest_pc = lowest_midi % 12

    for midi_pitch, _, dur, beat_strength in notes_data:
        if exclude_lowest_bass and midi_pitch == lowest_midi:
            continue
        register_boost = 1.4 if midi_pitch <= 52 else 1.0
        weight = max(0.1, dur) * beat_strength * register_boost
        hist[midi_pitch % 12] += weight

    total = float(np.sum(hist))
    if total > 0.0:
        hist /= total
    return hist, lowest_pc


def _audio_chroma_for_window(
    audio_chroma: np.ndarray | None,
    chroma_times: np.ndarray | None,
    start_sec: float,
    end_sec: float,
) -> np.ndarray | None:
    if audio_chroma is None or chroma_times is None or chroma_times.size == 0:
        return None
    mask = (chroma_times >= start_sec) & (chroma_times < end_sec)
    if not np.any(mask):
        return None
    mean_vec = np.mean(audio_chroma[:, mask], axis=1)
    norm = float(np.linalg.norm(mean_vec))
    return (mean_vec / norm) if norm > 0.0 else None


def _score_chord_candidates(
    sym_hist: np.ndarray,
    bass_pc: int | None,
    audio_vec: np.ndarray | None,
    prev_root_pc: int | None,
    local_key: key.Key,
    force_exclude_bass_root: bool = False,
) -> tuple[int, str]:
    """Score chord templates using symbolic histogram, audio chroma, and transition prior."""
    best_score = float("-inf")
    best_root = 0
    best_quality = ""
    key_pcs = {p.pitchClass for p in local_key.pitches}

    for root_pc in range(12):
        for quality, intervals in CHORD_TEMPLATES.items():
            template = np.zeros(12, dtype=np.float64)
            for iv in intervals:
                template[(root_pc + iv) % 12] = 1.0
            template_norm = template / np.linalg.norm(template)

            sym_score = float(np.dot(sym_hist, template_norm))
            non_chord_penalty = float(np.sum(sym_hist[template == 0.0])) * 0.45
            score = sym_score - non_chord_penalty

            if bass_pc is not None and not force_exclude_bass_root:
                if root_pc == bass_pc:
                    score += 0.25
                elif (bass_pc - root_pc) % 12 in intervals:
                    score += 0.10

            if audio_vec is not None:
                audio_sim = float(np.dot(audio_vec, template_norm))
                score = (0.70 * score) + (0.30 * audio_sim)

            if root_pc in key_pcs:
                score += 0.08
            if prev_root_pc is not None and root_pc == prev_root_pc:
                score += 0.16
            # Stronger triad preference so sus4 only triggers when the major/minor 3rd is absent
            if quality in ("", "m"):
                score += 0.22

            if score > best_score:
                best_score = score
                best_root = root_pc
                best_quality = quality

    return best_root, best_quality


def _to_music21_chord_label(ascii_label: str) -> str:
    """Convert ASCII flat root/bass (e.g. 'Bbmaj7', 'C/Eb') to music21 syntax ('B-maj7', 'C/E-')."""
    return re.sub(r"(^|/)([A-G])b", r"\1\2-", ascii_label)


def sanitize_chord_symbol_text(symbol: str) -> str:
    """Replace Unicode music glyphs with clean ASCII equivalents to prevent missing-glyph boxes."""
    replacements = {
        "♭": "b",
        "♯": "#",
        "ø": "m7b5",
        "°": "dim",
        "Δ": "maj7",
        "−": "m",
        "／": "/",
        "♮": "",
        "\u266d": "b",
        "\u266f": "#",
        "\u266e": "",
    }
    cleaned = symbol
    for src_char, dst_char in replacements.items():
        cleaned = cleaned.replace(src_char, dst_char)
    return "".join(ch for ch in cleaned if 32 <= ord(ch) < 127)


def _format_chord_symbol(
    root_pc: int,
    quality: str,
    bass_pc: int | None,
    prefer_flats: bool,
    force_slash_pedal: bool = False,
    allow_slash: bool = True,
) -> str:
    root_name = _pc_to_name(root_pc, prefer_flats=prefer_flats)
    symbol = f"{root_name}{quality}"
    if bass_pc is not None and bass_pc != root_pc and (allow_slash or force_slash_pedal):
        intervals = CHORD_TEMPLATES.get(quality, (0, 4, 7))
        if force_slash_pedal or ((bass_pc - root_pc) % 12 in intervals):
            bass_name = _pc_to_name(bass_pc, prefer_flats=prefer_flats)
            symbol = f"{symbol}/{bass_name}"
    return sanitize_chord_symbol_text(symbol)


def detect_and_attach_chords(
    score: stream.Score,
    config: ConverterConfig | None = None,
    tempo_bpm: float = 120.0,
    audio_chroma: np.ndarray | None = None,
    chroma_frame_times_seconds: np.ndarray | None = None,
    is_full_mix: bool = False,
) -> list[DetectedChordEvent]:
    """Detect chord symbols (with pedal-point and slash-chord support) and attach above treble staff."""
    active_config = config or ConverterConfig()
    parts = list(score.parts)
    if not parts:
        return []

    rh_part = parts[0]
    rh_measures = list(rh_part.getElementsByClass(stream.Measure))
    if not rh_measures:
        return []

    local_keys = detect_local_keys(score, window_bars=active_config.local_key_window_bars)
    existing_ks = list(list(parts[0].getElementsByClass(stream.Measure))[0].getElementsByClass(key.KeySignature))
    if existing_ks:
        global_key = normalize_enharmonic_key(existing_ks[0].asKey())
    else:
        try:
            global_key = normalize_enharmonic_key(score.analyze("key"))
        except Exception:
            global_key = normalize_enharmonic_key(local_keys[0]) if local_keys else key.Key("C")

    for part in parts:
        first_m = list(part.getElementsByClass(stream.Measure))[0]
        for ks_item in list(first_m.getElementsByClass(key.KeySignature)):
            first_m.remove(ks_item)
        first_m.insert(0.0, key.KeySignature(global_key.sharps))

    # Emit mid-song KeySignature changes on both staves when allowed & held for >= key_change_min_bars
    allow_key_changes = (not is_full_mix) or active_config.allow_mid_song_key_changes_fullmix
    min_modulation_bars = active_config.key_change_min_bars
    active_sharps = global_key.sharps
    section_keys: list[key.Key] = list(local_keys) if (allow_key_changes and local_keys) else [global_key] * len(rh_measures)
    if allow_key_changes:
        idx = 0
        while idx < len(local_keys):
            cand_sharps = normalize_enharmonic_key_sharps(local_keys[idx].sharps)
            if not are_enharmonic_key_signatures(cand_sharps, active_sharps):
                run_end = idx + 1
                while run_end < len(local_keys) and are_enharmonic_key_signatures(local_keys[run_end].sharps, cand_sharps):
                    run_end += 1
                if (run_end - idx) >= min_modulation_bars and idx > 0:
                    for part in parts:
                        part_ms = list(part.getElementsByClass(stream.Measure))
                        if idx < len(part_ms):
                            target_m = part_ms[idx]
                            for old_ks in list(target_m.getElementsByClass(key.KeySignature)):
                                target_m.remove(old_ks)
                            target_m.insert(0.0, key.KeySignature(cand_sharps))
                    active_sharps = cand_sharps
                    idx = run_end
                    continue
            idx += 1
    else:
        # Remove any stale mid-song KeySignature markings so full-mix holds one stable key
        for part in parts:
            for extra_m in list(part.getElementsByClass(stream.Measure))[1:]:
                for old_ks in list(extra_m.getElementsByClass(key.KeySignature)):
                    extra_m.remove(old_ks)

    respell_score_to_key_polarity(score, section_keys)

    # First pass: gather bar-level bass pitch classes to detect pedal-point stretches
    bar_bass_pcs: list[int | None] = []
    bar_upper_hists: list[np.ndarray] = []
    beats_per_bar = float(rh_measures[0].barDuration.quarterLength) if rh_measures[0].barDuration else 4.0

    for idx in range(len(rh_measures)):
        notes_data = _extract_filtered_notes_in_range(
            score, idx, 0.0, beats_per_bar, active_config.ornamental_min_duration_quarters
        )
        upper_hist, bass_pc = _compute_pitch_class_histogram(notes_data, exclude_lowest_bass=True)
        bar_bass_pcs.append(bass_pc)
        bar_upper_hists.append(upper_hist)

    # Identify pedal-point bars (same lowest bass PC for >= pedal_point_min_bars while upper harmony shifts)
    pedal_bars = [False] * len(rh_measures)
    run_start = 0
    while run_start < len(bar_bass_pcs):
        current_bass = bar_bass_pcs[run_start]
        if current_bass is None:
            run_start += 1
            continue
        run_end = run_start + 1
        while run_end < len(bar_bass_pcs) and bar_bass_pcs[run_end] == current_bass:
            run_end += 1
        if (run_end - run_start) >= active_config.pedal_point_min_bars:
            # Check if upper harmony actually shifts across the pedal run
            upper_vecs = [bar_upper_hists[k] for k in range(run_start, run_end) if np.sum(bar_upper_hists[k]) > 0]
            if len(upper_vecs) >= 2:
                max_diff = max(
                    float(np.linalg.norm(upper_vecs[k] - upper_vecs[0]))
                    for k in range(1, len(upper_vecs))
                )
                if max_diff > 0.20:
                    for k in range(run_start, run_end):
                        pedal_bars[k] = True
        run_start = run_end

    # Second pass: score full/half-bar slots and attach ChordSymbol objects
    detected_events: list[DetectedChordEvent] = []
    prev_root_pc: int | None = None
    prev_symbol: str | None = None
    sec_per_quarter = 60.0 / max(30.0, tempo_bpm)

    for idx, measure in enumerate(rh_measures):
        local_key = local_keys[idx] if idx < len(local_keys) else key.Key("C")
        prefer_flats = local_key.sharps < 0
        is_pedal = pedal_bars[idx]

        # Check half-bar harmonic novelty at Beat 3 (offset 2.0 in 4/4)
        slots: list[tuple[float, float]] = [(0.0, beats_per_bar)]
        if beats_per_bar >= 4.0:
            first_half = _extract_filtered_notes_in_range(
                score, idx, 0.0, 2.0, active_config.ornamental_min_duration_quarters
            )
            second_half = _extract_filtered_notes_in_range(
                score, idx, 2.0, beats_per_bar, active_config.ornamental_min_duration_quarters
            )
            h1, _ = _compute_pitch_class_histogram(first_half)
            h2, _ = _compute_pitch_class_histogram(second_half)
            if np.sum(h1) > 0 and np.sum(h2) > 0:
                novelty = 1.0 - float(np.dot(h1, h2) / (np.linalg.norm(h1) * np.linalg.norm(h2) + 1e-9))
                if novelty >= active_config.chord_novelty_threshold:
                    slots = [(0.0, 2.0), (2.0, beats_per_bar)]

        for slot_start, slot_end in slots:
            slot_notes = _extract_filtered_notes_in_range(
                score, idx, slot_start, slot_end, active_config.ornamental_min_duration_quarters
            )
            if not slot_notes:
                continue

            sym_hist, bass_pc = _compute_pitch_class_histogram(
                slot_notes, exclude_lowest_bass=is_pedal
            )
            if float(np.sum(sym_hist)) == 0.0:
                sym_hist, bass_pc = _compute_pitch_class_histogram(slot_notes, exclude_lowest_bass=False)

            abs_start_sec = ((idx * beats_per_bar) + slot_start) * sec_per_quarter
            abs_end_sec = ((idx * beats_per_bar) + slot_end) * sec_per_quarter
            audio_vec = _audio_chroma_for_window(
                audio_chroma, chroma_frame_times_seconds, abs_start_sec, abs_end_sec
            )

            root_pc, quality = _score_chord_candidates(
                sym_hist=sym_hist,
                bass_pc=bass_pc,
                audio_vec=audio_vec,
                prev_root_pc=prev_root_pc,
                local_key=local_key,
                force_exclude_bass_root=is_pedal,
            )
            # Only emit slash bass (R/B) if bass note lasts >= 1.0q and lands on Beat 1 (0.0) or Beat 3 (2.0)
            lowest_midi = min(item[0] for item in slot_notes)
            bass_eligible_for_slash = any(
                m_pitch == lowest_midi and dur >= 1.0 and (abs(onset) < 1e-6 or abs(onset - 2.0) < 1e-6)
                for m_pitch, onset, dur, _ in slot_notes
            )
            symbol_str = _format_chord_symbol(
                root_pc=root_pc,
                quality=quality,
                bass_pc=bass_pc,
                prefer_flats=prefer_flats,
                force_slash_pedal=is_pedal,
                allow_slash=bass_eligible_for_slash,
            )

            if symbol_str != prev_symbol or (idx == 0 and slot_start == 0.0):
                clean_label = sanitize_chord_symbol_text(symbol_str)
                m21_label = _to_music21_chord_label(clean_label)
                cs = harmony.ChordSymbol(m21_label)
                cs.writeAsChord = False
                measure.insert(slot_start, cs)
                detected_events.append(
                    DetectedChordEvent(
                        measure_number=measure.number or (idx + 1),
                        offset_quarters=slot_start,
                        symbol=symbol_str,
                        root_pc=root_pc,
                        quality=quality,
                        bass_pc=bass_pc,
                        is_pedal_bass=is_pedal,
                    )
                )
                prev_symbol = symbol_str
            prev_root_pc = root_pc

    return detected_events


_QUALITY_INTERVALS: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7),
    "m": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus4": (0, 5, 7),
    "sus2": (0, 2, 7),
}


def generate_voice_led_harmony_notes(
    chord_events: list[DetectedChordEvent],
    beats_per_bar: float = 4.0,
    tempo_bpm: float = 120.0,
    min_midi_pitch: int = 48,  # C3
    max_midi_pitch: int = 67,  # G4
    velocity: int = 68,
) -> list[tuple[int, float, float, int]]:
    """Generate minimal-movement voice-led harmony notes (midi, start_sec, end_sec, vel) in C3-G4 (FR-3.3)."""
    if not chord_events:
        return []

    sec_per_q = 60.0 / max(30.0, float(tempo_bpm))
    out: list[tuple[int, float, float, int]] = []
    prev_voicing: list[int] | None = None

    for idx, ev in enumerate(chord_events):
        intervals = _QUALITY_INTERVALS.get(ev.quality, (0, 4, 7))[:3]
        pcs = [(ev.root_pc + iv) % 12 for iv in intervals]

        if prev_voicing is None:
            voicing: list[int] = []
            for pc in pcs:
                candidates = [m for m in range(min_midi_pitch, max_midi_pitch + 1) if m % 12 == pc]
                if candidates:
                    voicing.append(min(candidates, key=lambda m: abs(m - 56)))
            voicing = sorted(set(voicing))
        else:
            # Minimal-movement voice leading: place each pitch class closest to the previous voicing's mean
            target_center = sum(prev_voicing) / float(len(prev_voicing))
            chosen: list[int] = []
            for pc in pcs:
                candidates = [m for m in range(min_midi_pitch, max_midi_pitch + 1) if m % 12 == pc]
                if candidates:
                    chosen.append(min(candidates, key=lambda m: abs(m - target_center)))
            voicing = sorted(set(chosen))

        start_q = ((ev.measure_number - 1) * beats_per_bar) + ev.offset_quarters
        if idx + 1 < len(chord_events):
            nxt = chord_events[idx + 1]
            end_q = ((nxt.measure_number - 1) * beats_per_bar) + nxt.offset_quarters
        else:
            end_q = start_q + beats_per_bar
        if end_q <= start_q:
            end_q = start_q + 1.0

        start_sec = start_q * sec_per_q
        end_sec = end_q * sec_per_q
        for m_pitch in voicing:
            out.append((m_pitch, start_sec, end_sec, velocity))
        prev_voicing = voicing or prev_voicing

    return out
