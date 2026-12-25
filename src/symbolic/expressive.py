"""Expressive piano notation: relative dynamics with hysteresis, restrained accents, arpeggios, and pedal."""

from __future__ import annotations

import numpy as np
from music21 import articulations, chord, dynamics, expressions, harmony, stream

from src.audio.transcriber import PedalEvent

DYNAMIC_LEVELS: tuple[str, ...] = ("p", "mp", "mf", "f", "ff")


def _velocity_to_dynamic_absolute(velocity: float) -> str:
    if velocity < 50:
        return "p"
    if velocity < 66:
        return "mp"
    if velocity < 84:
        return "mf"
    if velocity < 102:
        return "f"
    return "ff"


def _velocity_to_dynamic_relative(velocity: float, p10: float, p95: float) -> str:
    spread = p95 - p10
    if spread < 10.0:
        return _velocity_to_dynamic_absolute(velocity)
    ratio = (velocity - p10) / spread
    if ratio < 0.20:
        return "p"
    if ratio < 0.40:
        return "mp"
    if ratio < 0.62:
        return "mf"
    if ratio < 0.82:
        return "f"
    return "ff"


def attach_dynamics_and_accents(score: stream.Score) -> None:
    """Attach relative dynamics (with 4-bar hysteresis) and restrained accents (>) on sharp spikes."""
    parts = list(score.parts)
    if len(parts) < 2:
        return
    rh_measures = list(parts[0].getElementsByClass(stream.Measure))
    lh_measures = list(parts[1].getElementsByClass(stream.Measure))
    num_measures = min(len(rh_measures), len(lh_measures))
    if num_measures == 0:
        return

    measure_means: list[float | None] = []
    for idx in range(num_measures):
        vels: list[int] = []
        for m in (rh_measures[idx], lh_measures[idx]):
            for el in m.recurse().notes:
                if not isinstance(el, harmony.ChordSymbol) and el.volume.velocity is not None:
                    vels.append(int(el.volume.velocity))
        measure_means.append(sum(vels) / float(len(vels)) if vels else None)

    valid_means = [v for v in measure_means if v is not None]
    if not valid_means:
        return
    p10 = float(np.percentile(valid_means, 10))
    p95 = float(np.percentile(valid_means, 95))

    raw_levels = [
        _velocity_to_dynamic_relative(v, p10, p95) if v is not None else None
        for v in measure_means
    ]

    last_emitted: str | None = None
    last_emitted_idx = -10
    for idx in range(num_measures):
        dyn_label = raw_levels[idx]
        if dyn_label is not None:
            if last_emitted is None:
                lh_measures[idx].insert(0.0, dynamics.Dynamic(dyn_label))
                last_emitted = dyn_label
                last_emitted_idx = idx
            elif dyn_label != last_emitted:
                step_diff = abs(DYNAMIC_LEVELS.index(dyn_label) - DYNAMIC_LEVELS.index(last_emitted))
                bars_since = idx - last_emitted_idx
                if step_diff >= 2 or bars_since >= 4:
                    lh_measures[idx].insert(0.0, dynamics.Dynamic(dyn_label))
                    last_emitted = dyn_label
                    last_emitted_idx = idx

        # Restrained accent detection: skip quiet sections (< 65 mean) and require >= +20 spike & >= 85
        neighbors = [v for v in measure_means[max(0, idx - 1) : min(num_measures, idx + 2)] if v is not None]
        if not neighbors:
            continue
        local_mean = sum(neighbors) / float(len(neighbors))
        if local_mean < 65.0:
            continue
        accent_threshold = max(85.0, local_mean + 20.0)

        for el in rh_measures[idx].recurse().notes:
            if isinstance(el, harmony.ChordSymbol):
                continue
            if getattr(el, "stemDirection", None) == "down":
                continue
            vel = el.volume.velocity
            if vel is not None and float(vel) >= accent_threshold:
                if not any(isinstance(a, articulations.Accent) for a in el.articulations):
                    el.articulations.append(articulations.Accent())


def attach_arpeggio_marks(
    score: stream.Score,
    rolled_onsets_seconds: list[float] | None,
    tempo_bpm: float,
    beats_per_measure: float,
    beat_times_seconds: object | None = None,
) -> None:
    """Attach wavy ArpeggioMark symbols to chords matching detected raw rolled-chord onsets."""
    if not rolled_onsets_seconds:
        return
    from src.symbolic.quantizer import _seconds_to_quarters

    beat_arr = beat_times_seconds if isinstance(beat_times_seconds, np.ndarray) else np.array([], dtype=np.float64)
    for part in score.parts:
        measures = list(part.getElementsByClass(stream.Measure))
        for onset_sec in rolled_onsets_seconds:
            onset_q = _seconds_to_quarters(onset_sec, beat_arr, tempo_bpm)
            m_idx = int(onset_q // beats_per_measure)
            if not (0 <= m_idx < len(measures)):
                continue
            local_off = onset_q - (m_idx * beats_per_measure)
            measure = measures[m_idx]
            for el in measure.recurse().getElementsByClass(chord.Chord):
                if isinstance(el, harmony.ChordSymbol):
                    continue
                if abs(float(el.offset) - local_off) <= 0.35 and len(el.pitches) >= 2:
                    if not any(isinstance(ex, expressions.ArpeggioMark) for ex in el.expressions):
                        el.expressions.append(expressions.ArpeggioMark())
                    break


def attach_sustain_pedal_markings(
    lh_part: stream.Part,
    pedal_events: list[PedalEvent] | None,
    tempo_bpm: float,
    beats_per_measure: float,
    beat_times_seconds: object | None = None,
    leading_bars_trimmed: int = 0,
    phase_shift_quarters: float = 0.0,
) -> None:
    """Attach debounced, properly paired Ped. / * markings aligned with trimmed bars and phase shift."""
    if not pedal_events:
        return
    lh_measures = list(lh_part.getElementsByClass(stream.Measure))
    if not lh_measures:
        return

    # Debounce pedal flaps (< 250ms gap between release and next press)
    sorted_pedals = sorted(pedal_events, key=lambda p: p.start_seconds)
    debounced: list[PedalEvent] = []
    for pe in sorted_pedals:
        if pe.end_seconds - pe.start_seconds < 0.25:
            continue
        if debounced and (pe.start_seconds - debounced[-1].end_seconds) < 0.25:
            prev = debounced[-1]
            debounced[-1] = PedalEvent(prev.start_seconds, max(prev.end_seconds, pe.end_seconds), prev.value)
        else:
            debounced.append(pe)

    from src.symbolic.quantizer import _seconds_to_quarters

    beat_arr = beat_times_seconds if isinstance(beat_times_seconds, np.ndarray) else np.array([], dtype=np.float64)
    total_trim_q = float(leading_bars_trimmed) * beats_per_measure

    pedal_active = False
    for pe in debounced:
        start_q = _seconds_to_quarters(pe.start_seconds, beat_arr, tempo_bpm) - phase_shift_quarters - total_trim_q
        end_q = _seconds_to_quarters(pe.end_seconds, beat_arr, tempo_bpm) - phase_shift_quarters - total_trim_q
        if end_q <= 0.0:
            continue
        start_q = max(0.0, start_q)

        m_start_idx = int(start_q // beats_per_measure)
        m_end_idx = int(end_q // beats_per_measure)
        if 0 <= m_start_idx < len(lh_measures) and not pedal_active:
            off_start = round((start_q - m_start_idx * beats_per_measure) * 2.0) / 2.0
            if off_start < beats_per_measure:
                ped_expr = expressions.TextExpression("Ped.")
                ped_expr.placement = "below"
                lh_measures[m_start_idx].insert(off_start, ped_expr)
                pedal_active = True

        if pedal_active and 0 <= m_end_idx < len(lh_measures):
            off_end = round((end_q - m_end_idx * beats_per_measure) * 2.0) / 2.0
            if off_end < beats_per_measure:
                rel_expr = expressions.TextExpression("*")
                rel_expr.placement = "below"
                lh_measures[m_end_idx].insert(off_end, rel_expr)
                pedal_active = False
