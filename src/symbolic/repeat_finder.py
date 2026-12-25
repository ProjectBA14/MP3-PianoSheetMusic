"""Measure hashing and form compression (repeat signs, 1st/2nd endings, D.S. al Coda)."""

from __future__ import annotations

import copy
from dataclasses import dataclass

from music21 import bar, chord, harmony, note, repeat, spanner, stream

from src.config import ConverterConfig


@dataclass(frozen=True)
class CompressionReport:
    """Summary of repeated sections collapsed in the score."""

    original_measure_count: int
    compressed_measure_count: int
    repeat_blocks_collapsed: int
    volta_endings_created: int
    ds_al_coda_applied: bool


MeasureSig = tuple[tuple[tuple[int, ...], float, float], ...]


def compute_measure_signature(rh_measure: stream.Measure, lh_measure: stream.Measure | None) -> MeasureSig:
    """Compute a normalized pitch-class and rhythm signature for a Grand Staff measure."""
    events: list[tuple[tuple[int, ...], float, float]] = []
    for m in (rh_measure, lh_measure):
        if m is None:
            continue
        for elem in m.recurse().notes:
            if isinstance(elem, harmony.ChordSymbol):
                continue
            offset_q = round(float(elem.offset) * 4.0) / 4.0
            dur_q = round(float(elem.duration.quarterLength) * 4.0) / 4.0
            if isinstance(elem, note.Note):
                pcs = (elem.pitch.pitchClass,)
            elif isinstance(elem, chord.Chord):
                pcs = tuple(sorted({p.pitchClass for p in elem.pitches}))
            else:
                continue
            events.append((pcs, offset_q, dur_q))
    return tuple(sorted(events))


def measure_similarity(sig_a: MeasureSig, sig_b: MeasureSig) -> float:
    """Compute Jaccard similarity in [0.0, 1.0] between two measure signatures."""
    # Never treat empty/all-rest measures as repeatable musical phrases
    if not sig_a or not sig_b:
        return 0.0
    set_a = set(sig_a)
    set_b = set(sig_b)
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return float(intersection) / float(union) if union > 0 else 0.0


def _block_has_musical_content(sigs: list[MeasureSig], start_idx: int, length: int, min_avg_onsets: float = 2.0) -> bool:
    """Ensure a candidate repeat block has no leading silence and sufficient note density."""
    block = sigs[start_idx : start_idx + length]
    if not block or not block[0]:
        return False
    if any(not s for s in block):
        return False
    avg_onsets = sum(len(s) for s in block) / float(length)
    return avg_onsets >= min_avg_onsets


def _block_similarity(sigs: list[MeasureSig], start_a: int, start_b: int, length: int) -> float:
    if not _block_has_musical_content(sigs, start_a, length) or not _block_has_musical_content(sigs, start_b, length):
        return 0.0
    sims = [measure_similarity(sigs[start_a + i], sigs[start_b + i]) for i in range(length)]
    return sum(sims) / float(length)


def _renumber_measures(part: stream.Part) -> None:
    for idx, m in enumerate(part.getElementsByClass(stream.Measure), start=1):
        m.number = idx


def _remove_measure_slice(parts: list[stream.Part], start_idx: int, end_idx: int) -> None:
    for part in parts:
        measures = list(part.getElementsByClass(stream.Measure))
        for m in measures[start_idx:end_idx]:
            part.remove(m)
        _renumber_measures(part)


def compress_repeats(
    score: stream.Score,
    config: ConverterConfig | None = None,
) -> tuple[stream.Score, CompressionReport]:
    """Compress repeated 4- or 8-bar sections using repeat signs, volta brackets, and D.S. al Coda."""
    active_config = config or ConverterConfig()
    compressed = copy.deepcopy(score)
    parts = list(compressed.parts)
    if not parts:
        return compressed, CompressionReport(0, 0, 0, 0, False)

    rh_measures = list(parts[0].getElementsByClass(stream.Measure))
    original_count = len(rh_measures)
    if original_count < active_config.repeat_min_block_bars * 2:
        return compressed, CompressionReport(original_count, original_count, 0, 0, False)

    threshold = active_config.repeat_similarity_threshold
    repeats_collapsed = 0
    voltas_created = 0
    ds_applied = False

    # Pass 1: Collapse consecutive 8-bar and 4-bar repeats (with optional 1-2 bar volta endings)
    for block_len in (8, 4):
        if block_len < active_config.repeat_min_block_bars:
            continue
        idx = 0
        while True:
            rh_measures = list(parts[0].getElementsByClass(stream.Measure))
            lh_measures = list(parts[1].getElementsByClass(stream.Measure)) if len(parts) > 1 else []
            if idx + (2 * block_len) > len(rh_measures):
                break

            sigs = [
                compute_measure_signature(
                    rh_measures[k],
                    lh_measures[k] if k < len(lh_measures) else None,
                )
                for k in range(len(rh_measures))
            ]

            full_sim = _block_similarity(sigs, idx, idx + block_len, block_len)
            if full_sim >= threshold:
                for part in parts:
                    ms = list(part.getElementsByClass(stream.Measure))
                    ms[idx].leftBarline = bar.Repeat(direction="start")
                    ms[idx + block_len - 1].rightBarline = bar.Repeat(direction="end")
                _remove_measure_slice(parts, idx + block_len, idx + (2 * block_len))
                repeats_collapsed += 1
                continue

            # Check for 1st/2nd endings (first block_len - tail_len bars match)
            volta_matched = False
            for tail_len in (1, 2):
                prefix_len = block_len - tail_len
                if prefix_len < 2:
                    continue
                if _block_similarity(sigs, idx, idx + block_len, prefix_len) >= threshold and sigs[idx + prefix_len] and sigs[idx + block_len + prefix_len]:
                    for part in parts:
                        ms = list(part.getElementsByClass(stream.Measure))
                        ms[idx].leftBarline = bar.Repeat(direction="start")
                        first_ending = ms[idx + prefix_len : idx + block_len]
                        second_ending = ms[idx + block_len + prefix_len : idx + (2 * block_len)]
                        first_ending[-1].rightBarline = bar.Repeat(direction="end")
                        part.insert(0, spanner.RepeatBracket(first_ending, number="1"))
                        part.insert(0, spanner.RepeatBracket(second_ending, number="2"))
                    _remove_measure_slice(parts, idx + block_len, idx + block_len + prefix_len)
                    voltas_created += 1
                    volta_matched = True
                    break

            if volta_matched:
                continue
            idx += 1

    # Pass 2: Non-adjacent recurring chorus -> Segno / D.S. al Coda
    # Only apply if music21's repeat expander validates the resulting repeat graph
    rh_measures = list(parts[0].getElementsByClass(stream.Measure))
    lh_measures = list(parts[1].getElementsByClass(stream.Measure)) if len(parts) > 1 else []
    if len(rh_measures) >= 12:
        sigs = [
            compute_measure_signature(
                rh_measures[k],
                lh_measures[k] if k < len(lh_measures) else None,
            )
            for k in range(len(rh_measures))
        ]
        block_len = 4
        for first_idx in range(0, len(sigs) - (2 * block_len)):
            if ds_applied:
                break
            for second_idx in range(first_idx + block_len + 1, len(sigs) - block_len + 1):
                if _block_similarity(sigs, first_idx, second_idx, block_len) >= threshold:
                    candidate = copy.deepcopy(compressed)
                    cand_parts = list(candidate.parts)
                    for p in cand_parts:
                        ms = list(p.getElementsByClass(stream.Measure))
                        ms[first_idx].insert(0.0, repeat.Segno())
                        if second_idx > 0:
                            ms[second_idx - 1].insert(0.0, repeat.DalSegnoAlCoda())
                        ms[first_idx + block_len - 1].insert(0.0, repeat.Coda())
                    _remove_measure_slice(cand_parts, second_idx, second_idx + block_len)
                    try:
                        candidate.expandRepeats()
                        compressed = candidate
                        parts = list(compressed.parts)
                        ds_applied = True
                    except Exception:
                        pass
                    break

    # Final validation: ensure MIDI repeat expansion succeeds; if not, fall back to uncompressed score
    try:
        compressed.expandRepeats()
    except Exception:
        return copy.deepcopy(score), CompressionReport(original_count, original_count, 0, 0, False)

    final_count = len(list(parts[0].getElementsByClass(stream.Measure)))
    return compressed, CompressionReport(
        original_measure_count=original_count,
        compressed_measure_count=final_count,
        repeat_blocks_collapsed=repeats_collapsed,
        volta_endings_created=voltas_created,
        ds_al_coda_applied=ds_applied,
    )
