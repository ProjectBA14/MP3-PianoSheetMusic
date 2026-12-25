"""Synchronized transposition of piano staves, key signatures, and chord symbols."""

from __future__ import annotations

import copy

from music21 import chord, harmony, interval, key, note, pitch, stream


def _infer_current_key(score: stream.Score) -> key.Key:
    """Return the score's explicit key signature or analyze its key."""
    for ks in score.recurse().getElementsByClass(key.KeySignature):
        return ks.asKey()
    for k in score.recurse().getElementsByClass(key.Key):
        return k
    try:
        return score.analyze("key")
    except Exception:
        return key.Key("C")


def _compute_transposition_interval(
    score: stream.Score,
    semitones: int = 0,
    target_key_str: str | None = None,
) -> interval.Interval:
    """Compute a music21 Interval from either explicit semitones or a target key signature."""
    if target_key_str is not None:
        try:
            target_k = key.Key(target_key_str.strip())
        except Exception as exc:
            raise ValueError(f"Invalid target key signature: '{target_key_str}'") from exc
        current_k = _infer_current_key(score)
        iv = interval.Interval(current_k.tonic, target_k.tonic)
        # Keep transposition within [-6, +6] semitones for natural piano register
        if iv.semitones > 6:
            iv = interval.Interval(iv.semitones - 12)
        elif iv.semitones < -6:
            iv = interval.Interval(iv.semitones + 12)
        return iv

    return interval.Interval(semitones)


def transpose_score(
    score: stream.Score,
    semitones: int = 0,
    target_key_str: str | None = None,
) -> stream.Score:
    """Transpose all notes, key signatures, and ChordSymbol labels in lockstep."""
    if semitones == 0 and target_key_str is None:
        return copy.deepcopy(score)

    iv = _compute_transposition_interval(score, semitones=semitones, target_key_str=target_key_str)
    if iv.semitones == 0:
        return copy.deepcopy(score)

    transposed = copy.deepcopy(score)

    for part in transposed.parts:
        for measure in part.getElementsByClass(stream.Measure):
            containers = [measure] + list(measure.getElementsByClass(stream.Voice))
            for container in containers:
                for elem in list(container):
                    if isinstance(elem, harmony.ChordSymbol):
                        _transpose_chord_symbol_in_place(elem, iv)
                    elif isinstance(elem, (note.Note, chord.Chord)):
                        elem.transpose(iv, inPlace=True)
                    elif isinstance(elem, key.KeySignature):
                        new_key = elem.asKey().transpose(iv)
                        container.replace(elem, key.KeySignature(new_key.sharps))
                    elif isinstance(elem, key.Key):
                        elem.transpose(iv, inPlace=True)

    return transposed


def _transpose_chord_symbol_in_place(cs: harmony.ChordSymbol, iv: interval.Interval) -> None:
    """Transpose a ChordSymbol in place and normalize flats to ASCII 'b'."""
    cs.transpose(iv, inPlace=True)
    cs.figure = cs.figure.replace("-", "b")
