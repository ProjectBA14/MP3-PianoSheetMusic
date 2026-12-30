"""Tests for pluggable piano AMT backends and overlap-add seam deduplication."""

from __future__ import annotations

from pathlib import Path

from src.audio.transcriber import RawNoteEvent, deduplicate_seam_notes, transcribe_with_transkun


def test_deduplicate_seam_notes_removes_overlapping_duplicates() -> None:
    notes = [
        RawNoteEvent(60, 10.00, 10.50, 80, "piano"),
        RawNoteEvent(60, 10.02, 10.52, 75, "piano"),  # seam duplicate
        RawNoteEvent(64, 10.01, 10.50, 85, "piano"),  # different pitch -> keep
        RawNoteEvent(60, 10.50, 11.00, 82, "piano"),  # later onset -> keep
    ]
    deduped = deduplicate_seam_notes(notes, tolerance_seconds=0.05)
    assert len(deduped) == 3
    pitches = [(n.pitch_midi, round(n.start_seconds, 1)) for n in deduped]
    assert pitches == [(60, 10.0), (64, 10.0), (60, 10.5)]


def test_transkun_backend_returns_none_gracefully_when_not_installed(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy.wav"
    dummy.write_bytes(b"")
    # Either returns None with WARNING when absent, or a list if installed
    result = transcribe_with_transkun(dummy, source_stem="piano")
    assert result is None or isinstance(result, list)
