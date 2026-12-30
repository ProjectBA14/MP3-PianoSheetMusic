"""Unit tests for Pop2Piano backend routing/fallback and Tier-1 PDF readability upgrades."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np
from music21 import harmony, key, note, stream

from src.audio.transcriber import RawNoteEvent, TranscriptionResult, transcribe_with_pop2piano
from src.config import ConverterConfig
from src.engraving.exporter import (
    convert_pedal_text_to_brackets_musicxml,
    strip_redundant_naturals_musicxml,
)
from src.symbolic.cleaner import strip_trailing_empty_measures


def test_strip_redundant_naturals_keeps_only_necessary_cancels() -> None:
    xml = """<?xml version="1.0" encoding="utf-8"?>
<score-partwise version="3.1">
  <part id="P1">
    <measure number="1">
      <attributes>
        <key><fifths>-5</fifths></key>
      </attributes>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <accidental>natural</accidental>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <accidental>natural</accidental>
      </note>
      <note>
        <pitch><step>F</step><alter>1</alter><octave>5</octave></pitch>
        <accidental>sharp</accidental>
      </note>
      <note>
        <pitch><step>F</step><octave>5</octave></pitch>
        <accidental>natural</accidental>
      </note>
    </measure>
  </part>
</score-partwise>"""
    cleaned = strip_redundant_naturals_musicxml(xml)
    # C5 natural is redundant in Db major (fifths=-5) -> removed (1 natural removed)
    # D5 natural cancels Db from key sig -> kept
    # F5 natural cancels F#5 from earlier in bar 1 -> kept
    assert cleaned.count("<accidental>natural</accidental>") == 2
    assert "<accidental>sharp</accidental>" in cleaned


def test_convert_pedal_text_to_brackets_musicxml() -> None:
    xml = """<score-partwise>
  <part id="P2">
    <measure number="1">
      <direction placement="below">
        <direction-type><words>Ped.</words></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><words>*</words></direction-type>
      </direction>
    </measure>
  </part>
</score-partwise>"""
    out = convert_pedal_text_to_brackets_musicxml(xml)
    assert '<pedal line="yes" type="start" />' in out
    assert '<pedal line="yes" type="stop" />' in out
    assert "<words>Ped.</words>" not in out
    assert "<words>*</words>" not in out


def test_strip_trailing_empty_measures_and_no_chords_config() -> None:
    cfg = ConverterConfig(show_chords=False)
    assert cfg.show_chords is False

    score = stream.Score()
    rh = stream.Part(id="RightHand")
    lh = stream.Part(id="LeftHand")
    for m_num in range(1, 6):
        rm = stream.Measure(number=m_num)
        lm = stream.Measure(number=m_num)
        if m_num <= 2:
            rm.append(note.Note("C5", quarterLength=4.0))
            rm.insert(0.0, harmony.ChordSymbol("C"))
            lm.append(note.Note("C3", quarterLength=4.0))
        else:
            rm.append(note.Rest(quarterLength=4.0))
            lm.append(note.Rest(quarterLength=4.0))
        rh.append(rm)
        lh.append(lm)
    score.insert(0.0, rh)
    score.insert(0.0, lh)

    removed = strip_trailing_empty_measures(score)
    assert removed == 3
    assert len(list(rh.getElementsByClass(stream.Measure))) == 2
    assert len(list(lh.getElementsByClass(stream.Measure))) == 2


def test_pop2piano_fallback_logs_warning_when_unavailable(tmp_path: Path, caplog) -> None:
    dummy_wav = tmp_path / "dummy.wav"
    import soundfile as sf

    sf.write(str(dummy_wav), np.zeros(22050, dtype=np.float32), 22050)
    cfg = ConverterConfig(
        audio_mode="full_mix",
        fullmix_backend="pop2piano",
        retranscribe=True,
        raw_midi_cache_directory=tmp_path / "cache",
    )

    with patch("transformers.Pop2PianoForConditionalGeneration.from_pretrained", side_effect=RuntimeError("offline")):
        with caplog.at_level(logging.WARNING):
            res = transcribe_with_pop2piano(dummy_wav, config=cfg)

    assert res is None
    assert any("Pop2Piano" in rec.message for rec in caplog.records)
