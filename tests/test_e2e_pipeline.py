"""End-to-end integration test: synthetic WAV -> .mxl, .mid, .svg, .pdf + CLI transform."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
from music21 import converter, harmony, stream

from src.audio.youtube_fetcher import extract_youtube_video_id, is_youtube_url
from src.cli import convert_audio_to_sheet_music, main as cli_main
from src.config import ConverterConfig


def _synthesize_piano_wav(output_path: Path, sample_rate_hz: int = 22050) -> Path:
    """Synthesize a clean 4-bar C - Am - F - G polyphonic WAV at 120 BPM."""
    beat_sec = 0.5  # 120 BPM -> 1 bar = 2.0s
    bar_sec = 4 * beat_sec
    bars = [
        ([48, 64, 67, 72], 0.0, bar_sec),   # C
        ([45, 64, 69, 72], 2.0, bar_sec),   # Am
        ([41, 65, 69, 72], 4.0, bar_sec),   # F
        ([43, 62, 67, 71], 6.0, bar_sec),   # G
    ]
    total_samples = int(8.0 * sample_rate_hz)
    audio = np.zeros(total_samples, dtype=np.float32)

    for midi_pitches, start_s, dur_s in bars:
        start_idx = int(start_s * sample_rate_hz)
        end_idx = min(total_samples, int((start_s + dur_s) * sample_rate_hz))
        t = np.arange(end_idx - start_idx, dtype=np.float32) / float(sample_rate_hz)
        env = np.exp(-1.5 * t) * np.minimum(1.0, t / 0.02)
        bar_wave = np.zeros_like(t)
        for pitch_midi in midi_pitches:
            freq = 440.0 * (2.0 ** ((pitch_midi - 69) / 12.0))
            bar_wave += 0.25 * np.sin(2.0 * np.pi * freq * t)
        audio[start_idx:end_idx] += bar_wave * env

    audio /= max(1e-6, float(np.max(np.abs(audio)))) * 1.1
    sf.write(str(output_path), audio, sample_rate_hz)
    return output_path


def test_e2e_synthetic_wav_to_mxl_mid_svg_pdf_and_cli_transform(tmp_path: Path) -> None:
    wav_path = _synthesize_piano_wav(tmp_path / "synthetic_song.wav")
    out_dir = tmp_path / "output"
    cache_dir = tmp_path / "cache"

    cfg = ConverterConfig(
        stem_cache_directory=cache_dir,
        audio_mode="solo_piano",
        allow_cqt_fallback=True,
        export_formats=("mxl", "mid", "svg", "pdf"),
    )
    result = convert_audio_to_sheet_music(
        audio_path=wav_path,
        output_dir=out_dir,
        config=cfg,
        compress_repeats_enabled=True,
    )

    assert result.export_result.mxl_path is not None and result.export_result.mxl_path.exists()
    assert result.export_result.mid_path is not None and result.export_result.mid_path.exists()
    assert result.export_result.pdf_path is not None and result.export_result.pdf_path.exists()
    assert result.export_result.pdf_path.stat().st_size > 100
    assert len(result.export_result.svg_paths) >= 1

    # Verify MXL parses back as a valid Grand Staff Score with ChordSymbols
    parsed_score = converter.parse(str(result.export_result.mxl_path))
    assert isinstance(parsed_score, stream.Score)
    assert len(parsed_score.parts) == 2
    chord_symbols = list(parsed_score.recurse().getElementsByClass(harmony.ChordSymbol))
    assert len(chord_symbols) >= 1

    # Verify MIDI parses back cleanly via pretty_midi with zero ChordSymbol block-chord tracks
    pm = pretty_midi.PrettyMIDI(str(result.export_result.mid_path))
    assert len(pm.instruments) == 1
    assert sum(len(inst.notes) for inst in pm.instruments) >= 4

    # Verify CLI transform subcommand (transpose +2 semitones + intermediate simplification)
    transformed_dir = tmp_path / "transformed"
    exit_code = cli_main(
        [
            "transform",
            str(result.export_result.mxl_path),
            "-o",
            str(transformed_dir),
            "--transpose",
            "2",
            "--simplify",
            "intermediate",
            "--formats",
            "mxl,mid,pdf",
        ]
    )
    assert exit_code == 0
    assert (transformed_dir / "synthetic_song_v1_t+2_intermediate_v1.mxl").exists()
    assert (transformed_dir / "synthetic_song_v1_t+2_intermediate_v1.mid").exists()
    assert (transformed_dir / "synthetic_song_v1_t+2_intermediate_v1.pdf").exists()


def test_youtube_url_parsing_strips_radio_playlist() -> None:
    radio_url = "https://www.youtube.com/watch?v=SKSjqEH6dwM&list=RDSKSjqEH6dwM&start_radio=1"
    assert is_youtube_url(radio_url) is True
    assert extract_youtube_video_id(radio_url) == "SKSjqEH6dwM"
    assert is_youtube_url("https://youtu.be/SKSjqEH6dwM") is True
    assert extract_youtube_video_id("https://youtu.be/SKSjqEH6dwM") == "SKSjqEH6dwM"
    assert is_youtube_url("song.mp3") is False
