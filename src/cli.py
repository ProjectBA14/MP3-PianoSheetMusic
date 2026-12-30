"""CLI and high-level pipeline entrypoints for the MP3-to-Piano Sheet Music Converter."""

from __future__ import annotations

import argparse
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from music21 import converter, harmony, stream

from src.audio.separator import is_solo_piano_track, separate_stems
from src.audio.transcriber import (
    RawNoteEvent,
    merge_fullmix_notes_by_priority,
    transcribe_audio_file,
    transcribe_stem_bundle,
    transcribe_with_pop2piano,
    try_load_cached_transcription,
)
from src.audio.youtube_fetcher import download_youtube_audio, is_youtube_url
from src.config import AudioInputMode, ConverterConfig, SimplificationLevel
from src.engraving.exporter import ExportResult, export_score
from src.symbolic.chord_engine import DetectedChordEvent, detect_and_attach_chords, generate_voice_led_harmony_notes
from src.symbolic.cleaner import (
    clean_quantized_notes,
    declutter_raw_notes,
    detect_rolled_chord_onsets,
    strip_trailing_empty_measures,
)
from src.symbolic.quantizer import quantize_transcription
from src.symbolic.repeat_finder import CompressionReport, compress_repeats
from src.symbolic.simplifier import ensure_human_playable, simplify_score
from src.symbolic.transposer import transpose_score
from src.symbolic.voice_splitter import build_grand_staff_score, split_voices_two_pass

logger = logging.getLogger(__name__)


@dataclass
class PipelineOutput:
    """Complete result from converting an audio file to piano sheet music."""

    score: stream.Score
    export_result: ExportResult
    chord_events: list[DetectedChordEvent]
    compression_report: CompressionReport
    backend_used: str


def convert_audio_to_sheet_music(
    audio_path: Path,
    output_dir: Path,
    config: ConverterConfig | None = None,
    compress_repeats_enabled: bool = True,
    cancel_event: threading.Event | None = None,
) -> PipelineOutput:
    """Run the full end-to-end audio-to-piano sheet music pipeline."""
    active_config = config or ConverterConfig()
    audio_file = Path(audio_path)
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Conversion cancelled by user.")

    # Cache-first check: skip audio decode and HPSS when raw MIDI is already cached
    transcription = None
    use_solo_piano = active_config.audio_mode == "solo_piano"
    if not active_config.retranscribe:
        if active_config.audio_mode in ("solo_piano", "auto"):
            transcription = try_load_cached_transcription(audio_file, active_config, prefer_full_mix=False)
            if transcription is not None:
                use_solo_piano = True
        if transcription is None and active_config.audio_mode in ("full_mix", "auto"):
            if active_config.fullmix_backend == "pop2piano":
                from src.audio.transcriber import _audio_cache_hash, _load_raw_cache
                pop_key = f"{_audio_cache_hash(audio_file)}_pop2piano_{active_config.pop2piano_composer}"
                transcription = _load_raw_cache(active_config.raw_midi_cache_directory, pop_key, source_stem="piano")
            if transcription is None and active_config.fullmix_backend != "pop2piano":
                transcription = try_load_cached_transcription(audio_file, active_config, prefer_full_mix=True)
            if transcription is not None:
                use_solo_piano = False

    if transcription is None:
        use_solo_piano = active_config.audio_mode == "solo_piano" or (
            active_config.audio_mode == "auto" and is_solo_piano_track(audio_file, sample_rate_hz=active_config.sample_rate_hz)
        )
        if use_solo_piano:
            transcription = transcribe_audio_file(audio_file, config=active_config, source_stem="piano")
        else:
            if active_config.fullmix_backend == "pop2piano":
                transcription = transcribe_with_pop2piano(audio_file, config=active_config)
                if transcription is None:
                    logger.warning("Pop2Piano backend unavailable/failed; falling back to demucs stem pipeline.")
            if transcription is None:
                stems = separate_stems(audio_file, config=active_config)
                transcription = transcribe_stem_bundle(stems, config=active_config)

    is_pop2piano_output = transcription.backend_used.startswith("pop2piano")
    raw_note_count = len(transcription.notes)
    if not use_solo_piano and not is_pop2piano_output:
        merged_fullmix = merge_fullmix_notes_by_priority(
            transcription.notes,
            tempo_bpm=transcription.tempo_bpm,
            config=active_config,
        )
        print(f"[FullMix] Priority merge (vocals/bass/other/piano): {raw_note_count} -> {len(merged_fullmix)} notes")
        transcription.notes = merged_fullmix

    rolled_onsets = detect_rolled_chord_onsets(transcription.notes)
    decluttered_notes = declutter_raw_notes(transcription.notes, tempo_bpm=transcription.tempo_bpm)
    if decluttered_notes:
        transcription.notes = decluttered_notes
    print(f"[Cleaner] Pre-quantization de-clutter: {raw_note_count} -> {len(transcription.notes)} notes ({len(rolled_onsets)} rolled chords)")

    timeline = quantize_transcription(transcription, config=active_config)
    cleaned_notes = clean_quantized_notes(timeline.notes, config=active_config, is_solo_piano=use_solo_piano)
    rh_notes, lh_notes = split_voices_two_pass(cleaned_notes, config=active_config)
    score = build_grand_staff_score(
        timeline=timeline,
        rh_notes=rh_notes,
        lh_notes=lh_notes,
        config=active_config,
        title=audio_file.stem,
        pedal_events=transcription.pedal_events,
        beat_times_seconds=transcription.beat_times_seconds,
        rolled_chord_onsets_seconds=rolled_onsets,
    )

    chord_events = detect_and_attach_chords(
        score=score,
        config=active_config,
        tempo_bpm=timeline.tempo_bpm,
        audio_chroma=transcription.audio_chroma,
        chroma_frame_times_seconds=transcription.chroma_frame_times_seconds,
        is_full_mix=(not use_solo_piano),
    )

    # Full-mix (stem pipeline only; Pop2Piano already generates full piano arrangement)
    vl_harmony_raw: list[RawNoteEvent] = []
    if not use_solo_piano and not is_pop2piano_output and chord_events:
        # Derive major-scale pitch classes in pure Python from key signature fifths (keeps music21 isolated)
        tonic_pc = (timeline.detected_key_sharps * 7) % 12
        key_pcs = {(tonic_pc + iv) % 12 for iv in (0, 2, 4, 5, 7, 9, 11)}

        vl_notes = generate_voice_led_harmony_notes(
            chord_events,
            beats_per_bar=timeline.beats_per_measure,
            tempo_bpm=timeline.tempo_bpm,
            velocity=active_config.fullmix_harmony_velocity,
        )
        # Keep harmony chords diatonic to the active key and skip silent rest regions
        active_source_spans = [
            (n.start_seconds, n.end_seconds)
            for n in transcription.notes
            if n.source_stem in ("vocals", "bass", "other", "piano")
        ]
        vl_harmony_raw = [
            RawNoteEvent(pitch_midi=m, start_seconds=s, end_seconds=e, velocity=v, source_stem="harmony")
            for m, s, e, v in vl_notes
            if (m % 12) in key_pcs
            and any(as_ <= e and s <= ae for as_, ae in active_source_spans)
        ]
        if vl_harmony_raw:
            pre_harmony_count = len(transcription.notes)
            combined_notes = merge_fullmix_notes_by_priority(
                list(transcription.notes) + vl_harmony_raw,
                tempo_bpm=timeline.tempo_bpm,
                config=active_config,
                key_pitch_classes=key_pcs,
                beats_per_bar=timeline.beats_per_measure,
            )
            transcription.notes = combined_notes
            timeline = quantize_transcription(transcription, config=active_config)
            cleaned_notes = clean_quantized_notes(timeline.notes, config=active_config, is_solo_piano=False)
            rh_notes, lh_notes = split_voices_two_pass(cleaned_notes, config=active_config)
            score = build_grand_staff_score(
                timeline=timeline,
                rh_notes=rh_notes,
                lh_notes=lh_notes,
                config=active_config,
                title=audio_file.stem,
                pedal_events=transcription.pedal_events,
                beat_times_seconds=transcription.beat_times_seconds,
                rolled_chord_onsets_seconds=rolled_onsets,
            )
            chord_events = detect_and_attach_chords(
                score=score,
                config=active_config,
                tempo_bpm=timeline.tempo_bpm,
                audio_chroma=transcription.audio_chroma,
                chroma_frame_times_seconds=transcription.chroma_frame_times_seconds,
                is_full_mix=True,
            )
            print(
                f"[Harmony] Merged {len(vl_harmony_raw)}/{len(vl_notes)} diatonic voice-led chord tones "
                f"into engraved stream: {pre_harmony_count} -> {len(combined_notes)} notes"
            )

    if compress_repeats_enabled:
        score, compression_report = compress_repeats(score, config=active_config)
    else:
        measure_count = len(list(score.parts[0].getElementsByClass(stream.Measure))) if score.parts else 0
        compression_report = CompressionReport(measure_count, measure_count, 0, 0, False)

    if active_config.transpose_semitones != 0 or active_config.target_key_signature is not None:
        score = transpose_score(
            score,
            semitones=active_config.transpose_semitones,
            target_key_str=active_config.target_key_signature,
        )

    if active_config.human_playable:
        score = ensure_human_playable(
            score,
            max_hand_span_semitones=active_config.max_hand_span_semitones,
        )

    if active_config.simplification_level != "original":
        score = simplify_score(
            score,
            level=active_config.simplification_level,
            max_hand_span_semitones=active_config.max_hand_span_semitones,
        )

    # Always strip trailing all-rest measures before IR snapshot and engraving
    strip_trailing_empty_measures(score)

    # Suppress ChordSymbol annotations above the treble staff when --no-chords is requested
    if not active_config.show_chords:
        for cs in list(score.recurse().getElementsByClass(harmony.ChordSymbol)):
            if cs.activeSite is not None:
                cs.activeSite.remove(cs)

    # Capture sounding-pitch IR BEFORE export_score() writes/mutates MXL Ottava transpositions
    ir_snapshot = None
    if active_config.export_grand_staff_midi or active_config.export_diagnostics:
        from src.engraving.m21_adapter import music21_score_to_ir
        from src.symbolic.cleaner import compute_ottava_spans_ir

        ir_snapshot = music21_score_to_ir(score)
        ir_snapshot.ottava_spans = compute_ottava_spans_ir(ir_snapshot, config=active_config)

    use_direct_neural_midi = (
        active_config.transpose_semitones == 0
        and active_config.target_key_signature is None
        and active_config.simplification_level == "original"
        and not active_config.human_playable
    )
    export_result = export_score(
        score=score,
        output_dir=output_dir,
        stem_name=audio_file.stem,
        formats=active_config.export_formats,
        raw_midi_notes=transcription.notes if use_direct_neural_midi else None,
        pedal_events=transcription.pedal_events if use_direct_neural_midi else None,
        tempo_bpm=timeline.tempo_bpm,
        display_title=audio_file.stem,
        output_stem_max_length=active_config.output_stem_max_length,
    )

    base_stem = (
        export_result.mxl_path.stem
        if export_result.mxl_path
        else (export_result.mid_path.stem if export_result.mid_path else audio_file.stem)
    )
    if active_config.export_grand_staff_midi and ir_snapshot is not None:
        from src.engraving.exporter import write_grand_staff_midi_from_ir

        gs_path = Path(output_dir) / f"{base_stem}_grand_staff.mid"
        export_result.grand_staff_mid_path = write_grand_staff_midi_from_ir(ir_snapshot, gs_path)

    if active_config.export_stems:
        from src.audio.transcriber import export_stem_midis

        stem_notes_to_export = list(transcription.notes) + vl_harmony_raw
        export_stem_midis(stem_notes_to_export, output_dir, base_stem, tempo_bpm=timeline.tempo_bpm)

    if active_config.export_diagnostics and ir_snapshot is not None:
        from src.engraving.diagnostics import generate_diagnostics_report

        generate_diagnostics_report(
            ir_snapshot,
            output_dir,
            base_stem,
            metadata={
                "Backend": transcription.backend_used,
                "Tempo BPM": f"{timeline.tempo_bpm:.1f}",
                "Time Signature": timeline.time_signature_str,
                "Key Sharps": timeline.detected_key_sharps,
                "PDF Backend": export_result.pdf_backend,
            },
        )

    return PipelineOutput(
        score=score,
        export_result=export_result,
        chord_events=chord_events,
        compression_report=compression_report,
        backend_used=transcription.backend_used,
    )


def transform_existing_score(
    score_path: Path,
    output_dir: Path,
    transpose_semitones: int = 0,
    target_key_signature: str | None = None,
    simplification_level: SimplificationLevel = "original",
    formats: tuple[str, ...] = ("mxl", "mid", "pdf", "svg"),
) -> ExportResult:
    """Post-process an existing .mxl/.musicxml score (transpose and/or simplify) without re-transcribing."""
    resolved = Path(score_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Score file not found: {resolved}")

    parsed = converter.parse(str(resolved))
    if not isinstance(parsed, stream.Score):
        raise ValueError(f"Parsed file is not a music21 Score: {resolved}")

    score = parsed
    if transpose_semitones != 0 or target_key_signature is not None:
        score = transpose_score(score, semitones=transpose_semitones, target_key_str=target_key_signature)
    if simplification_level != "original":
        score = simplify_score(score, level=simplification_level)

    suffix_parts: list[str] = []
    if transpose_semitones != 0:
        suffix_parts.append(f"t{transpose_semitones:+d}")
    if target_key_signature:
        suffix_parts.append(target_key_signature.replace(" ", "_"))
    if simplification_level != "original":
        suffix_parts.append(simplification_level)
    out_stem = f"{resolved.stem}_{'_'.join(suffix_parts)}" if suffix_parts else resolved.stem

    return export_score(score=score, output_dir=output_dir, stem_name=out_stem, formats=formats)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="piano-converter",
        description="End-to-End MP3/WAV-to-Piano Sheet Music Converter",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    convert_parser = subparsers.add_parser("convert", help="Convert an audio file or YouTube URL to piano sheet music.")
    convert_parser.add_argument("input_audio", type=str, help="Path to .mp3/.wav file OR YouTube video URL.")
    convert_parser.add_argument("-o", "--output-dir", type=Path, default=Path("output"), help="Output directory.")
    convert_parser.add_argument("--mode", choices=("auto", "full_mix", "solo_piano"), default="auto")
    convert_parser.add_argument("--separator-backend", choices=("auto", "audio_separator", "demucs", "hpss"), default="auto")
    convert_parser.add_argument("--piano-backend", choices=("bytedance", "transkun"), default="bytedance")
    convert_parser.add_argument("--fullmix-backend", choices=("pop2piano", "demucs"), default="pop2piano")
    convert_parser.add_argument("--composer", type=str, default="composer1", help="Pop2Piano composer style ID (composer1-composer21).")
    convert_parser.add_argument("--no-chords", action="store_true", help="Hide ChordSymbol text above the treble staff.")
    convert_parser.add_argument("--transpose", type=int, default=0, help="Transpose by semitones.")
    convert_parser.add_argument("--target-key", type=str, default=None, help="Target key signature (e.g. 'G', 'Am').")
    convert_parser.add_argument("--simplify", choices=("original", "intermediate", "beginner"), default="original")
    convert_parser.add_argument("--human-playable", action="store_true", help="Cap hand spans (<=1 octave), <=4 notes/hand, and smooth impossible leaps.")
    convert_parser.add_argument("--no-repeats", action="store_true", help="Disable repeat compression.")
    convert_parser.add_argument("--force", action="store_true", help="Bypass stem cache and duration guardrail.")
    convert_parser.add_argument("--retranscribe", action="store_true", help="Bypass raw MIDI cache and re-run neural transcription.")
    convert_parser.add_argument("--export-stems", action="store_true", help="Export per-stem MIDIs under <output_dir>/stems/.")
    convert_parser.add_argument("--diagnostics", action="store_true", help="Write HTML/PNG piano-roll audit report.")
    convert_parser.add_argument("--formats", type=str, default="mxl,mid,pdf", help="Comma-separated export formats.")

    transform_parser = subparsers.add_parser("transform", help="Transpose or simplify an existing .mxl score.")
    transform_parser.add_argument("input_score", type=Path, help="Path to existing .mxl or .musicxml score.")
    transform_parser.add_argument("-o", "--output-dir", type=Path, default=Path("output"), help="Output directory.")
    transform_parser.add_argument("--transpose", type=int, default=0, help="Transpose by semitones.")
    transform_parser.add_argument("--target-key", type=str, default=None, help="Target key signature.")
    transform_parser.add_argument("--simplify", choices=("original", "intermediate", "beginner"), default="original")
    transform_parser.add_argument("--formats", type=str, default="mxl,mid,pdf", help="Comma-separated export formats.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    formats = tuple(fmt.strip() for fmt in args.formats.split(",") if fmt.strip())

    if args.command == "convert":
        audio_mode: AudioInputMode = args.mode
        simplification: SimplificationLevel = args.simplify
        raw_input = str(args.input_audio).strip()
        audio_path = download_youtube_audio(raw_input) if is_youtube_url(raw_input) else Path(raw_input)
        cfg = ConverterConfig(
            audio_mode=audio_mode,
            separator_backend=args.separator_backend,
            piano_backend=args.piano_backend,
            fullmix_backend=args.fullmix_backend,
            pop2piano_composer=args.composer,
            show_chords=not args.no_chords,
            use_stem_cache=not args.force,
            allow_long_audio=args.force,
            retranscribe=args.retranscribe,
            transpose_semitones=args.transpose,
            target_key_signature=args.target_key,
            simplification_level=simplification,
            human_playable=args.human_playable,
            export_stems=args.export_stems,
            export_diagnostics=args.diagnostics,
            export_formats=formats,
        )
        result = convert_audio_to_sheet_music(
            audio_path=audio_path,
            output_dir=args.output_dir,
            config=cfg,
            compress_repeats_enabled=not args.no_repeats,
        )
        print(f"Conversion complete (backend: {result.backend_used})")
        if result.export_result.mxl_path:
            print(f"  MXL: {result.export_result.mxl_path}")
        if result.export_result.mid_path:
            print(f"  MID: {result.export_result.mid_path}")
        if result.export_result.grand_staff_mid_path:
            print(f"  GRAND_STAFF_MID: {result.export_result.grand_staff_mid_path}")
        if result.export_result.pdf_path:
            print(f"  PDF ({result.export_result.pdf_backend}): {result.export_result.pdf_path}")
        return 0

    if args.command == "transform":
        simplification_lvl: SimplificationLevel = args.simplify
        export_res = transform_existing_score(
            score_path=args.input_score,
            output_dir=args.output_dir,
            transpose_semitones=args.transpose,
            target_key_signature=args.target_key,
            simplification_level=simplification_lvl,
            formats=formats,
        )
        print("Score transformation complete:")
        if export_res.mxl_path:
            print(f"  MXL: {export_res.mxl_path}")
        if export_res.mid_path:
            print(f"  MID: {export_res.mid_path}")
        if export_res.pdf_path:
            print(f"  PDF ({export_res.pdf_backend}): {export_res.pdf_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
