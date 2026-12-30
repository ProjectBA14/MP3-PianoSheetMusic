# Changelog

All notable changes to `MusicProgram` are documented in this file.

## v2.0 — 2026-12-30

### Tier-1 Solo Piano (`--mode solo_piano`)
- Verified on *Emberfire*: `1,065` vs `1,053` reference notes, exact `112 BPM`, `72` exact bars (trailing empty bars trimmed automatically).
- Redundant diatonic natural signs (`♮`) stripped in MusicXML (`274 -> 15`, **`-94.5%`**), keeping naturals only when canceling a key-signature or same-measure accidental.
- Floating `Ped.` / `*` text converted into clean horizontal `<pedal line="yes" type="start" />` / `<pedal line="yes" type="stop" />` brackets (`65` pairs, `0` floating text tokens).
- Added `--no-chords` CLI flag and `"Show Chord Symbols"` GUI checkbox for clean classical/soundtrack scores.
- Separated untruncated `display_title` from the Windows-safe 64-char ASCII `output_stem`.
- Normalized enharmonic key spelling and hysteresis (`C# -> Db` 5b, `Cb -> B` 5#, `F# <-> Gb` canonicalized) to eliminate Page-3 enharmonic ping-ponging.
- Fixed `music21` 9.7.1 `Ottava` double-shifting with `transposing=False` (keeping MusicXML `<pitch>` at sounding pitch) and raised treble `8va` threshold (`>= E6`, `>= 4` high notes / bar mean `>= C6`).

### Tier-2 Full-Mix (`--mode full_mix`)
- Added `sweetcocoa/pop2piano` (`Pop2PianoForConditionalGeneration`) as primary `--mode full_mix` backend with **no `essentia` and no `resampy`** on Windows Python 3.12 CPU (beats injected directly from `beat_tracker.py`; resampling via `librosa`'s built-in `soxr_hq`).
- Verified on *Cinderella*: runtime `427s -> 49s` (**~8.7x faster**), `323 -> 723` notes (up to `1,000` depending on composer/fallback), `117.2s` coverage, `10 -> 0–1` minor-2nd clashes, 1 stable key signature (`D major`).
- Added selectable `--composer` style IDs (`composer1`–`composer21`) and `WARNING`-logged fallback to `demucs`.
- Improved `demucs` fallback with polyphonic `other.wav` transcription, two-key RMS + spectral-flatness silence/rest gate, priority stem merging, vocal-active suppression, skyline-only break promotion, and chromatic/minor-2nd clash filtering.

### Architecture & Exports
- Canonical pure-Python `PianoScoreIR` (`src/symbolic/ir.py`) with `music21` isolated to `src/engraving/m21_adapter.py` and `src/engraving/exporter.py`.
- Sounding-pitch 2-track pre-split `_grand_staff.mid` export for MuseScore/Dorico/DAW editing.
- `--diagnostics` HTML/PNG piano-roll audit report and `--export-stems` with tolerant `note_stems` cache persistence.

### Hygiene & Tests
- Centralized all thresholds/flags in `ConverterConfig` (`src/config.py`).
- Versioned composite cache keys, ID-only YouTube cache, subprocess timeouts, and cooperative GUI `cancel_event`.
- Full test suite expanded to **`67` passing pytest tests**.
