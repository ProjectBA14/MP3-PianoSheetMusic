# MP3-to-Piano Sheet Music Converter

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v2.0-blue.svg)](CHANGELOG.md)
[![Tests](https://img.shields.io/badge/pytest-67%20passed-brightgreen.svg)](#running-tests)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20CPU%20Ready-lightgrey.svg)](#installation)

An end-to-end Python pipeline and desktop GUI that converts **`.mp3` / `.wav` files** and **YouTube URLs** into publication-grade **Grand Staff piano sheet music** (`.pdf` and `.mxl`) with ASCII-safe keyboard chord symbols above the treble staff, plus a faithful playable `.mid` file.

---

## Table of Contents

- [Overview & Deliverables](#overview--deliverables)
- [How It Works (Pipeline Architecture)](#how-it-works-pipeline-architecture)
- [Why It Works: Key Engineering Decisions](#why-it-works-key-engineering-decisions)
- [Improvements Made Over Naive Audio-to-Score Pipelines](#improvements-made-over-naive-audio-to-score-pipelines)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Running Tests](#running-tests)
- [Current Status & Roadmap](#current-status--roadmap)

---

## Overview & Deliverables

Every conversion run generates a **clean, versioned deliverable set** (`<clean_name>_v<N>.*`) with zero leftover temporary files (`.svg`, `.png`, `.html`, `.jpg`) in the output folder:

| Output | Purpose | Details |
| :--- | :--- | :--- |
| **`<name>_v<N>.pdf`** | Printable sheet music | Grand Staff (Treble + Bass), key/time signature, optional chord symbols (`--no-chords`), dynamics, clean `<pedal line="yes"/>` brackets, `8va`/`8vb`, rolled-chord marks, redundant `♮` signs stripped, trailing empty bars trimmed. Verified non-blank via PyMuPDF. |
| **`<name>_v<N>.mxl`** | Editable notation | Compressed MusicXML with sanitized XML (pedal brackets, stripped redundant naturals, sounding-pitch `Ottava`) for MuseScore, Dorico, Finale, or Sibelius—also usable with `transform`. |
| **`<name>_v<N>.mid`** | Practice / playback MIDI | Exported directly from the de-cluttered neural MIDI preserving real velocities, rubato timing, full `A0–C8` pitch range (solo piano), and `CC64` sustain pedal events. |
| **`<name>_v<N>_grand_staff.mid`** | Editable 2-track MIDI | Pre-split `RightHand` + `LeftHand` (with `CC64`) generated directly from `PianoScoreIR` at sounding pitch for 1-click import into MuseScore, Dorico, or any DAW. |

---

## How It Works (Pipeline Architecture)

The converter separates **acoustic extraction**, **symbolic notation hygiene**, **harmonic/structural analysis**, and **engraving** into distinct, cache-friendly stages:

```mermaid
flowchart TD
    A["Input: MP3 / WAV / YouTube URL"] --> B{"Raw MIDI Cache Hit?"}
    B -- Yes --> F["Pre-Quantization De-Clutterer\n(40ms roll clustering, velocity gate,\nblip & overtone removal)"]
    B -- No --> C{"Auto-Detect Mode\n(solo_piano vs full_mix)"}
    C -- Solo Piano --> D["ByteDance PianoTranscription\n(Notes + Velocities + CC64 Pedal)"]
    C -- Full Mix --> E["Pop2Piano (Primary, no essentia)\n(44.1 kHz, --composer style)\nFallback: Demucs htdemucs_ft + pyin + ByteDance"]
    D --> F
    E --> F
    F --> G["Canonical PianoScoreIR Builder\n(beat_tracker.py, windowed phase align,\nfull-stream key detection, cross-bar ties)"]
    G --> H["Cleaner & Two-Pass Voice Splitter\n(RH/LH split, hand-span re-routing,\nhomophonic-safe Voice 1/2, ottava)"]
    H --> I["Chord Engine & Key Hysteresis\n(fewest-accidental enharmonic keys,\nsustained modulations, optional --no-chords)"]
    I --> J["Expressive Notation & Form\n(dynamics, accents, arpeggios,\ndebounced pedal brackets, optional repeats)"]
    J --> K{"Post-Processing\n(transpose / human-playable / simplify)"}
    K --> L["m21_adapter.py -> Exporter & Verify\n(.mxl, .mid, _grand_staff.mid, .pdf,\n--diagnostics, --export-stems)"]
```

### Stage-by-Stage Flow

1. **Input & Caching (`src/audio/youtube_fetcher.py`, `src/audio/transcriber.py`)**
   - YouTube links automatically strip radio/playlist parameters (`&list=RD...&start_radio=1`) and download a single track using `yt-dlp` (`bestaudio/best`).
   - Raw neural transcription outputs (`*_raw.mid`, `*_pedal.json`, `*_features.npz`) are cached by file hash so subsequent symbolic/engraving runs finish in ~10 seconds unless `--retranscribe` is passed.

2. **Routing & Transcription (`src/audio/separator.py`, `src/audio/transcriber.py`)**
   - In `--mode auto`, harmonic-to-percussive analysis (`librosa.effects.hpss`) distinguishes solo piano recordings from full-band mixes.
   - **Solo piano** bypasses separation completely and transcribes straight through ByteDance's `piano_transcription_inference` (PyTorch, CPU-ready; optional `transkun` via `--piano-backend transkun`).
   - **Full-mix songs** default to **`sweetcocoa/pop2piano`** (`transformers`, `44.1 kHz` mono, `essentia`-free and `resampy`-free on Windows Python 3.12 CPU with beats injected from `beat_tracker.py` and selectable `--composer composer1`–`composer21`). If unavailable or failing, logs a `WARNING` and falls back to **`demucs` `htdemucs_ft`** + `pyin` (`vocals`/`bass`) + polyphonic `other.wav` + two-key silence/rest gate + consonance/clash filtering.

3. **Pre-Quantization De-Cluttering (`src/symbolic/cleaner.py`)**
   - Detects expressive **rolled chords** (`18ms–100ms` staggered attacks, `>= 3` pitches) before collapsing chord jitter (`<= 40ms`).
   - Removes quiet ghost notes (`velocity < 22` or `< max(18, 0.28 × local_2bar_mean)`), micro-blips (`< 55ms`), and harmonic overtone spikes (`+12`, `+19`, `+24` semitones).

4. **Windowed Quantization & Key Detection (`src/symbolic/quantizer.py`)**
   - Tracks beats with `librosa` and computes **per-8-bar onset phase shifts** so expressive rubato doesn't cause a global drift into leading 16th rests.
   - Applies the exact same windowed shift to both note start and end times, enabling 16th-note resolution only when `>= 3` consecutive rapid onset gaps occur.
   - Detects the initial key signature on the **full, un-pruned note stream** before voice splitting.

5. **Hand Splitting, Voice Separation & Cleanup (`src/symbolic/voice_splitter.py`, `src/symbolic/cleaner.py`)**
   - Two-pass RH/LH assignment respects a pitch floor (`C4` / MIDI 60) and re-routes wide simultaneous RH clusters (`> 12` semitones) down to the Left Hand instead of deleting notes.
   - Homophonic-safe Voice 1 / Voice 2 splitting only creates a second treble voice when events **genuinely overlap in time**, eliminating orphan rests.
   - Cleans micro-rests, splits awkward durations cleanly across mid-bar boundaries (zero triple-dotted notes), respells notes to the active key's sharp/flat polarity, and applies `8va`/`8vb` ottava brackets **after** all note mutations.

6. **Chord Symbols & Mid-Song Key Changes (`src/symbolic/chord_engine.py`)**
   - Scores chord candidates with triad bias (`""` / `"m"` preferred over passing-tone `sus4`), Beat-1/3 placement, and duration-gated slash bass (`>= 1.0` quarter-note on strong beats or true pedal points).
   - Tracks sustained (`>= 4` bars) mid-song modulations and inserts new `KeySignature` objects on both staves.

7. **Expressive Markings, Repeats & Playability (`src/symbolic/expressive.py`, `repeat_finder.py`, `simplifier.py`, `transposer.py`)**
   - Adds relative dynamics (`p`–`ff`), restrained accents, arpeggio wavy-line marks on detected rolled chords, and a debounced (`>= 250ms`) `Ped. *` **boolean state machine** that accounts for trimmed leading bars and phase shifts.
   - Optional repeat compression (`|: :|`), synchronized transposition (notes + key + chord symbols in lockstep), **Human-Playable Guarantee** (`<= 1` octave hand span, `<= 3` notes/hand, smoothed leaps), and difficulty simplification (`intermediate`, `beginner`).

8. **Engraving & Verification (`src/engraving/exporter.py`)**
   - Priority PDF backend chain: **MuseScore CLI → LilyPond → Verovio + Headless Edge (`msedge.exe --headless=new`) → CairoSVG**.
   - Opens every generated `.pdf` with PyMuPDF (`fitz`) and asserts non-white pixel coverage so blank-staff font-stripping bugs fail loudly instead of silently shipping an empty PDF.

---

## Why It Works: Key Engineering Decisions

- **Neural MIDI ≠ Printable Sheet Music:** Raw transcription captures real acoustics (rubato, rolled chords, overtones, pedal bleed). Separating *de-cluttering* (in seconds) from *quantization* (in beats) prevents rounding errors from turning expressive performances into unreadable 32nd-note clusters.
- **Direct MIDI Export Keeps Musicality:** Exporting `.mid` from `music21` flattens rubato, drops `CC64` sustain pedal events, and plays chord symbols as robotic block chords. Bypassing `music21` for original-mode `.mid` export preserves the actual performance.
- **Full 88-Key Range for Solo Piano:** Register folding (`A1–C6`) destroys high sparkling intros and deep bass octaves on piano arrangements. Solo piano mode preserves `A0–C8` and uses `8va`/`8vb` markings for readability instead.
- **Cache-First Architecture:** Running ByteDance on CPU takes minutes per track; caching raw MIDI/pedal events lets you iterate on engraving, transposition, chords, or difficulty in seconds.

---

## Improvements Made Over Naive Audio-to-Score Pipelines

| Problem Encountered | Root Cause | Fix Implemented |
| :--- | :--- | :--- |
| **Blank PDF pages (only text visible)** | `svglib` / `reportlab` stripped Verovio's embedded `@font-face` SMuFL music fonts (`Leipzig`). | Switched to MuseScore/LilyPond or **Verovio + Headless Edge**, plus mandatory PyMuPDF non-blank pixel verification. |
| **All notes stacked on Beat 1** | `measure.remove(elem)` in `music21` reset `elem.offset` to `0.0` before reading it. | Capture `(float(e.offset), e)` before removal; only group notes into chords when quantized offsets match strictly. |
| **Black boxes (`■`) on chords & titles** | Unsupported Unicode music symbols (`♯`, `♭`, `ø`, `°`, `／`) in MusicXML/Verovio. | Sanitize titles and chord labels to pure ASCII (`C#m7`, `Bbmaj7`, `F#m7b5`), converting flats to `-` internally for `music21`. |
| **Global leading 16th-rest shift** | Single global beat offset drifted under expressive rubato. | Switched to per-8-bar windowed onset-phase alignment applied identically to both `start_q` and `end_q`. |
| **Orphan Voice-2 rests in Treble staff** | Splitting homophonic `Chord → Note → Chord` sequences into two voices. | Only split Treble into Voice 1 / Voice 2 when note events genuinely overlap in time. |
| **Robotic `.mid` with chord spam** | `music21` wrote `ChordSymbol` block chords and dropped `CC64` pedal events. | Write `.mid` directly from de-cluttered neural MIDI + `CC64` (and strip `ChordSymbol`s whenever exporting from a transformed score). |
| **Passing-tone `sus4` & slash-chord spam** | Short melody notes on weak beats weighted too heavily. | Increased triad bonus (`0.22`), raised chord novelty threshold (`0.55`), restricted to Beat 1/3, and gated slash bass on `>= 1.0q` strong-beat bass notes. |
| **Orphan `*` pedal releases** | Pedal timestamps weren't shifted after trimming empty intro bars. | Tracked `leading_bars_trimmed` and `phase_shift_quarters`, enforcing a strict `pedal_active` state machine. |
| **Impossible hand stretches in RH** | Low accompaniment notes (`G4`/`A3`) bleeding into Treble alongside high melody notes. | Raised `melody_min_midi_pitch` to `60` (`C4`) and re-routed simultaneous RH clusters `> 12` semitones to LH. |
| **Missing `8va` brackets** | Note-mutating passes ran *after* `Ottava` spanners were attached, breaking object references. | Moved `apply_ottava_brackets()` to execute **after** all note-mutating passes. |
| **Flat-key `ChordSymbol` crashes** | `music21` expects `-` (`B-maj7`), not `b` (`bmaj7`). | Added `_to_music21_chord_label()` normalization prior to `ChordSymbol` construction. |
| **Broken YouTube downloads** | Hardcoded format IDs fail when YouTube serves WebM/Opus; playlist URLs grab whole mixes. | Use `'format': 'bestaudio/best'`, `noplaylist=True`, strip `&list=RD...`, and fall back across `player_client` profiles. |

---

## Features

- **Desktop GUI (`src/gui.py` / `launch_gui.bat`)** — Browse local audio or paste YouTube links, pick audio mode / difficulty / transpose / target key, toggle Human-Playable Guarantee (ON by default) and repeat compression, view live progress logs, and open the generated PDF or output folder.
- **Standalone Post-Processing (`transform`)** — Transpose (`--transpose` / `--target-key`) or simplify (`--simplify intermediate|beginner`) any existing `.mxl` score without re-running audio transcription.
- **Synchronized Transposition** — Shifts every piano note, key signature, and above-staff chord symbol in lockstep (no double-transposed slash-chord bass notes).
- **Repeat Compression (`src/symbolic/repeat_finder.py`)** — Detects genuinely repeated 4- or 8-bar sections (`>= 98%` similarity, non-empty bars only) and adds `|: :|` brackets with validated `expandRepeats()` integrity.
- **Human-Playable Guarantee** — Optional post-processing pass enforcing `<= 1` octave hand spans, `<= 3` notes per hand, and smoothed leaps.

---

## Installation

### 1. Prerequisites
- **Python 3.12+** (tested on Windows 10/11, Python `3.12.6`, CPU-only)
- **FFmpeg** on `PATH` (required by `yt-dlp` and audio conversion)
- **Microsoft Edge** (pre-installed on Windows; used automatically as a headless Verovio PDF renderer if MuseScore/LilyPond aren't installed)

### 2. Clone & Install Core Dependencies
```powershell
git clone https://github.com/ProjectBA14/MP3-PianoSheetMusic.git
cd MP3-PianoSheetMusic
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install Neural Transcription & Stem Separation Backends
Uncomment or install these for real audio transcription (CPU works; CUDA GPU accelerates inference):
```powershell
pip install piano-transcription-inference audioread requests demucs
```
> **Note:** On the first solo-piano run, the ByteDance checkpoint (`note_F1=0.9677_pedal_F1=0.9186.pth`, ~172 MB) downloads automatically to `~/piano_transcription_inference_data/`.

### 4. YouTube Support & PyMuPDF Verification
```powershell
pip install -U --pre "yt-dlp[default]"
pip install pymupdf
```

### 5. Optional: Publication-Grade Local Engravers
The exporter automatically uses **MuseScore 4/3** or **LilyPond** if found on `PATH` (or standard Windows install paths like `C:\Program Files\MuseScore 4\bin\MuseScore4.exe`), falling back gracefully to **Verovio + Headless Edge**.

---

## Usage

### Desktop GUI
Double-click `launch_gui.bat` or run:
```powershell
python -m src.gui
```

### CLI: Convert Local Audio or YouTube URL
```powershell
# Convert a local MP3 (auto-detects solo piano vs. full mix)
python -m src.cli convert path/to/song.mp3 -o output/

# Convert a YouTube URL with Human-Playable Guarantee enabled
python -m src.cli convert "https://www.youtube.com/watch?v=VIDEO_ID" -o output/ --human-playable

# Force solo-piano mode, transpose to G major, intermediate difficulty
python -m src.cli convert path/to/song.mp3 -o output/ --mode solo_piano --target-key G --simplify intermediate

# Force fresh re-transcription (bypass raw MIDI cache)
python -m src.cli convert path/to/song.mp3 -o output/ --retranscribe
```

### CLI: Post-Process an Existing `.mxl` Score (Instant)
```powershell
python -m src.cli transform output/song_v1.mxl -o output/ --transpose 2 --simplify beginner
```

### CLI Options Reference (`convert`)
| Flag | Default | Description |
| :--- | :--- | :--- |
| `-o, --output-dir` | `output` | Destination folder for `.pdf`, `.mxl`, `.mid`, `_grand_staff.mid`. |
| `--mode` | `auto` | `auto`, `solo_piano`, or `full_mix`. |
| `--separator-backend` | `auto` | `auto`, `audio_separator`, `demucs`, or `hpss`. |
| `--piano-backend` | `bytedance` | `bytedance` or `transkun` (solo piano). |
| `--fullmix-backend` | `pop2piano` | `pop2piano` (primary) or `demucs` (fallback). |
| `--composer` | `composer1` | `Pop2Piano` style ID (`composer1`–`composer21`). |
| `--no-chords` | `False` | Hide `ChordSymbol` text above the treble staff. |
| `--transpose` | `0` | Transpose score and chords by semitones. |
| `--target-key` | `None` | Transpose to a target key (e.g., `G`, `Am`). |
| `--simplify` | `original` | `original`, `intermediate`, or `beginner`. |
| `--human-playable` | `False` | Cap hand spans (`<= 12` semitones), `<= 4` notes/hand, smooth leaps. |
| `--no-repeats` | `False` | Disable repeat-bracket compression. |
| `--force` | `False` | Bypass stem cache and duration guardrail (`900s`). |
| `--retranscribe` | `False` | Bypass raw MIDI cache and re-run neural transcription. |
| `--export-stems` | `False` | Export per-stem MIDIs under `<output_dir>/stems/`. |
| `--diagnostics` | `False` | Write HTML/PNG piano-roll + flagged-bar audit report. |
| `--formats` | `mxl,mid,pdf` | Comma-separated output formats. |

---

## Project Structure

```text
MP3-PianoSheetMusic/
├── launch_gui.bat              # Windows one-click GUI launcher
├── CHANGELOG.md                # Release notes (v2.0)
├── requirements.txt            # Core & optional Python dependencies
├── src/
│   ├── config.py               # Centralized ConverterConfig thresholds & flags
│   ├── cli.py                  # CLI & high-level pipeline orchestration
│   ├── gui.py                  # Tkinter desktop GUI (with cancel_event & --no-chords)
│   ├── audio/
│   │   ├── beat_tracker.py     # beat_this / librosa time-varying beat & meter tracker
│   │   ├── separator.py        # Multi-feature solo-piano router & SeparatorBackend
│   │   ├── transcriber.py      # ByteDance, Pop2Piano (no essentia), pyin & caching
│   │   └── youtube_fetcher.py  # ID-only yt-dlp audio downloader & metadata cache
│   ├── symbolic/
│   │   ├── ir.py               # Canonical pure-Python PianoScoreIR dataclasses
│   │   ├── cleaner.py          # De-cluttering, rolled chords, grid/rest trim, Ottava
│   │   ├── quantizer.py        # Windowed beat/phase alignment & full-stream key detection
│   │   ├── voice_splitter.py   # Two-pass RH/LH split & homophonic-safe treble voices
│   │   ├── chord_engine.py     # Chord engine, enharmonic normalization & key hysteresis
│   │   ├── expressive.py       # Dynamics, accents, arpeggios & debounced pedal marks
│   │   ├── repeat_finder.py    # Measure-hashed repeat compression
│   │   ├── transposer.py       # Synchronized note + key + chord transposition
│   │   └── simplifier.py       # Human-playable guarantee & difficulty simplification
│   └── engraving/
│       ├── m21_adapter.py      # Isolated PianoScoreIR <-> music21 conversion boundary
│       ├── exporter.py         # MusicXML sanitization, pedal brackets, .mxl/dual .mid/.pdf
│       └── diagnostics.py      # --diagnostics HTML/PNG piano-roll + flagged-bar report
└── tests/                      # 16 test files, 67 passing pytest tests
```

---

## Running Tests

```powershell
python -m pytest -v
```
Covers de-cluttering, rolled-chord detection, windowed phase alignment, beat-1 chord-stacking regression, triple-dot elimination, hand-span re-routing, chord detection/triad bias, repeat validation, synchronized transposition, human-playability, and end-to-end pipeline export.

---

## Current Status & v2.0 Highlights

- **Tier-1 Solo Piano (`--mode solo_piano` / auto-detected):** Production-grade on real arrangements (*Emberfire*: `1,065` vs `1,053` reference notes, exact `112 BPM`, `72` exact bars, trailing rests trimmed, redundant `♮` signs cut `274 -> 15` (`-94.5%`), `65` clean `<pedal line="yes"/>` brackets, `--no-chords` toggle, full untruncated `display_title`, fewest-accidental enharmonic key spelling such as `Db major` 5b).
- **Tier-2 Full-Mix (`--mode full_mix`):** Powered by `sweetcocoa/pop2piano` (`Pop2PianoForConditionalGeneration`) with **no `essentia` or `resampy`** on Windows Python 3.12 CPU (`beat_tracker.py` injects beats directly, selectable `--composer` styles `composer1`–`composer21`, `WARNING`-logged `demucs` fallback). On *Cinderella*: runtime `427s -> 49s` (~8.7x faster), `323 -> 723` notes (up to `1,000` depending on composer/fallback), `117.2s` coverage, `10 -> 0–1` minor-2nd clashes.
- **Architecture & Exports:** Canonical `PianoScoreIR` (`src/symbolic/ir.py`), `music21` isolated to `src/engraving/m21_adapter.py` and `exporter.py`, sounding-pitch 2-track `_grand_staff.mid`, `--diagnostics` HTML/PNG piano-roll audit, `--export-stems` with tolerant `note_stems` cache persistence.
- **Hygiene & Tests:** Centralized `ConverterConfig`, versioned composite cache keys, ID-only YouTube cache, subprocess timeouts, cooperative GUI `cancel_event`, and **`67` passing pytest tests**.

### Known Limitations
- `beat_this` checkpoint download may fail offline or on restricted networks, falling back cleanly (with a `WARNING`) to `librosa`'s time-varying beat tracker.
- `basic-pitch[onnx]` cannot install on Python 3.12 + NumPy 2.3.1 (so the `demucs` fallback logs a `WARNING` and uses ByteDance `PianoTranscription` for polyphonic `other.wav`).
- `Pop2Piano` runs on CPU in ~50s per 2-minute track; first run downloads Hugging Face weights into `~/.cache/huggingface/`.
- On full-mix `demucs` fallback, occasional pitch drift remains in `bass`/`vocals` `pyin` contours.

See [CHANGELOG.md](CHANGELOG.md) for the complete v2.0 release notes.
