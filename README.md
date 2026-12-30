# MP3-to-Piano Sheet Music Converter

[](https://www.python.org/downloads/)
[](CHANGELOG.md)
[](#running-tests)

A Python CLI and Tkinter desktop app that converts local audio (`.mp3`, `.wav`, `.flac`, `.ogg`, `.m4a`) and single-track YouTube links into playable Grand Staff piano sheet music (`.pdf`, `.mxl`) and MIDI (`.mid` plus a pre-split 2-track Right Hand / Left Hand `_grand_staff.mid`).

Built primarily for **solo piano and keyboard recordings** (using ByteDance's `piano_transcription_inference`), with an experimental **full-mix mode** powered by `sweetcocoa/pop2piano` that runs on CPU without `essentia` or `resampy`.

## Outputs

Every run creates a versioned set under `output/` (`<name>_v<N>.*`) and cleans up all temporary SVG/HTML/profile files automatically:

| File | What It's For |
| :--- | :--- |
| `<name>_v<N>.pdf` | Printable Grand Staff sheet music (key/time signatures, dynamics, `<pedal line="yes"/>` brackets, `8va`/`8vb`, rolled chords, optional chord symbols, redundant `♮` signs stripped, trailing empty bars trimmed). Verified non-blank via PyMuPDF. |
| `<name>_v<N>.mxl` | Sanitized MusicXML for MuseScore, Dorico, Finale, or Sibelius (also accepted by `transform`). |
| `<name>_v<N>.mid` | Performance MIDI exported from the de-cluttered neural transcription (keeps real velocities, rubato, `A0-C8` range, and `CC64` sustain pedal). |
| `<name>_v<N>_grand_staff.mid` | Quantized 2-track MIDI (`RightHand` + `LeftHand` + `CC64`) built from sounding pitches for clean 1-click import into MuseScore or a DAW. |

Optional flags also generate `<output_dir>/stems/*.mid` (`--export-stems`) and an HTML/PNG piano-roll audit report (`--diagnostics`).

## Architecture

```mermaid
flowchart TD
    A["MP3 / WAV / YouTube URL"] --> B{"Versioned Cache Hit?"}
    B -- Yes --> F["Pre-Quantization Cleaner\n(rolled chords, velocity gate, blips, overtones)"]
    B -- No --> C{"Mode Router\n(solo_piano vs full_mix)"}
    C -- Solo Piano --> D["ByteDance PianoTranscription\n(optional: Transkun)"]
    C -- Full Mix --> E["Pop2Piano (44.1 kHz, no essentia)\nFallback: Demucs htdemucs_ft + pyin"]
    D --> F
    E --> F
    F --> G["Canonical PianoScoreIR\n(beat_tracker, quantization, RH/LH split,\nplayability, chords, key hysteresis, Ottava)"]
    G --> H["m21_adapter.py -> Exporter\n(.mxl, .pdf, .mid, _grand_staff.mid, --diagnostics)"]
```

- **Decoupled IR (`src/symbolic/ir.py`):** Symbolic processing runs on pure-Python dataclasses (`PianoScoreIR`), keeping `music21` isolated to `src/engraving/m21_adapter.py` and `src/engraving/exporter.py`.
- **Two-Tier Transcription:** Solo piano skips source separation and goes straight into ByteDance `piano_transcription_inference` (with `CC64` pedal output). Full-band mixes use `sweetcocoa/pop2piano` with beats injected from `beat_tracker.py` (`beat_this` when available, falling back to `librosa` time-varying tempo) and fall back to `demucs` (`htdemucs_ft`) with a warning log if needed.
- **Versioned Caching:** Raw neural outputs and per-note stem tags are cached using composite SHA-256 keys (`audio + schema + backend + config`) so re-runs for transposition, difficulty, or engraving tweaks finish in ~10-20s.
- **Engraving Backend Chain:** Automatically uses MuseScore CLI or LilyPond if installed on `PATH`, falling back to Verovio + Headless Microsoft Edge (`msedge.exe --headless=new`) and finally CairoSVG.

## Installation

Requires **Python 3.12+**, **FFmpeg** on `PATH`, and **Microsoft Edge** (pre-installed on Windows) if MuseScore or LilyPond are not installed.

```powershell
git clone https://github.com/ProjectBA14/MP3-PianoSheetMusic.git
cd MP3-PianoSheetMusic
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install piano-transcription-inference audioread requests demucs pymupdf
pip install -U --pre "yt-dlp[default]"
```

Model checkpoints download automatically on first run:
- ByteDance solo piano (~172 MB) to `~/piano_transcription_inference_data/`
- `sweetcocoa/pop2piano` to `~/.cache/huggingface/`

## Usage

### Desktop GUI
Double-click `launch_gui.bat` or run:
```powershell
python -m src.gui
```
Supports local files and YouTube URLs, mode/difficulty/key selection, `--no-chords`, `--export-stems`, `--diagnostics`, live logs, and mid-run cancellation.

### CLI
```powershell
# Solo piano or auto-detected input
python -m src.cli convert path/to/song.mp3 -o output/

# Solo piano without chord symbols above the staff (cleaner for classical/soundtracks)
python -m src.cli convert path/to/song.mp3 -o output/ --mode solo_piano --no-chords

# Full-band track using Pop2Piano with a specific arranger style (composer1-composer21)
python -m src.cli convert path/to/song.mp3 -o output/ --mode full_mix --composer composer20

# YouTube URL (radio/playlist params are stripped automatically)
python -m src.cli convert "https://www.youtube.com/watch?v=VIDEO_ID" -o output/ --human-playable

# Post-process an existing MusicXML score without re-transcribing
python -m src.cli transform output/song_v1.mxl -o output/ --target-key G --simplify intermediate
```

### Key CLI Flags (`convert`)

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `-o, --output-dir` | `output` | Output directory |
| `--mode` | `auto` | `auto`, `solo_piano`, or `full_mix` |
| `--piano-backend` | `bytedance` | `bytedance` or `transkun` (solo piano) |
| `--fullmix-backend` | `pop2piano` | `pop2piano` or `demucs` (full mix) |
| `--composer` | `composer1` | `Pop2Piano` style (`composer1`-`composer21`) |
| `--no-chords` | `False` | Omit chord symbols above the treble staff |
| `--human-playable` | `False` | Enforce `<= 12` semitone spans, `<= 4` notes/hand, smoothed leaps |
| `--simplify` | `original` | `original`, `intermediate` (`<= 3` notes/hand), or `beginner` (`<= 2`) |
| `--transpose` / `--target-key` | `0` / `None` | Shift notes, key signature, and chords together |
| `--no-repeats` | `False` | Disable repeat-bracket compression |
| `--retranscribe` | `False` | Ignore cached raw MIDI and run neural inference again |
| `--force` | `False` | Bypass stem cache and the 15-minute duration guardrail |
| `--export-stems` | `False` | Save per-stem MIDIs under `<output_dir>/stems/` |
| `--diagnostics` | `False` | Generate HTML/PNG piano-roll and flagged-bar report |

## Project Structure

```text
MP3-PianoSheetMusic/
├── launch_gui.bat              # Windows GUI launcher
├── CHANGELOG.md                # Release history
├── requirements.txt            # Dependencies
├── src/
│   ├── config.py               # ConverterConfig (all thresholds and defaults)
│   ├── cli.py                  # CLI entry point and pipeline orchestration
│   ├── gui.py                  # Tkinter desktop app (threaded + cancellable)
│   ├── audio/
│   │   ├── beat_tracker.py     # beat_this / librosa time-varying beat & meter tracker
│   │   ├── separator.py        # Solo-piano router and SeparatorBackend
│   │   ├── transcriber.py      # ByteDance, Pop2Piano (no essentia), pyin, caching
│   │   └── youtube_fetcher.py  # ID-only yt-dlp audio downloader
│   ├── symbolic/
│   │   ├── ir.py               # Canonical PianoScoreIR dataclasses
│   │   ├── cleaner.py          # De-clutterer, rolled chords, ties, Ottava
│   │   ├── quantizer.py        # Beat grid selection, phase alignment, key detection
│   │   ├── voice_splitter.py   # RH/LH hand-splitting and treble voice separation
│   │   ├── chord_engine.py     # Chord estimation and enharmonic key hysteresis
│   │   ├── expressive.py       # Dynamics, accents, arpeggios, pedal state machine
│   │   ├── repeat_finder.py    # Repeat compression
│   │   ├── transposer.py       # Synchronized transposition
│   │   └── simplifier.py       # Playability and difficulty reduction
│   └── engraving/
│       ├── m21_adapter.py      # PianoScoreIR <-> music21 boundary
│       ├── exporter.py         # MusicXML sanitization, dual MIDI, PDF rendering
│       └── diagnostics.py      # Piano-roll and flagged-bar audit report
└── tests/                      # 16 test modules (67 pytest tests)
```

## Benchmarks & Known Limitations

Tested on CPU-only Windows (8 cores, Python 3.12):

- **Solo Piano (72-bar reference arrangement):** Transcribed `1,065` notes vs. `1,053` in the human reference, exact `112 BPM`, exact `72` bars after trailing-rest trimming, clean `Db major` (5 flats) modulation, `65` `<pedal line="yes"/>` brackets, and redundant `♮` signs reduced from `274` to `15` (`-94.5%`). Cached re-runs take ~21s.
- **Full-Band Rock Track (2-minute mix, `Pop2Piano`):** Runs in ~49s on CPU (down from ~427s with `Demucs + pyin`), generating `708-1,000` playable two-hand notes across the full track (`0-1` minor-2nd clashes, depending on `--composer`).

**Limitations to know upfront:**
- **Full-mix mode is a draft generator, not a human arranger.** `Pop2Piano` produces recognizable intermediate piano covers, but dense rock/pop mixes still benefit from minor touch-ups in MuseScore using the exported `.mxl` or `_grand_staff.mid`.
- **`beat_this` checkpoint downloads** may fail on expired upstream TLS certificates or offline machines; the pipeline logs a warning and falls back to `librosa`'s time-varying beat tracker. Placing `beat_this-final0.ckpt` in `~/.cache/torch/hub/checkpoints/` enables offline neural downbeats.
- **`basic-pitch[onnx]`** currently conflicts with Python 3.12 + NumPy 2.3.x, so the `demucs` fallback uses ByteDance for polyphonic non-vocal stems when needed.

## Running Tests

```powershell
python -m pytest -v
```

Currently **67 passed** across unit, XML/engraving, cache/path safety, GUI smoke, and acceptance tests. See [CHANGELOG.md](CHANGELOG.md) for v2.0 release notes.
