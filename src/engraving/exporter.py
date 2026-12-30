"""Sheet music engraving and export to .mxl, .mid, .svg, and .pdf with automatic fallbacks."""

from __future__ import annotations

import copy
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from music21 import harmony, metadata, musicxml, stream

from src.audio.transcriber import PedalEvent, RawNoteEvent, raw_notes_to_pretty_midi

logger = logging.getLogger(__name__)


@dataclass
class ExportResult:
    """Paths and backend metadata for exported sheet music deliverables."""

    mxl_path: Path | None = None
    mid_path: Path | None = None
    grand_staff_mid_path: Path | None = None
    svg_paths: list[Path] = field(default_factory=list)
    pdf_path: Path | None = None
    pdf_backend: str = "none"


def sanitize_output_filename(raw_stem: str, max_length: int = 64) -> str:
    """Sanitize output filename stem to Windows-safe ASCII capped at max_length chars."""
    text = raw_stem.replace("／", "-").replace("/", "-").replace("–", "-").replace("—", "-")
    text = "".join(ch for ch in text if 32 <= ord(ch) < 127)
    text = re.sub(r'[<>:"\\|?*]', "", text)
    text = re.sub(r"\s+", " ", text).strip(" .-_")
    if not text:
        return "piano_score"
    if max_length > 0 and len(text) > max_length:
        text = text[:max_length].rstrip(" .-_")
    return text or "piano_score"


def next_versioned_stem(output_dir: Path, clean_stem: str) -> str:
    """Return <clean_stem>_v<N> where N increments above any existing versioned outputs."""
    pattern = re.compile(rf"^{re.escape(clean_stem)}_v(\d+)\.(?:pdf|mxl|mid)$", re.IGNORECASE)
    max_version = 0
    if output_dir.exists():
        for item in output_dir.iterdir():
            match = pattern.match(item.name)
            if match:
                max_version = max(max_version, int(match.group(1)))
    return f"{clean_stem}_v{max_version + 1}"


def verify_pdf_not_blank(pdf_path: Path, min_non_white_percent: float = 3.0) -> float:
    """Render page 1 via PyMuPDF and assert > min_non_white_percent non-white pixels."""
    import numpy as np
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    try:
        if doc.page_count == 0:
            raise RuntimeError(f"Generated PDF has 0 pages: {pdf_path}")
        pix = doc[0].get_pixmap(dpi=150)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        non_white_pct = float(np.mean(np.any(arr[:, :, :3] < 245, axis=2)) * 100.0)
        if non_white_pct <= min_non_white_percent:
            raise RuntimeError(
                f"Generated PDF page 1 failed non-blank check ({non_white_pct:.2f}% <= {min_non_white_percent:.2f}%): {pdf_path}"
            )
        return non_white_pct
    finally:
        doc.close()
def sanitize_score_title(
    raw_title: str | None,
    fallback: str = "Piano Transcription",
    max_length: int | None = None,
) -> str:
    """Sanitize human-readable display_title (full title preserved when max_length is None)."""
    text = (raw_title or "").strip()
    if not text or text.lower() == "1 fragment":
        text = fallback
    text = text.replace("_", " ").replace("／", "-").replace("/", "-").replace("–", "-").replace("—", "-")
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\bAnimenz Piano Sheets\b", "", text, flags=re.IGNORECASE)
    text = "".join(ch for ch in text if 32 <= ord(ch) < 127)
    text = re.sub(r"\s*-\s*-\s*", " - ", text)
    text = re.sub(r"\s+", " ", text).strip(" -_")
    if not text:
        return "Piano Transcription"
    if max_length is None or len(text) <= max_length:
        return text
    truncated = text[:max_length].rsplit(" ", 1)[0].strip(" -_")
    return truncated or text[:max_length]


_SHARP_ORDER: tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER: tuple[str, ...] = ("B", "E", "A", "D", "G", "C", "F")


def _key_signature_alter_map(fifths: int) -> dict[str, int]:
    """Return diatonic alteration (-1, 0, +1) per letter name for a MusicXML <fifths> value."""
    alters = {step: 0 for step in _SHARP_ORDER}
    if fifths > 0:
        for step in _SHARP_ORDER[: min(7, fifths)]:
            alters[step] = 1
    elif fifths < 0:
        for step in _FLAT_ORDER[: min(7, -fifths)]:
            alters[step] = -1
    return alters


def strip_redundant_naturals_musicxml(xml_str: str) -> str:
    """Remove explicit <accidental>natural</accidental> tags that are already diatonic to the key.

    A natural sign is kept ONLY when it cancels a sharp/flat that is either in the active key
    signature or appeared earlier in the same measure on the same (step, octave).
    """
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml_str)
    for part in root.iter():
        if part.tag.split("}")[-1] != "part":
            continue
        active_fifths = 0
        key_alters = _key_signature_alter_map(active_fifths)
        for measure in part:
            if measure.tag.split("}")[-1] != "measure":
                continue
            # Track accidental overrides seen earlier in this measure by (step, octave)
            measure_alters: dict[tuple[str, str], int] = {}
            for elem in list(measure.iter()):
                tag = elem.tag.split("}")[-1]
                if tag == "fifths" and elem.text is not None:
                    try:
                        active_fifths = int(elem.text.strip())
                        key_alters = _key_signature_alter_map(active_fifths)
                    except ValueError:
                        pass
                elif tag == "note":
                    pitch_el = next((c for c in elem if c.tag.split("}")[-1] == "pitch"), None)
                    acc_el = next((c for c in elem if c.tag.split("}")[-1] == "accidental"), None)
                    if pitch_el is None:
                        continue
                    step_el = next((c for c in pitch_el if c.tag.split("}")[-1] == "step"), None)
                    oct_el = next((c for c in pitch_el if c.tag.split("}")[-1] == "octave"), None)
                    alt_el = next((c for c in pitch_el if c.tag.split("}")[-1] == "alter"), None)
                    if step_el is None or oct_el is None or not step_el.text or not oct_el.text:
                        continue
                    step = step_el.text.strip()
                    octave = oct_el.text.strip()
                    alter_val = int(round(float(alt_el.text.strip()))) if (alt_el is not None and alt_el.text) else 0
                    key_alter = key_alters.get(step, 0)
                    prev_alter = measure_alters.get((step, octave), key_alter)

                    if acc_el is not None and (acc_el.text or "").strip().lower() == "natural":
                        if alter_val == 0 and key_alter == 0 and prev_alter == 0:
                            elem.remove(acc_el)
                    measure_alters[(step, octave)] = alter_val

    return ET.tostring(root, encoding="unicode")


def convert_pedal_text_to_brackets_musicxml(xml_str: str) -> str:
    """Convert floating Ped. / * <words> directions into clean <pedal line="yes"/> brackets."""
    cleaned = re.sub(
        r"<direction[^>]*>\s*<direction-type>\s*<words[^>]*>\s*Ped\.\s*</words>\s*</direction-type>(.*?)</direction>",
        r'<direction placement="below"><direction-type><pedal line="yes" type="start" /></direction-type>\1</direction>',
        xml_str,
        flags=re.DOTALL,
    )
    cleaned = re.sub(
        r"<direction[^>]*>\s*<direction-type>\s*<words[^>]*>\s*\*\s*</words>\s*</direction-type>(.*?)</direction>",
        r'<direction placement="below"><direction-type><pedal line="yes" type="stop" /></direction-type>\1</direction>',
        cleaned,
        flags=re.DOTALL,
    )
    return cleaned


def _sanitize_musicxml_text(xml_str: str) -> str:
    """Replace Unicode music symbols with ASCII, fix tempo marks, pedal brackets, naturals & labels."""
    replacements = {
        "♭": "b",
        "♯": "#",
        "ø": "m7b5",
        "°": "dim",
        "Δ": "maj7",
        "−": "m",
        "／": "/",
        "♮": "",
        "\u266d": "b",
        "\u266f": "#",
        "\u266e": "",
    }
    cleaned = xml_str
    for src_char, dst_char in replacements.items():
        cleaned = cleaned.replace(src_char, dst_char)

    # Strip use-symbols="yes" on <kind> so Verovio renders ASCII chord text instead of SMuFL boxes
    cleaned = cleaned.replace('use-symbols="yes"', 'use-symbols="no"')

    # Convert floating Ped. / * text expressions into clean horizontal pedal line brackets
    cleaned = convert_pedal_text_to_brackets_musicxml(cleaned)

    # Strip redundant <accidental>natural</accidental> tags already diatonic to the active key
    try:
        cleaned = strip_redundant_naturals_musicxml(cleaned)
    except Exception as exc:
        logger.warning("Skipping redundant-natural stripping due to XML error (%s).", exc)

    # Strip duplicate <direction>Tempo ... BPM</direction> or <metronome> blocks
    cleaned = re.sub(
        r"<metronome[^>]*>.*?<per-minute>(\d+(?:\.\d+)?)</per-minute>.*?</metronome>",
        r'<words default-y="52" font-family="Helvetica" font-size="10">Tempo \1 BPM</words>',
        cleaned,
        flags=re.DOTALL,
    )
    # Keep only the first Tempo ... BPM direction in the XML
    tempo_seen = False

    def _dedup_tempo(match: re.Match[str]) -> str:
        nonlocal tempo_seen
        if tempo_seen:
            return ""
        tempo_seen = True
        return match.group(0)

    cleaned = re.sub(
        r"<direction[^>]*>\s*<direction-type>\s*<words[^>]*>Tempo \d+(?:\.\d+)? BPM</words>\s*</direction-type>.*?</direction>",
        _dedup_tempo,
        cleaned,
        flags=re.DOTALL,
    )
    # Remove duplicate Piano (RH) / Piano (LH) part-name labels
    cleaned = re.sub(r"<part-name>Piano(?:\s*\([RL]H\))?</part-name>", "<part-name />", cleaned)
    cleaned = re.sub(r"<part-abbreviation>[^<]*</part-abbreviation>", "<part-abbreviation />", cleaned)
    return cleaned


def _sanitize_mxl_archive_xml(mxl_path: Path) -> None:
    """Apply MusicXML sanitization (pedal brackets, redundant naturals) inside an exported .mxl."""
    import zipfile

    tmp_path = mxl_path.with_suffix(".mxl.tmp")
    with zipfile.ZipFile(str(mxl_path), "r") as zin, zipfile.ZipFile(str(tmp_path), "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith((".xml", ".musicxml")) and "META-INF" not in item.filename:
                sanitized = _sanitize_musicxml_text(data.decode("utf-8"))
                data = sanitized.encode("utf-8")
            zout.writestr(item, data)
    tmp_path.replace(mxl_path)


def score_to_musicxml_string(score: stream.Score, title_fallback: str | None = None) -> str:
    """Serialize a music21 Score into a sanitized UTF-8 MusicXML string."""
    export_copy = copy.deepcopy(score)
    if export_copy.metadata is None:
        export_copy.metadata = metadata.Metadata()
    export_copy.metadata.title = sanitize_score_title(export_copy.metadata.title, fallback=title_fallback or "Piano Transcription")

    exporter = musicxml.m21ToXml.GeneralObjectExporter(export_copy)
    xml_bytes = exporter.parse()
    return _sanitize_musicxml_text(xml_bytes.decode("utf-8"))


def render_svgs_with_verovio(
    score: stream.Score,
    output_dir: Path,
    stem_name: str,
) -> list[Path]:
    """Render each page of the score to SVG using Verovio with standard text fonts."""
    import verovio

    xml_str = score_to_musicxml_string(score, title_fallback=stem_name)
    toolkit = verovio.toolkit()
    toolkit.setOptions(
        {
            "adjustPageHeight": True,
            "breaks": "auto",
            "scale": 40,
            "font": "Leipzig",
        }
    )
    toolkit.loadData(xml_str)
    page_count = toolkit.getPageCount()
    svg_paths: list[Path] = []
    for page_num in range(1, page_count + 1):
        svg_content = toolkit.renderToSVG(page_num)
        # Ensure SVG uses standard sans-serif font and plain ASCII dashes in page footers
        svg_content = svg_content.replace('font-family="Times"', 'font-family="Helvetica"')
        svg_content = svg_content.replace("\u2013", "-").replace("\u2014", "-").replace("â€“", "-")
        svg_path = output_dir / (f"{stem_name}.svg" if page_count == 1 else f"{stem_name}_page_{page_num}.svg")
        svg_path.write_text(svg_content, encoding="utf-8")
        svg_paths.append(svg_path)
    return svg_paths


def _export_pdf_via_lilypond(score: stream.Score, pdf_path: Path) -> bool:
    if shutil.which("lilypond") is None:
        return False
    try:
        score.write("lily.pdf", fp=str(pdf_path))
        return pdf_path.exists() and pdf_path.stat().st_size > 0
    except Exception as exc:
        logger.warning("LilyPond PDF export failed (%s).", exc)
        return False


def _export_pdf_via_musescore(mxl_path: Path, pdf_path: Path) -> bool:
    candidates: list[str] = []
    for binary in ("mscore", "MuseScore4", "MuseScore3"):
        exe = shutil.which(binary)
        if exe:
            candidates.append(exe)
    for win_path in (
        r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe",
        r"C:\Program Files\MuseScore 3\bin\MuseScore3.exe",
    ):
        if Path(win_path).is_file():
            candidates.append(win_path)

    for exe in candidates:
        try:
            subprocess.run(
                [exe, "-o", str(pdf_path), str(mxl_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if pdf_path.exists() and pdf_path.stat().st_size > 0:
                return True
        except Exception as exc:
            logger.warning("MuseScore PDF export failed (%s).", exc)
    return False


def _find_headless_browser() -> str | None:
    for binary in ("msedge", "chrome", "google-chrome", "chromium"):
        exe = shutil.which(binary)
        if exe:
            return exe
    for win_path in (
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ):
        if Path(win_path).is_file():
            return win_path
    return None


def _export_pdf_via_verovio_browser(svg_paths: list[Path], pdf_path: Path) -> bool:
    import tempfile

    browser_exe = _find_headless_browser()
    if not svg_paths or browser_exe is None:
        return False

    tmp_html = pdf_path.with_suffix(".tmp_render.html")
    tmp_profile = Path(tempfile.mkdtemp(prefix="piano_edge_"))
    try:
        svg_blocks = [svg_p.read_text(encoding="utf-8") for svg_p in svg_paths]
        html = (
            '<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
            "@page { size: A4; margin: 10mm; } body { margin: 0; background: #ffffff; } "
            ".page { page-break-after: always; display: flex; justify-content: center; } "
            ".page:last-child { page-break-after: auto; } svg { width: 100%; height: auto; }"
            "</style></head><body>"
            + "".join(f'<div class="page">{svg}</div>' for svg in svg_blocks)
            + "</body></html>"
        )
        tmp_html.write_text(html, encoding="utf-8")
        proc = subprocess.run(
            [
                browser_exe,
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--user-data-dir={tmp_profile}",
                f"--print-to-pdf={pdf_path.resolve()}",
                tmp_html.resolve().as_uri(),
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode != 0 or not (pdf_path.exists() and pdf_path.stat().st_size > 0):
            logger.warning(
                "Verovio+Browser PDF export failed (rc=%s, stderr=%s).",
                proc.returncode,
                (proc.stderr or "").strip()[:400],
            )
            return False
        return True
    except Exception as exc:
        logger.warning("Verovio+Browser PDF export failed (%s).", exc)
        return False
    finally:
        tmp_html.unlink(missing_ok=True)
        shutil.rmtree(tmp_profile, ignore_errors=True)


def _export_pdf_via_verovio_cairosvg(svg_paths: list[Path], pdf_path: Path) -> bool:
    if not svg_paths:
        return False
    try:
        import cairosvg
        import pymupdf

        merged = pymupdf.open()
        for svg_path in svg_paths:
            page_bytes = cairosvg.svg2pdf(url=str(svg_path))
            page_doc = pymupdf.open("pdf", page_bytes)
            merged.insert_pdf(page_doc)
            page_doc.close()
        if merged.page_count > 0:
            merged.save(str(pdf_path))
            merged.close()
            return pdf_path.exists() and pdf_path.stat().st_size > 0
        merged.close()
        return False
    except Exception as exc:
        logger.warning("Verovio+cairosvg PDF export failed (%s).", exc)
        return False


def _write_clean_midi_from_score(score: stream.Score, mid_path: Path) -> None:
    """Export MIDI from a music21 Score after stripping ChordSymbol block-chord tracks."""
    from music21 import bar, repeat, spanner

    midi_score = copy.deepcopy(score)
    for cs in list(midi_score.recurse().getElementsByClass(harmony.ChordSymbol)):
        if cs.activeSite is not None:
            cs.activeSite.remove(cs)
    try:
        midi_score.write("midi", fp=str(mid_path))
    except Exception as exc:
        logger.warning("MIDI repeat expansion failed (%s); writing unexpanded MIDI.", exc)
        for elem in list(midi_score.recurse().getElementsByClass((repeat.RepeatExpression, spanner.RepeatBracket))):
            if elem.activeSite is not None:
                elem.activeSite.remove(elem)
        for m in midi_score.recurse().getElementsByClass(stream.Measure):
            if isinstance(m.leftBarline, bar.Repeat):
                m.leftBarline = None
            if isinstance(m.rightBarline, bar.Repeat):
                m.rightBarline = None
        midi_score.write("midi", fp=str(mid_path))


def _write_neural_midi(
    raw_midi_notes: list[RawNoteEvent],
    pedal_events: list[PedalEvent] | None,
    tempo_bpm: float,
    mid_path: Path,
) -> None:
    """Write faithful MIDI directly from de-cluttered neural notes + CC64 sustain pedal events."""
    import pretty_midi

    pm = raw_notes_to_pretty_midi(raw_midi_notes, tempo_bpm=tempo_bpm)
    if pm.instruments and pedal_events:
        for pe in pedal_events:
            pm.instruments[0].control_changes.append(
                pretty_midi.ControlChange(64, int(pe.value), float(max(0.0, pe.start_seconds)))
            )
            pm.instruments[0].control_changes.append(
                pretty_midi.ControlChange(64, 0, float(max(0.0, pe.end_seconds)))
            )
        pm.instruments[0].control_changes.sort(key=lambda c: c.time)
    pm.write(str(mid_path))


def verify_mxl_octave_shifts(mxl_path: Path) -> tuple[int, int]:
    """Verify matched <octave-shift> start/stop XML elements inside an exported .mxl archive."""
    import xml.etree.ElementTree as ET
    import zipfile

    starts = 0
    stops = 0
    with zipfile.ZipFile(str(mxl_path), "r") as zf:
        xml_names = [n for n in zf.namelist() if n.endswith((".xml", ".musicxml")) and "META-INF" not in n]
        for xml_name in xml_names:
            root = ET.fromstring(zf.read(xml_name))
            for elem in root.iter():
                tag = elem.tag.split("}")[-1]
                if tag == "octave-shift":
                    shift_type = elem.attrib.get("type", "")
                    if shift_type in ("up", "down"):
                        starts += 1
                    elif shift_type == "stop":
                        stops += 1
    return starts, stops


def write_grand_staff_midi_from_ir(ir: "PianoScoreIR", out_path: Path) -> Path:
    """Write an editable 2-track pre-split RH/LH MIDI directly from PianoScoreIR (FR-9.2)."""
    import pretty_midi

    bpm = ir.tempo_map[0].bpm if ir.tempo_map else 120.0
    sec_per_q = 60.0 / max(30.0, float(bpm))
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)

    rh_inst = pretty_midi.Instrument(program=0, name="RightHand")
    lh_inst = pretty_midi.Instrument(program=0, name="LeftHand")

    def _add_voice_notes(target_inst: pretty_midi.Instrument, notes_with_abs: list[tuple[int, float, float, int]]) -> None:
        # Deduplicate/prevent overlapping same-pitch notes for clean MuseScore/DAW import
        by_pitch: dict[int, list[tuple[float, float, int]]] = {}
        for pitch, start_s, end_s, vel in notes_with_abs:
            if end_s <= start_s:
                continue
            by_pitch.setdefault(pitch, []).append((start_s, end_s, vel))
        for pitch, segs in by_pitch.items():
            segs.sort(key=lambda x: x[0])
            cleaned: list[tuple[float, float, int]] = []
            for s, e, v in segs:
                if cleaned and s < cleaned[-1][1]:
                    prev_s, _, prev_v = cleaned[-1]
                    if s > prev_s + 0.01:
                        cleaned[-1] = (prev_s, s, prev_v)
                    else:
                        continue
                cleaned.append((s, e, v))
            for s, e, v in cleaned:
                target_inst.notes.append(
                    pretty_midi.Note(
                        velocity=max(1, min(127, int(v))),
                        pitch=max(21, min(108, int(pitch))),
                        start=float(max(0.0, s)),
                        end=float(e),
                    )
                )

    rh_raw: list[tuple[int, float, float, int]] = []
    lh_raw: list[tuple[int, float, float, int]] = []
    for m_ir in ir.measures:
        for v in m_ir.rh_voices:
            for n in v:
                if n.tie_type in ("continue", "stop"):
                    continue
                s = (m_ir.start_q + n.onset_q) * sec_per_q
                e = s + n.duration_q * sec_per_q
                rh_raw.append((n.midi_pitch, s, e, n.velocity))
        for v in m_ir.lh_voices:
            for n in v:
                if n.tie_type in ("continue", "stop"):
                    continue
                s = (m_ir.start_q + n.onset_q) * sec_per_q
                e = s + n.duration_q * sec_per_q
                lh_raw.append((n.midi_pitch, s, e, n.velocity))

    _add_voice_notes(rh_inst, rh_raw)
    _add_voice_notes(lh_inst, lh_raw)

    # Attach CC64 sustain pedal spans to LeftHand track
    for ps in ir.pedal_spans:
        lh_inst.control_changes.append(pretty_midi.ControlChange(64, int(ps.value), float(max(0.0, ps.start_q * sec_per_q))))
        lh_inst.control_changes.append(pretty_midi.ControlChange(64, 0, float(max(0.0, ps.end_q * sec_per_q))))
    lh_inst.control_changes.sort(key=lambda c: c.time)

    pm.instruments.append(rh_inst)
    pm.instruments.append(lh_inst)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(out_file))
    return out_file


def export_score(
    score: stream.Score,
    output_dir: Path,
    stem_name: str,
    formats: tuple[str, ...] = ("mxl", "mid", "pdf"),
    raw_midi_notes: list[RawNoteEvent] | None = None,
    pedal_events: list[PedalEvent] | None = None,
    tempo_bpm: float = 120.0,
    display_title: str | None = None,
    output_stem_max_length: int = 64,
) -> ExportResult:
    """Export a finalized Grand Staff Score to .mxl, .mid, and .pdf (cleaning temp SVGs/JPGs)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    normalized_formats = {fmt.strip().lower().lstrip(".") for fmt in formats}
    clean_stem = sanitize_output_filename(stem_name, max_length=output_stem_max_length)
    versioned_stem = next_versioned_stem(out_dir, clean_stem)
    result = ExportResult()

    # Preserve full display_title separately from the truncated Windows-safe output_stem
    export_ready = copy.deepcopy(score)
    if export_ready.metadata is None:
        export_ready.metadata = metadata.Metadata()
    resolved_title = display_title if display_title is not None else (export_ready.metadata.title or stem_name)
    export_ready.metadata.title = sanitize_score_title(resolved_title, fallback=clean_stem)
    for p in export_ready.parts:
        if (p.partName or "").strip() in ("Piano (RH)", "Piano (LH)"):
            p.partName = ""
            p.partAbbreviation = ""

    if "mxl" in normalized_formats or "pdf" in normalized_formats:
        mxl_path = out_dir / f"{versioned_stem}.mxl"
        export_ready.write("mxl", fp=str(mxl_path))
        _sanitize_mxl_archive_xml(mxl_path)
        ox_starts, ox_stops = verify_mxl_octave_shifts(mxl_path)
        if ox_starts != ox_stops:
            logger.warning("Mismatched <octave-shift> tags in %s: starts=%d stops=%d", mxl_path.name, ox_starts, ox_stops)
        if "mxl" in normalized_formats:
            result.mxl_path = mxl_path

    if "mid" in normalized_formats or "midi" in normalized_formats:
        mid_path = out_dir / f"{versioned_stem}.mid"
        if raw_midi_notes is not None:
            _write_neural_midi(raw_midi_notes, pedal_events, tempo_bpm, mid_path)
        else:
            _write_clean_midi_from_score(export_ready, mid_path)
        result.mid_path = mid_path

    svg_paths: list[Path] = []
    if "svg" in normalized_formats or "pdf" in normalized_formats:
        try:
            svg_paths = render_svgs_with_verovio(export_ready, out_dir, versioned_stem)
            if "svg" in normalized_formats:
                result.svg_paths = svg_paths
        except Exception as exc:
            logger.warning("Verovio SVG rendering failed (%s).", exc)

    if "pdf" in normalized_formats:
        pdf_path = out_dir / f"{versioned_stem}.pdf"
        if result.mxl_path is not None and _export_pdf_via_musescore(result.mxl_path, pdf_path):
            result.pdf_path = pdf_path
            result.pdf_backend = "musescore"
        elif _export_pdf_via_lilypond(export_ready, pdf_path):
            result.pdf_path = pdf_path
            result.pdf_backend = "lilypond"
        elif _export_pdf_via_verovio_browser(svg_paths, pdf_path):
            result.pdf_path = pdf_path
            result.pdf_backend = "verovio_browser"
        elif _export_pdf_via_verovio_cairosvg(svg_paths, pdf_path):
            result.pdf_path = pdf_path
            result.pdf_backend = "verovio_cairosvg"
        else:
            raise RuntimeError(
                "All PDF export backends (musescore, lilypond, verovio+browser, verovio+cairosvg) failed."
            )

        measure_count = len(list(export_ready.parts[0].getElementsByClass(stream.Measure))) if export_ready.parts else 0
        min_pct = 3.0 if measure_count >= 8 else 0.3
        verify_pdf_not_blank(pdf_path, min_non_white_percent=min_pct)

        # Clean up temporary SVGs, PNGs, JPGs, and HTML files when not explicitly requested
        if "svg" not in normalized_formats:
            for temp_svg in svg_paths:
                temp_svg.unlink(missing_ok=True)
            for stale_svg in out_dir.glob("*.svg"):
                stale_svg.unlink(missing_ok=True)
        for ext in ("*.png", "*.jpg", "*.html"):
            for stale_file in out_dir.glob(ext):
                stale_file.unlink(missing_ok=True)

    return result
