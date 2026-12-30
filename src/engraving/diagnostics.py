"""Visual verification diagnostics HTML/PNG piano-roll reporter (SRS v4.0 FR-10)."""

from __future__ import annotations

import base64
import html
import io
import logging
from pathlib import Path

from src.symbolic.ir import PianoScoreIR

logger = logging.getLogger(__name__)


def _render_piano_roll_data_uri(ir: PianoScoreIR) -> str | None:
    """Render RH (blue), LH (green), CC64 pedal, and flagged bars to a base64 PNG data URI."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except ImportError as exc:
        logger.warning("matplotlib unavailable (%s); omitting PNG piano roll from diagnostics report.", exc)
        return None

    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=110)
    flagged_bars = {f.measure_index for f in ir.diagnostics}
    total_q = max(4.0, sum(m.duration_q for m in ir.measures))

    # Highlight flagged bars in amber
    for m_ir in ir.measures:
        if m_ir.index in flagged_bars:
            ax.axvspan(m_ir.start_q, m_ir.start_q + m_ir.duration_q, color="#ffecb3", alpha=0.55, zorder=0)
        for v in m_ir.rh_voices:
            for n in v:
                ax.add_patch(
                    Rectangle(
                        (m_ir.start_q + n.onset_q, n.midi_pitch - 0.4),
                        max(0.1, n.duration_q),
                        0.8,
                        facecolor="#1f77b4",
                        edgecolor="none",
                        alpha=0.85,
                        zorder=2,
                    )
                )
        for v in m_ir.lh_voices:
            for n in v:
                ax.add_patch(
                    Rectangle(
                        (m_ir.start_q + n.onset_q, n.midi_pitch - 0.4),
                        max(0.1, n.duration_q),
                        0.8,
                        facecolor="#2ca02c",
                        edgecolor="none",
                        alpha=0.85,
                        zorder=2,
                    )
                )

    # Shade CC64 pedal spans along bottom band
    for ps in ir.pedal_spans:
        ax.axvspan(ps.start_q, ps.end_q, ymin=0.0, ymax=0.06, color="#7f7f7f", alpha=0.45, zorder=1)

    ax.set_xlim(0.0, total_q)
    ax.set_ylim(21, 108)
    ax.set_xlabel("Musical Position (quarter notes)")
    ax.set_ylabel("MIDI Pitch")
    ax.set_title(f"{ir.title} — Piano Roll (RH blue, LH green, flagged bars amber)")
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def generate_diagnostics_report(
    ir: PianoScoreIR,
    output_dir: Path,
    stem_name: str,
    metadata: dict[str, object] | None = None,
) -> Path:
    """Write <output_dir>/diagnostics/<stem_name>_report.html with piano roll and flagged bars."""
    diag_dir = Path(output_dir) / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    report_path = diag_dir / f"{stem_name}_report.html"

    img_uri = _render_piano_roll_data_uri(ir)
    meta = metadata or {}
    meta_rows = "".join(
        f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>"
        for k, v in meta.items()
    )
    flag_rows = "".join(
        f"<tr><td>{f.measure_index + 1}</td><td>{html.escape(f.code)}</td>"
        f"<td>{f.midi_pitch if f.midi_pitch is not None else '-'}</td>"
        f"<td>{html.escape(f.message)}</td></tr>"
        for f in ir.diagnostics
    ) or "<tr><td colspan='4'>No flagged bars.</td></tr>"

    img_block = (
        f"<img src='{img_uri}' alt='Piano Roll' style='max-width:100%;border:1px solid #ddd;' />"
        if img_uri
        else "<p><em>Piano roll image unavailable (install matplotlib for embedded PNG).</em></p>"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Diagnostics — {html.escape(ir.title)}</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 24px; color: #222; }}
    table {{ border-collapse: collapse; margin: 12px 0; width: 100%; max-width: 900px; }}
    th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; }}
    th {{ background: #f4f4f4; }}
  </style>
</head>
<body>
  <h1>Diagnostics Report: {html.escape(ir.title)}</h1>
  <h2>Pipeline Summary</h2>
  <table>
    <tr><th>Measures</th><td>{len(ir.measures)}</td></tr>
    <tr><th>Pedal Spans</th><td>{len(ir.pedal_spans)}</td></tr>
    <tr><th>Ottava Spans</th><td>{len(ir.ottava_spans)}</td></tr>
    <tr><th>Pickup (quarters)</th><td>{ir.pickup_quarters}</td></tr>
    {meta_rows}
  </table>
  <h2>Piano Roll</h2>
  {img_block}
  <h2>Flagged Bars</h2>
  <table>
    <tr><th>Bar</th><th>Code</th><th>MIDI</th><th>Message</th></tr>
    {flag_rows}
  </table>
</body>
</html>
"""
    report_path.write_text(html_doc, encoding="utf-8")
    return report_path
