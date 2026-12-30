"""Native Tkinter desktop GUI for the MP3/YouTube-to-Piano Sheet Music Converter."""

from __future__ import annotations

import contextlib
import io
import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from src.audio.youtube_fetcher import download_youtube_audio, is_youtube_url
from src.cli import convert_audio_to_sheet_music
from src.config import AudioInputMode, ConverterConfig, SimplificationLevel


class _QueueLogWriter(io.TextIOBase):
    """Redirect print output into a thread-safe Tkinter queue."""

    def __init__(self, log_queue: queue.Queue[str]) -> None:
        self._queue = log_queue

    def write(self, text: str) -> int:
        if text:
            self._queue.put(text)
        return len(text)

    def flush(self) -> None:
        pass


class CancelledError(RuntimeError):
    """Raised when the user cooperatively cancels an in-flight conversion."""


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Conversion cancelled by user.")


class PianoConverterGUI:
    """Simple, responsive desktop GUI supporting local audio files and YouTube URLs."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("MP3 / YouTube to Piano Sheet Music Converter")
        self.root.geometry("760x640")
        self.root.minsize(680, 540)

        self._log_queue: queue.Queue[str] = queue.Queue()
        self._cancel_event = threading.Event()
        self._last_pdf_path: Path | None = None
        self._last_output_dir: Path | None = None
        self._is_running = False

        self.source_var = tk.StringVar()
        self.output_dir_var = tk.StringVar(value=str(Path("output").resolve()))
        self.mode_var = tk.StringVar(value="auto")
        self.simplify_var = tk.StringVar(value="original")
        self.human_playable_var = tk.BooleanVar(value=True)
        self.transpose_var = tk.IntVar(value=0)
        self.target_key_var = tk.StringVar()
        self.repeats_var = tk.BooleanVar(value=True)
        self.retranscribe_var = tk.BooleanVar(value=False)
        self.export_stems_var = tk.BooleanVar(value=False)
        self.diagnostics_var = tk.BooleanVar(value=False)
        self.show_chords_var = tk.BooleanVar(value=True)

        self._build_layout()
        self._poll_log_queue()

    def _build_layout(self) -> None:
        main = ttk.Frame(self.root, padding=14)
        main.pack(fill=tk.BOTH, expand=True)

        header = ttk.Label(
            main,
            text="MP3 / YouTube → Piano Sheet Music Converter",
            font=("Segoe UI", 14, "bold"),
        )
        header.pack(anchor=tk.W, pady=(0, 8))

        # Source section
        src_frame = ttk.LabelFrame(main, text="Input (Local Audio File or YouTube URL)", padding=10)
        src_frame.pack(fill=tk.X, pady=(0, 8))

        src_row = ttk.Frame(src_frame)
        src_row.pack(fill=tk.X)
        ttk.Entry(src_row, textvariable=self.source_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        ttk.Button(src_row, text="Browse File...", command=self._browse_audio).pack(side=tk.LEFT)
        ttk.Label(
            src_frame,
            text="Supports .mp3 / .wav files or YouTube links (radio/playlist parameters like &list=RD... are ignored automatically).",
            foreground="#555555",
            font=("Segoe UI", 8),
        ).pack(anchor=tk.W, pady=(4, 0))

        # Output section
        out_frame = ttk.LabelFrame(main, text="Output Folder (.pdf, .mxl, .mid)", padding=10)
        out_frame.pack(fill=tk.X, pady=(0, 8))

        out_row = ttk.Frame(out_frame)
        out_row.pack(fill=tk.X)
        ttk.Entry(out_row, textvariable=self.output_dir_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        ttk.Button(out_row, text="Browse...", command=self._browse_output).pack(side=tk.LEFT)

        # Options section
        opt_frame = ttk.LabelFrame(main, text="Conversion & Playability Options", padding=10)
        opt_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Checkbutton(
            opt_frame,
            text="Human-Playable Guarantee (<= 1 octave hand span, <= 3 notes/hand, smooth impossible leaps)",
            variable=self.human_playable_var,
        ).grid(row=0, column=0, columnspan=4, sticky=tk.W, pady=(0, 8))

        ttk.Label(opt_frame, text="Audio Mode:").grid(row=1, column=0, sticky=tk.W, padx=(0, 6))
        ttk.Combobox(
            opt_frame,
            textvariable=self.mode_var,
            values=("auto", "solo_piano", "full_mix"),
            state="readonly",
            width=14,
        ).grid(row=1, column=1, sticky=tk.W, padx=(0, 20))

        ttk.Label(opt_frame, text="Difficulty:").grid(row=1, column=2, sticky=tk.W, padx=(0, 6))
        ttk.Combobox(
            opt_frame,
            textvariable=self.simplify_var,
            values=("original", "intermediate", "beginner"),
            state="readonly",
            width=14,
        ).grid(row=1, column=3, sticky=tk.W)

        ttk.Label(opt_frame, text="Transpose (semitones):").grid(row=2, column=0, sticky=tk.W, padx=(0, 6), pady=(8, 0))
        ttk.Spinbox(opt_frame, from_=-12, to=12, textvariable=self.transpose_var, width=12).grid(
            row=2, column=1, sticky=tk.W, pady=(8, 0)
        )

        ttk.Label(opt_frame, text="Target Key (optional):").grid(row=2, column=2, sticky=tk.W, padx=(0, 6), pady=(8, 0))
        ttk.Entry(opt_frame, textvariable=self.target_key_var, width=16).grid(
            row=2, column=3, sticky=tk.W, pady=(8, 0)
        )

        ttk.Checkbutton(opt_frame, text="Compress Repeats (|: :|)", variable=self.repeats_var).grid(
            row=3, column=0, columnspan=2, sticky=tk.W, pady=(8, 0)
        )
        ttk.Checkbutton(opt_frame, text="Retranscribe (bypass cache)", variable=self.retranscribe_var).grid(
            row=3, column=2, columnspan=2, sticky=tk.W, pady=(8, 0)
        )
        ttk.Checkbutton(opt_frame, text="Export Stems (stems/*.mid)", variable=self.export_stems_var).grid(
            row=4, column=0, columnspan=2, sticky=tk.W, pady=(8, 0)
        )
        ttk.Checkbutton(opt_frame, text="Generate Diagnostics Report (HTML/PNG)", variable=self.diagnostics_var).grid(
            row=4, column=2, columnspan=2, sticky=tk.W, pady=(8, 0)
        )
        ttk.Checkbutton(opt_frame, text="Show Chord Symbols", variable=self.show_chords_var).grid(
            row=5, column=0, columnspan=2, sticky=tk.W, pady=(8, 0)
        )

        # Action buttons
        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X, pady=(4, 8))

        self.convert_btn = ttk.Button(btn_frame, text="Convert to Sheet Music", command=self._start_conversion)
        self.convert_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.cancel_btn = ttk.Button(btn_frame, text="Cancel", command=self._request_cancel, state=tk.DISABLED)
        self.cancel_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.open_pdf_btn = ttk.Button(btn_frame, text="Open PDF", command=self._open_pdf, state=tk.DISABLED)
        self.open_pdf_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.open_dir_btn = ttk.Button(btn_frame, text="Open Output Folder", command=self._open_output_dir)
        self.open_dir_btn.pack(side=tk.LEFT)

        # Progress bar
        self.progress = ttk.Progressbar(main, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=(0, 8))

        # Status log
        log_frame = ttk.LabelFrame(main, text="Progress Log", padding=6)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log_box = scrolledtext.ScrolledText(log_frame, height=10, state=tk.DISABLED, font=("Consolas", 9))
        self.log_box.pack(fill=tk.BOTH, expand=True)

    def _browse_audio(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio Files", "*.mp3 *.wav *.flac *.ogg *.m4a"), ("All Files", "*.*")],
        )
        if selected:
            self.source_var.set(selected)

    def _browse_output(self) -> None:
        selected = filedialog.askdirectory(title="Select Output Folder")
        if selected:
            self.output_dir_var.set(selected)

    def _append_log(self, message: str) -> None:
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, message)
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _poll_log_queue(self) -> None:
        while True:
            try:
                msg = self._log_queue.get_nowait()
                self._append_log(msg)
            except queue.Empty:
                break
        self.root.after(100, self._poll_log_queue)

    def _start_conversion(self) -> None:
        if self._is_running:
            return
        raw_source = self.source_var.get().strip()
        if not raw_source:
            messagebox.showwarning("Missing Input", "Please select an audio file or paste a YouTube URL.")
            return

        out_dir = Path(self.output_dir_var.get().strip() or "output")
        self._cancel_event.clear()
        self._is_running = True
        self.convert_btn.configure(state=tk.DISABLED)
        self.cancel_btn.configure(state=tk.NORMAL)
        self.open_pdf_btn.configure(state=tk.DISABLED)
        self.progress.start(12)
        self._append_log(f"\n--- Starting conversion: {raw_source} ---\n")

        thread = threading.Thread(target=self._run_worker, args=(raw_source, out_dir), daemon=True)
        thread.start()

    def _request_cancel(self) -> None:
        if self._is_running:
            self._cancel_event.set()
            self.cancel_btn.configure(state=tk.DISABLED)
            self._append_log("[GUI] Cancellation requested; stopping at next stage boundary...\n")

    def _run_worker(self, raw_source: str, out_dir: Path) -> None:
        writer = _QueueLogWriter(self._log_queue)
        try:
            with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                _check_cancelled(self._cancel_event)
                if is_youtube_url(raw_source):
                    audio_path = download_youtube_audio(raw_source, progress_callback=lambda m: print(m))
                else:
                    audio_path = Path(raw_source)
                _check_cancelled(self._cancel_event)

                target_key = self.target_key_var.get().strip() or None
                mode_val: AudioInputMode = self.mode_var.get()  # type: ignore[assignment]
                simplify_val: SimplificationLevel = self.simplify_var.get()  # type: ignore[assignment]
                cfg = ConverterConfig(
                    audio_mode=mode_val,
                    retranscribe=self.retranscribe_var.get(),
                    transpose_semitones=int(self.transpose_var.get()),
                    target_key_signature=target_key,
                    simplification_level=simplify_val,
                    human_playable=self.human_playable_var.get(),
                    export_stems=self.export_stems_var.get(),
                    export_diagnostics=self.diagnostics_var.get(),
                    show_chords=self.show_chords_var.get(),
                    export_formats=("mxl", "mid", "pdf"),
                )
                result = convert_audio_to_sheet_music(
                    audio_path=audio_path,
                    output_dir=out_dir,
                    config=cfg,
                    compress_repeats_enabled=self.repeats_var.get(),
                    cancel_event=self._cancel_event,
                )
                print(f"\nDone! Backend: {result.backend_used}")
                if result.export_result.pdf_path:
                    print(f"  PDF: {result.export_result.pdf_path}")
                if result.export_result.mxl_path:
                    print(f"  MXL: {result.export_result.mxl_path}")
                if result.export_result.mid_path:
                    print(f"  MID: {result.export_result.mid_path}")

            self._last_pdf_path = result.export_result.pdf_path
            self._last_output_dir = out_dir
            self.root.after(0, lambda: self._on_finished(success=True, error_msg=None))
        except CancelledError as exc:
            self._log_queue.put(f"\n[CANCELLED] {exc}\n")
            self.root.after(0, lambda: self._on_finished(success=False, error_msg=str(exc)))
        except Exception as exc:
            self._log_queue.put(f"\n[ERROR] {exc}\n")
            self.root.after(0, lambda: self._on_finished(success=False, error_msg=str(exc)))

    def _on_finished(self, success: bool, error_msg: str | None) -> None:
        self._is_running = False
        self.progress.stop()
        self.convert_btn.configure(state=tk.NORMAL)
        self.cancel_btn.configure(state=tk.DISABLED)
        if success:
            if self._last_pdf_path and self._last_pdf_path.exists():
                self.open_pdf_btn.configure(state=tk.NORMAL)
            messagebox.showinfo("Conversion Complete", "Sheet music (.pdf, .mxl, .mid) generated successfully!")
        elif error_msg and "cancelled" in error_msg.lower():
            messagebox.showinfo("Conversion Cancelled", error_msg)
        else:
            messagebox.showerror("Conversion Failed", error_msg or "Unknown error occurred.")

    def _open_pdf(self) -> None:
        if self._last_pdf_path and self._last_pdf_path.exists():
            os.startfile(str(self._last_pdf_path))

    def _open_output_dir(self) -> None:
        target = self._last_output_dir or Path(self.output_dir_var.get().strip() or "output")
        target.mkdir(parents=True, exist_ok=True)
        os.startfile(str(target))


PianoConverterApp = PianoConverterGUI


def main() -> None:
    root = tk.Tk()
    PianoConverterGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
