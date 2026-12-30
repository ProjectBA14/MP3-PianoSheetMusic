"""YouTube single-track audio fetcher using yt-dlp (ID-only cache, ignores playlists)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlparse

YOUTUBE_HOSTS: frozenset[str] = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "www.youtu.be",
    }
)

WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def is_youtube_url(raw_input: str) -> bool:
    """Return True if the input string looks like a YouTube video URL."""
    text = raw_input.strip()
    if not text.lower().startswith(("http://", "https://")):
        return False
    parsed = urlparse(text)
    return parsed.netloc.lower() in YOUTUBE_HOSTS


def extract_youtube_video_id(url: str) -> str:
    """Extract the single video ID from any YouTube watch, share, shorts, or radio URL."""
    text = url.strip()
    if not is_youtube_url(text):
        raise ValueError(f"Not a valid YouTube URL: '{url}'")

    parsed = urlparse(text)
    host = parsed.netloc.lower()
    if host.endswith("youtu.be"):
        video_id = parsed.path.strip("/").split("/")[0]
    elif parsed.path.startswith("/shorts/"):
        video_id = parsed.path.split("/shorts/", 1)[1].split("/")[0]
    else:
        query_params = parse_qs(parsed.query)
        video_id = query_params.get("v", [""])[0]

    if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{6,20}", video_id):
        raise ValueError(f"Could not extract a valid YouTube video ID from: '{url}'")
    return video_id


def sanitize_output_stem(raw_name: str, max_length: int = 64) -> str:
    """Sanitize an output filename stem to strict Windows-safe ASCII [A-Za-z0-9_-]."""
    cleaned = raw_name.replace("／", "-").replace("/", "-").replace(" ", "_")
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", cleaned)
    cleaned = re.sub(r"[_-]{2,}", "_", cleaned).strip("_-")
    if not cleaned:
        cleaned = "untitled"
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip("_-") or "untitled"
    if cleaned.upper() in WINDOWS_RESERVED_NAMES:
        cleaned = f"{cleaned}_track"
    return cleaned


def load_youtube_metadata(video_id: str, cache_dir: Path = Path("cache/youtube")) -> dict[str, object] | None:
    """Load metadata sidecar JSON for a cached YouTube video ID, if present."""
    meta_path = Path(cache_dir) / f"{video_id}.meta.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return None


def download_youtube_audio(
    url: str,
    cache_dir: Path = Path("cache/youtube"),
    progress_callback: Callable[[str], None] | None = None,
    timeout_sec: int = 180,
) -> Path:
    """Download a single YouTube video's audio as cache_dir/<video_id>.mp3 with sidecar metadata."""
    video_id = extract_youtube_video_id(url)
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_mp3 = out_dir / f"{video_id}.mp3"
    meta_path = out_dir / f"{video_id}.meta.json"

    # Prefer strict ID-only cache path (FR-1.4)
    if target_mp3.is_file() and target_mp3.stat().st_size > 10_000:
        if progress_callback:
            progress_callback(f"[YouTube] Using cached audio: {target_mp3.name}")
        return target_mp3

    # Also recognize legacy *__<video_id>.mp3 cache files if present
    legacy = list(out_dir.glob(f"*__{video_id}.mp3"))
    if legacy and legacy[0].stat().st_size > 10_000:
        if progress_callback:
            progress_callback(f"[YouTube] Using cached legacy audio: {legacy[0].name}")
        return legacy[0]

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed. Run: pip install -U --pre \"yt-dlp[default]\"") from exc

    if progress_callback:
        progress_callback(f"[YouTube] Fetching audio metadata for {video_id} ...")

    meta_opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "socket_timeout": min(30, timeout_sec)}
    with yt_dlp.YoutubeDL(meta_opts) as ydl:
        info = ydl.extract_info(canonical_url, download=False)
    title = str(info.get("title") or video_id)
    meta_payload = {
        "video_id": video_id,
        "title": title,
        "safe_stem": sanitize_output_stem(title),
        "uploader": str(info.get("uploader") or ""),
        "duration": float(info.get("duration") or 0.0),
        "url": canonical_url,
    }

    if progress_callback:
        progress_callback(f"[YouTube] Downloading '{title}' (single video, playlist ignored)...")

    client_attempts: list[dict[str, object]] = [
        {"youtube": {"player_client": ["android"]}},
        {"youtube": {"player_client": ["ios"]}},
        {"youtube": {"player_client": ["tv"]}},
        {},
    ]
    last_error: Exception | None = None
    for extractor_args in client_attempts:
        dl_opts = {
            "format": "bestaudio/best",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "socket_timeout": min(30, timeout_sec),
            "outtmpl": str(out_dir / f"{video_id}.%(ext)s"),
            "extractor_args": extractor_args,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "192",
                }
            ],
        }
        try:
            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                ydl.download([canonical_url])
            if target_mp3.is_file() and target_mp3.stat().st_size > 0:
                last_error = None
                break
        except Exception as exc:
            last_error = exc
            if progress_callback:
                progress_callback(f"[YouTube] Retrying with alternate client after: {exc}")

    if not target_mp3.is_file() or target_mp3.stat().st_size == 0:
        err_text = str(last_error or "")
        if "DRM" in err_text.upper():
            raise RuntimeError(
                f"This YouTube video ({video_id}) is DRM-protected and cannot be downloaded. "
                "Please provide a local .mp3/.wav file or a non-DRM YouTube link."
            )
        raise RuntimeError(f"YouTube audio download failed for {canonical_url}: {last_error}")

    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    if progress_callback:
        progress_callback(f"[YouTube] Saved MP3: {target_mp3.name}")
    return target_mp3
