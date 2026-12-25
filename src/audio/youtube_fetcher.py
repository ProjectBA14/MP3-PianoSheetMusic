"""YouTube single-track audio fetcher using yt-dlp (ignores radio/playlist parameters)."""

from __future__ import annotations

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


def _sanitize_title_for_filename(title: str) -> str:
    cleaned = title.replace("／", "-").replace("/", "-").replace("_", " ")
    cleaned = "".join(ch for ch in cleaned if 32 <= ord(ch) < 127)
    cleaned = re.sub(r'[<>:"\\|?*]', "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-_")
    if len(cleaned) > 60:
        cleaned = cleaned[:60].rsplit(" ", 1)[0].strip(" .-_") or cleaned[:60]
    return cleaned or "youtube_audio"


def download_youtube_audio(
    url: str,
    cache_dir: Path = Path("cache/youtube"),
    progress_callback: Callable[[str], None] | None = None,
) -> Path:
    """Download a single YouTube video's audio as .mp3 into cache_dir, ignoring playlists/radio."""
    video_id = extract_youtube_video_id(url)
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reuse previously downloaded MP3 for this exact video ID
    existing = list(out_dir.glob(f"*__{video_id}.mp3"))
    if existing and existing[0].stat().st_size > 10_000:
        if progress_callback:
            progress_callback(f"[YouTube] Using cached audio: {existing[0].name}")
        return existing[0]

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed. Run: pip install yt-dlp") from exc

    if progress_callback:
        progress_callback(f"[YouTube] Fetching audio metadata for {video_id} ...")

    meta_opts = {"quiet": True, "no_warnings": True, "noplaylist": True}
    with yt_dlp.YoutubeDL(meta_opts) as ydl:
        info = ydl.extract_info(canonical_url, download=False)
    safe_title = _sanitize_title_for_filename(str(info.get("title") or video_id))
    target_stem = f"{safe_title}__{video_id}"
    target_mp3 = out_dir / f"{target_stem}.mp3"

    if progress_callback:
        progress_callback(f"[YouTube] Downloading '{safe_title}' (single video, playlist ignored)...")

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
            "outtmpl": str(out_dir / f"{target_stem}.%(ext)s"),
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

    if progress_callback:
        progress_callback(f"[YouTube] Saved MP3: {target_mp3.name}")
    return target_mp3
