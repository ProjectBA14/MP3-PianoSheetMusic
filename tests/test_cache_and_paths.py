"""Tests for v4.0 composite cache keys, YouTube ID-only paths, and filename sanitization."""

from __future__ import annotations

import pytest

from src.audio.youtube_fetcher import extract_youtube_video_id, sanitize_output_stem
from src.config import CACHE_SCHEMA_VERSION, ConverterConfig, compute_composite_cache_key


def test_composite_cache_key_changes_with_schema_backend_and_config() -> None:
    cfg_a = ConverterConfig(piano_backend="bytedance")
    cfg_b = ConverterConfig(piano_backend="transkun")

    k1 = compute_composite_cache_key("abc123", "bytedance", "solo_piano", cfg_a.config_fingerprint())
    k2 = compute_composite_cache_key("abc123", "bytedance", "solo_piano", cfg_a.config_fingerprint())
    k3 = compute_composite_cache_key("abc123", "transkun", "solo_piano", cfg_b.config_fingerprint())
    k4 = compute_composite_cache_key("abc123", "bytedance", "solo_piano", cfg_a.config_fingerprint(), schema_version="v3.0")
    k5 = compute_composite_cache_key("abc123", "bytedance", "full_mix", cfg_a.config_fingerprint())

    assert CACHE_SCHEMA_VERSION == "v4.0"
    assert len(k1) == 24
    assert k1 == k2
    assert len({k1, k3, k4, k5}) == 4


def test_sanitize_output_stem_blocks_unicode_and_windows_reserved_names() -> None:
    assert sanitize_output_stem("Grand Escape ／ RADWIMPS (Animenz)") == "Grand_Escape_RADWIMPS_Animenz"
    assert sanitize_output_stem("CON") == "CON_track"
    assert sanitize_output_stem("nul") == "nul_track"
    assert sanitize_output_stem("COM1") == "COM1_track"
    assert sanitize_output_stem("   ***   ") == "untitled"

    long_name = "A" * 120
    sanitized = sanitize_output_stem(long_name, max_length=64)
    assert len(sanitized) <= 64


def test_extract_youtube_video_id_strips_playlist_and_radio() -> None:
    url = "https://www.youtube.com/watch?v=SKSjqEH6dwM&list=RDSKSjqEH6dwM&start_radio=1"
    assert extract_youtube_video_id(url) == "SKSjqEH6dwM"
    assert extract_youtube_video_id("https://youtu.be/pspUzATYpEw?t=12") == "pspUzATYpEw"
    assert extract_youtube_video_id("https://www.youtube.com/shorts/xHlx3rx5Bew") == "xHlx3rx5Bew"
    with pytest.raises(ValueError):
        extract_youtube_video_id("https://example.com/not-youtube")
