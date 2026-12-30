"""Tests for hardware-aware SeparatorBackend selection and scale-invariant stem gates."""

from __future__ import annotations

from src.audio.separator import is_stem_active, select_separator_backend
from src.config import ConverterConfig


def test_select_separator_backend_cpu_defaults_to_demucs_or_hpss() -> None:
    cfg = ConverterConfig(separator_backend="auto")
    backend = select_separator_backend(config=cfg, is_cuda=False)
    assert backend in ("demucs", "hpss")


def test_select_separator_backend_respects_explicit_override() -> None:
    assert select_separator_backend(ConverterConfig(separator_backend="hpss"), is_cuda=True) == "hpss"
    assert select_separator_backend(ConverterConfig(separator_backend="demucs"), is_cuda=True) == "demucs"


def test_is_stem_active_is_scale_invariant() -> None:
    cfg = ConverterConfig(stem_active_ratio=0.08)
    assert is_stem_active(0.01, 0.10, cfg) is True
    assert is_stem_active(0.001, 0.01, cfg) is True  # 10x quieter mix, same ratio
    assert is_stem_active(0.005, 0.10, cfg) is False
    assert is_stem_active(0.01, 0.0, cfg) is False
