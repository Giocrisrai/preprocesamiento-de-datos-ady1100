"""Configuración común: los tests nunca usan la red."""

import pytest


@pytest.fixture(autouse=True)
def _sin_red(monkeypatch, tmp_path):
    monkeypatch.setenv("ADY_SIN_RED", "1")
    monkeypatch.setenv("ADY_CACHE", str(tmp_path / "cache"))
