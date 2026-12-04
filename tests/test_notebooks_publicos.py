"""Invariantes de los notebooks que se publican para estudiantes (alumno y opcional).

No depende de ``herramientas/``: corre igual en la base privada y en el repositorio público.
"""

import json
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
NOTEBOOKS = RAIZ / "notebooks"
REPO_PUBLICO = "Giocrisrai/preprocesamiento-de-datos-ady1100"
# Se arma por partes para que este archivo no contenga la marca que busca.
MARCA_PAUTA = "Pauta " + "docente"

PUBLICADOS = sorted(
    p.name for patron in ("*_alumno_*.ipynb", "*_opcional_*.ipynb") for p in NOTEBOOKS.glob(patron)
)


def _cargar(nombre: str) -> dict:
    return json.loads((NOTEBOOKS / nombre).read_text(encoding="utf-8"))


def test_hay_notebooks_publicables():
    assert len([n for n in PUBLICADOS if "_alumno_" in n]) >= 11
    assert any("_opcional_" in n for n in PUBLICADOS)


@pytest.mark.parametrize("nombre", PUBLICADOS)
def test_sin_pauta(nombre):
    assert MARCA_PAUTA not in (NOTEBOOKS / nombre).read_text(encoding="utf-8")


@pytest.mark.parametrize("nombre", PUBLICADOS)
def test_colab_apunta_al_repositorio_publico(nombre):
    nb = _cargar(nombre)
    badge = "".join(nb["cells"][0]["source"])
    assert f"colab.research.google.com/github/{REPO_PUBLICO}/blob/main/notebooks/{nombre}" in badge
    codigo = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert f"github.com/{REPO_PUBLICO}.git" in codigo


@pytest.mark.parametrize("nombre", PUBLICADOS)
def test_sin_salidas_guardadas(nombre):
    for celda in _cargar(nombre)["cells"]:
        if celda["cell_type"] == "code":
            assert celda["outputs"] == [] and celda["execution_count"] is None
