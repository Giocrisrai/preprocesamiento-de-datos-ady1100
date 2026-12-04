"""Ejecuta cada notebook del alumno hasta su primera celda con TODO.

Todo el código que entrega el curso (preparación, carga de datos, ejemplos) va antes del
primer TODO: si eso falla con la versión de pandas de Colab, el alumno se queda atascado
antes de empezar. Lo que viene después depende de lo que complete el alumno.

    uv run --with "pandas==2.2.3" --with "numpy<2.3" python tests/alumnos_hasta_todo.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

RAIZ = Path(__file__).resolve().parents[1]


def hasta_primer_todo(nb: nbformat.NotebookNode) -> int:
    """Cantidad de celdas de código antes de la primera que contiene «TODO»."""
    codigo = [c for c in nb.cells if c.cell_type == "code"]
    return next((i for i, c in enumerate(codigo) if "TODO" in c.source), len(codigo))


def probar(ruta: Path) -> str | None:
    nb = nbformat.read(ruta, as_version=4)
    n = hasta_primer_todo(nb)
    vistas = 0
    celdas = []
    for celda in nb.cells:
        if celda.cell_type == "code":
            if vistas == n:
                break
            vistas += 1
        celdas.append(celda)
    nb.cells = celdas
    try:
        NotebookClient(
            nb,
            timeout=600,
            kernel_name="python3",
            resources={"metadata": {"path": str(ruta.parent)}},
        ).execute()
    except CellExecutionError as e:
        return str(e).strip().splitlines()[-1][:300]
    return None


def main() -> int:
    rutas = sorted((RAIZ / "notebooks").glob("*_alumno_*.ipynb"))
    fallas = 0
    for ruta in rutas:
        t = time.time()
        error = probar(ruta)
        fallas += error is not None
        print(
            f"{'FALLA' if error else 'OK   '} {time.time() - t:5.1f}s  {ruta.name}"
            + (f"\n      {error}" if error else ""),
            flush=True,
        )
    print(f"{len(rutas) - fallas}/{len(rutas)} notebooks del alumno corren hasta su primer TODO")
    return 1 if fallas else 0


if __name__ == "__main__":
    sys.exit(main())
