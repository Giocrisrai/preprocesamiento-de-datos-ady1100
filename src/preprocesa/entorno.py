"""Homogeneiza el comportamiento de pandas entre la versión local (3.x) y Google Colab (2.x)."""

from __future__ import annotations

import pandas as pd


def version_mayor_pandas() -> int:
    return int(pd.__version__.split(".")[0])


def preparar_pandas() -> str:
    """Activa en pandas 2.2+ las dos novedades por defecto de pandas 3.

    - **Copy-on-Write**: cada indexación devuelve algo que se comporta como una copia;
      modificarlo nunca altera el original (adiós ``SettingWithCopyWarning``).
    - **dtype ``str``**: las columnas de texto dejan de ser ``object``.

    En pandas 3 no hace nada (ya es el comportamiento por defecto). Devuelve un resumen.
    """
    if version_mayor_pandas() < 3:
        pd.options.mode.copy_on_write = True
        pd.options.future.infer_string = True
        return f"pandas {pd.__version__}: Copy-on-Write y dtype str activados a mano"
    return f"pandas {pd.__version__}: Copy-on-Write y dtype str activos por defecto"
