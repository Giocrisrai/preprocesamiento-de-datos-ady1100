"""Estilo gráfico accesible del curso (IL2.2–IL2.3).

Paleta Okabe-Ito (Okabe y Ito, 2008): ocho colores distinguibles con las formas más
comunes de daltonismo y legibles en escala de grises si se combinan con forma o etiqueta.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

OKABE_ITO = [
    "#E69F00",  # naranjo
    "#56B4E9",  # celeste
    "#009E73",  # verde azulado
    "#F0E442",  # amarillo
    "#0072B2",  # azul
    "#D55E00",  # bermellón
    "#CC79A7",  # rosado
    "#000000",  # negro
]

#: Color neutro para "el resto" cuando se quiere destacar una sola serie.
GRIS = "#9E9E9E"


def estilo_curso() -> None:
    """Aplica el estilo del curso a Matplotlib (y por lo tanto a seaborn)."""
    mpl.rcParams.update(
        {
            "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.frameon": False,
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def guardar_con_alt(fig: plt.Figure, ruta: str | Path, texto_alternativo: str) -> Path:
    """Guarda la figura como PNG y su texto alternativo en un ``.txt`` del mismo nombre.

    El texto alternativo describe **el mensaje** del gráfico ("las ventas caen 30 % en
    julio"), no su forma ("un gráfico de barras azul"). Es obligatorio en las entregas.
    """
    if len(texto_alternativo.strip()) < 20:
        raise ValueError("El texto alternativo debe describir el mensaje (al menos 20 caracteres).")
    ruta = Path(ruta).with_suffix(".png")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta)
    ruta.with_suffix(".txt").write_text(texto_alternativo.strip() + "\n", encoding="utf-8")
    return ruta


def proporcion_tinta_truncada(valores: list[float], limite_inferior: float) -> float:
    """Factor de exageración visual al truncar el eje de un gráfico de barras.

    Compara la razón entre la barra más alta y la más baja tal como **se dibujan** (desde
    ``limite_inferior``) con la razón real (desde 0). Un valor de 1 significa honesto; 5
    significa que el gráfico exagera la diferencia cinco veces.
    """
    alto, bajo = max(valores), min(valores)
    if bajo <= limite_inferior:
        raise ValueError("El límite inferior debe estar bajo el menor valor.")
    razon_dibujada = (alto - limite_inferior) / (bajo - limite_inferior)
    razon_real = alto / bajo
    return razon_dibujada / razon_real


def miles(valor: float, decimales: int = 0) -> str:
    """Formato numérico chileno: punto para miles y coma decimal (``5644.5`` → ``"5.644,5"``)."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "§").replace(".", ",").replace("§", ".")
