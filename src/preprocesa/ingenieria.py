"""Ingeniería de características reutilizable (IL3.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer


def discretizar(
    x: pd.Series,
    bordes: list[float],
    etiquetas: list[str] | None = None,
    *,
    derecha: bool = True,
) -> pd.Series:
    """``pd.cut`` con las dos trampas cubiertas.

    1. ``pd.cut`` usa intervalos ``(a, b]``: el valor igual al **primer borde** queda fuera y
       se convierte en NaN en silencio. Aquí se usa ``include_lowest=True``.
    2. Un valor fuera de ``[bordes[0], bordes[-1]]`` también se vuelve NaN. En lugar de
       aceptarlo en silencio, se lanza ``ValueError`` con los valores problemáticos.
    """
    resultado = pd.cut(x, bins=bordes, labels=etiquetas, right=derecha, include_lowest=True)
    perdidos = resultado.isna() & x.notna()
    if perdidos.any():
        ejemplos = x[perdidos].unique()[:5].tolist()
        raise ValueError(
            f"{int(perdidos.sum())} valores quedan fuera de los bordes {bordes}: {ejemplos}"
        )
    return resultado


def rasgos_de_fecha(df: pd.DataFrame, columna: str, ciclicos: bool = True) -> pd.DataFrame:
    r"""Agrega año, mes, día de la semana y fin de semana a partir de una columna de fecha.

    Con ``ciclicos=True`` agrega además la codificación seno/coseno, para que diciembre (12)
    quede cerca de enero (1):

    .. math::  \text{mes\_sin} = \sin\left(\frac{2\pi\,(\text{mes}-1)}{12}\right),\quad
               \text{mes\_cos} = \cos\left(\frac{2\pi\,(\text{mes}-1)}{12}\right)

    No modifica ``df``: devuelve una copia (estilo compatible con Copy-on-Write).
    """
    fecha = pd.to_datetime(df[columna])
    nuevo = df.assign(
        anio=fecha.dt.year,
        mes=fecha.dt.month,
        dia_semana=fecha.dt.day_of_week,
        fin_de_semana=(fecha.dt.day_of_week >= 5).astype(int),
    )
    if ciclicos:
        nuevo = nuevo.assign(
            mes_sin=np.sin(2 * np.pi * (nuevo["mes"] - 1) / 12),
            mes_cos=np.cos(2 * np.pi * (nuevo["mes"] - 1) / 12),
            dia_semana_sin=np.sin(2 * np.pi * nuevo["dia_semana"] / 7),
            dia_semana_cos=np.cos(2 * np.pi * nuevo["dia_semana"] / 7),
        )
    return nuevo


def _nombres_fecha(transformador, columnas_entrada):
    return np.asarray(
        ["anio", "mes_sin", "mes_cos", "dia_semana_sin", "dia_semana_cos", "fin_de_semana"],
        dtype=object,
    )


def _fecha_a_rasgos(X: pd.DataFrame) -> pd.DataFrame:
    fecha = pd.to_datetime(X.iloc[:, 0])
    mes = fecha.dt.month
    dia = fecha.dt.day_of_week
    return pd.DataFrame(
        {
            "anio": fecha.dt.year,
            "mes_sin": np.sin(2 * np.pi * (mes - 1) / 12),
            "mes_cos": np.cos(2 * np.pi * (mes - 1) / 12),
            "dia_semana_sin": np.sin(2 * np.pi * dia / 7),
            "dia_semana_cos": np.cos(2 * np.pi * dia / 7),
            "fin_de_semana": (dia >= 5).astype(int),
        },
        index=X.index,
    )


def transformador_fechas() -> FunctionTransformer:
    """``FunctionTransformer`` sin estado que convierte **una** columna de fecha en 6 rasgos.

    No aprende nada de los datos, así que no puede filtrar información; aun así va dentro
    del pipeline para que entrenamiento y producción apliquen exactamente lo mismo.
    """
    return FunctionTransformer(_fecha_a_rasgos, feature_names_out=_nombres_fecha)
