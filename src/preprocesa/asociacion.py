"""Medidas de asociación según el tipo de variables (IL1.3).

| Par de variables              | Medida                                  | Función             |
|-------------------------------|-----------------------------------------|---------------------|
| numérica – numérica (lineal)  | Pearson                                 | ``pandas.corr``     |
| numérica – numérica (monótona)| Spearman, Kendall                       | ``pandas.corr``     |
| categórica – categórica       | V de Cramér (con corrección de sesgo)   | :func:`v_de_cramer` |
| numérica – binaria            | punto-biserial (= Pearson con 0/1)      | :func:`punto_biserial` |

Ninguna de estas medidas dice nada sobre causalidad.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats.contingency import crosstab


def v_de_cramer(x: pd.Series, y: pd.Series, corregir_sesgo: bool = True) -> float:
    r"""V de Cramér entre dos variables **categóricas**.

    .. math::  V = \sqrt{\frac{\chi^2 / n}{\min(r-1,\; c-1)}}

    con :math:`r` filas y :math:`c` columnas de la tabla de contingencia. Con
    ``corregir_sesgo=True`` se aplica la corrección de Bergsma (2013), porque la V sin
    corregir sobreestima la asociación en muestras pequeñas o tablas grandes.

    Se calcula el :math:`\chi^2` **sin** corrección de Yates (que solo aplica a 2×2 y es un
    ajuste para el p-valor, no para el tamaño de efecto). Los NaN se descartan por pares.
    """
    datos = pd.DataFrame({"x": x, "y": y}).dropna()
    tabla = crosstab(datos["x"].to_numpy(), datos["y"].to_numpy()).count
    r, c = tabla.shape
    if r < 2 or c < 2:
        raise ValueError("Cada variable necesita al menos dos categorías.")
    n = tabla.sum()
    chi2 = stats.chi2_contingency(tabla, correction=False).statistic
    phi2 = chi2 / n
    if not corregir_sesgo:
        return float(np.sqrt(phi2 / min(r - 1, c - 1)))
    phi2_corr = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    c_corr = c - (c - 1) ** 2 / (n - 1)
    denominador = min(r_corr - 1, c_corr - 1)
    return float(np.sqrt(phi2_corr / denominador)) if denominador > 0 else 0.0


def matriz_cramer(df: pd.DataFrame, columnas: list[str] | None = None) -> pd.DataFrame:
    """Matriz simétrica de V de Cramér entre columnas categóricas (diagonal = 1)."""
    columnas = columnas or list(df.select_dtypes(exclude="number").columns)
    matriz = pd.DataFrame(np.eye(len(columnas)), index=columnas, columns=columnas)
    for a, b in itertools.combinations(columnas, 2):
        matriz.loc[a, b] = matriz.loc[b, a] = v_de_cramer(df[a], df[b])
    return matriz


def punto_biserial(x: pd.Series, y_binaria: pd.Series) -> tuple[float, float]:
    """Correlación punto-biserial entre una numérica y una binaria (0/1). Devuelve (r, p).

    Es exactamente Pearson con la binaria codificada 0/1. Es la respuesta correcta a
    "¿qué tan asociada está esta variable numérica con el objetivo binario?" (la V de
    Cramér **no** sirve para eso: exige dos categóricas).
    """
    datos = pd.DataFrame({"x": x, "y": y_binaria}).dropna()
    valores = set(pd.unique(datos["y"]))
    if not valores <= {0, 1}:
        raise ValueError(f"y_binaria debe contener solo 0 y 1; tiene {sorted(valores)}.")
    resultado = stats.pointbiserialr(datos["y"], datos["x"])
    return float(resultado.statistic), float(resultado.pvalue)


def ranking_contra_objetivo(X: pd.DataFrame, y_binaria: pd.Series) -> pd.DataFrame:
    """Punto-biserial de cada columna numérica contra un objetivo binario, ordenado por |r|."""
    filas = []
    for columna in X.select_dtypes("number").columns:
        r, p = punto_biserial(X[columna], y_binaria)
        filas.append({"variable": columna, "r_pb": r, "p_valor": p})
    tabla = pd.DataFrame(filas).set_index("variable")
    return tabla.reindex(tabla["r_pb"].abs().sort_values(ascending=False).index)


def pares_muy_correlacionados(
    df: pd.DataFrame, umbral: float = 0.9, metodo: str = "spearman"
) -> pd.DataFrame:
    """Pares de columnas numéricas con |correlación| ≥ ``umbral`` (triángulo superior)."""
    corr = df.select_dtypes("number").corr(method=metodo)
    superior = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pares = superior.stack().rename("correlacion").reset_index()
    pares.columns = ["variable_a", "variable_b", "correlacion"]
    filtro = pares["correlacion"].abs() >= umbral
    return (
        pares[filtro].sort_values("correlacion", key=np.abs, ascending=False).reset_index(drop=True)
    )
