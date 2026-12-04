"""Detección y tratamiento de valores atípicos (IL1.2).

Todas las funciones son puras: reciben datos y devuelven máscaras o datos nuevos, sin
imprimir ni graficar. Una máscara ``True`` significa "marcado como atípico", **no**
"hay que borrarlo": la decisión de tratamiento depende del origen del valor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler, StandardScaler

#: Constante que hace a la MAD un estimador consistente de σ bajo normalidad:
#: :math:`\\Phi^{-1}(0.75) \\approx 0.6745`.
K_MAD = 0.6745


def limites_iqr(x: pd.Series, k: float = 1.5) -> tuple[float, float]:
    r"""Límites de Tukey: :math:`[Q_1 - k\,\mathrm{IQR},\; Q_3 + k\,\mathrm{IQR}]`."""
    q1, q3 = np.nanquantile(np.asarray(x, dtype=float), [0.25, 0.75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def mascara_iqr(x: pd.Series, k: float = 1.5) -> pd.Series:
    """``True`` donde ``x`` cae fuera de los límites de Tukey. Los NaN quedan en ``False``."""
    inferior, superior = limites_iqr(x, k)
    x = pd.Series(x, dtype=float)
    return (x < inferior) | (x > superior)


def zscore_clasico(x: pd.Series) -> pd.Series:
    r""":math:`z_i = (x_i - \bar x)/s`. Ojo: media y desviación se *contaminan* con los atípicos."""
    x = pd.Series(x, dtype=float)
    return (x - x.mean()) / x.std(ddof=1)


def zscore_robusto(x: pd.Series) -> pd.Series:
    r"""z-score modificado de Iglewicz y Hoaglin (1993).

    .. math::  M_i = \frac{0.6745\,(x_i - \tilde x)}{\mathrm{MAD}},\qquad
               \mathrm{MAD} = \operatorname{mediana}(|x_i - \tilde x|)

    Mediana y MAD tienen punto de quiebre del 50 %: un puñado de atípicos no las mueve.
    """
    x = pd.Series(x, dtype=float)
    mediana = x.median()
    mad = stats.median_abs_deviation(x, nan_policy="omit")
    if mad == 0:
        raise ValueError("MAD = 0: más de la mitad de los valores son iguales; usa otro método.")
    return K_MAD * (x - mediana) / mad


def mascara_zscore_robusto(x: pd.Series, umbral: float = 3.5) -> pd.Series:
    """``True`` donde :math:`|M_i| > umbral` (3,5 es el valor sugerido por Iglewicz y Hoaglin)."""
    return zscore_robusto(x).abs() > umbral


_ESCALADORES = {"standard": StandardScaler, "robust": RobustScaler}


def mascara_multivariada(
    X: pd.DataFrame,
    metodo: str = "lof",
    *,
    escalar: str | None = "robust",
    contaminacion: float | str = "auto",
    n_vecinos: int = 20,
    semilla: int = 0,
) -> pd.Series:
    """Atípicos multivariados con LOF o Isolation Forest.

    LOF usa **distancias**: si una variable mide en miles (``proline`` en *wine*) y otra en
    décimas, la primera decide sola quién es "vecino". Por eso ``escalar`` es ``"robust"``
    por defecto y se exige escribir ``escalar=None`` de forma explícita para no escalar.
    Isolation Forest corta por umbrales en cada variable y es casi insensible a la escala.

    Args:
        X: solo columnas numéricas y sin NaN.
        metodo: ``"lof"`` o ``"iforest"``.
        escalar: ``"robust"``, ``"standard"`` o ``None``.
        contaminacion: proporción esperada de atípicos o ``"auto"``.
    """
    valores = X.to_numpy(dtype=float)
    if np.isnan(valores).any():
        raise ValueError("X contiene NaN: impútalos o elimínalos antes de detectar atípicos.")
    if escalar is not None:
        valores = _ESCALADORES[escalar]().fit_transform(valores)
    if metodo == "lof":
        modelo = LocalOutlierFactor(n_neighbors=n_vecinos, contamination=contaminacion)
    elif metodo == "iforest":
        modelo = IsolationForest(contamination=contaminacion, random_state=semilla)
    else:
        raise ValueError("metodo debe ser 'lof' o 'iforest'")
    etiquetas = modelo.fit_predict(valores)
    return pd.Series(etiquetas == -1, index=X.index, name=f"atipico_{metodo}")


def recortar_por_cuantiles(
    x: pd.Series, inferior: float = 0.01, superior: float = 0.99
) -> pd.Series:
    """Winsorización: lleva los valores extremos a los cuantiles indicados (no borra filas).

    En un flujo de ML los cuantiles deben calcularse **solo con entrenamiento**; esta
    función es para análisis descriptivo. Para producción usa un transformador ajustado en
    entrenamiento (ver ``preparacion.RecortadorCuantiles``).
    """
    x = pd.Series(x, dtype=float)
    bajo, alto = x.quantile([inferior, superior])
    return x.clip(lower=bajo, upper=alto)


def resumen_metodos(df: pd.DataFrame, k: float = 1.5, umbral: float = 3.5) -> pd.DataFrame:
    """Cuenta, por columna numérica, cuántos valores marca cada regla univariada."""
    filas = []
    for columna in df.select_dtypes("number").columns:
        x = df[columna]
        filas.append(
            {
                "variable": columna,
                "iqr": int(mascara_iqr(x, k).sum()),
                "z_clasico_3": int((zscore_clasico(x).abs() > 3).sum()),
                "z_robusto": int(mascara_zscore_robusto(x, umbral).sum())
                if stats.median_abs_deviation(x, nan_policy="omit") > 0
                else np.nan,
            }
        )
    return pd.DataFrame(filas).set_index("variable")
