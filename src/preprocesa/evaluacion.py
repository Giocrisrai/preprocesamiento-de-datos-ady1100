"""Evaluación honesta de un pipeline: validación aleatoria vs temporal (caso semestral)."""

from __future__ import annotations

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_val_score


def comparar_validaciones(
    modelo, X: pd.DataFrame, y: pd.Series, *, n_pliegues: int = 5, semilla: int = 0
) -> pd.DataFrame:
    """ROC-AUC con validación cruzada **aleatoria** estratificada y con validación **temporal**.

    La temporal (``TimeSeriesSplit``) entrena siempre con el pasado y valida con el futuro,
    que es como se usará el modelo. Supone que ``X`` está ordenado por tiempo.

    Devuelve una tabla con la media, la desviación y los valores por pliegue.
    """
    esquemas = {
        "aleatoria": StratifiedKFold(n_pliegues, shuffle=True, random_state=semilla),
        "temporal": TimeSeriesSplit(n_pliegues),
    }
    filas = []
    for nombre, cv in esquemas.items():
        puntajes = cross_val_score(clone(modelo), X, y, cv=cv, scoring="roc_auc")
        filas.append(
            {
                "validacion": nombre,
                "auc_media": puntajes.mean(),
                "auc_desv": puntajes.std(),
                "por_pliegue": [round(float(p), 3) for p in puntajes],
            }
        )
    return pd.DataFrame(filas).set_index("validacion")


def particion_temporal(
    X: pd.DataFrame, y: pd.Series, proporcion_prueba: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Partición ordenada: las primeras filas entrenan, las últimas son prueba (sin barajar)."""
    if not 0 < proporcion_prueba < 1:
        raise ValueError("proporcion_prueba debe estar entre 0 y 1.")
    corte = int(round(len(X) * (1 - proporcion_prueba)))
    return X.iloc[:corte], X.iloc[corte:], y.iloc[:corte], y.iloc[corte:]
