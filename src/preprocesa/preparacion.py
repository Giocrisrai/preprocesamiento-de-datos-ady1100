"""Constructor de preprocesamiento a prueba de fugas (IL3.1–IL3.4).

La regla que sostiene toda la EA3: **todo lo que se "aprende" de los datos (medias,
medianas, categorías, cuantiles, vecinos, codificaciones del objetivo) se aprende solo con
entrenamiento**. La forma de garantizarlo sin depender de la disciplina de cada persona es
meter cada paso dentro de un ``Pipeline``: ``cross_validate`` y ``fit`` se encargan de
ajustar con el pliegue de entrenamiento y aplicar al de validación.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)
from sklearn.utils.validation import check_is_fitted

ESCALADORES = {
    "standard": lambda: StandardScaler(),
    "minmax": lambda: MinMaxScaler(),
    "robust": lambda: RobustScaler(),
    "quantile": lambda: QuantileTransformer(output_distribution="normal", n_quantiles=200),
    "ninguno": lambda: "passthrough",
}


class RecortadorCuantiles(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Winsoriza cada columna a los cuantiles ``[inferior, superior]`` aprendidos en ``fit``.

    Es la versión "sin fuga" de :func:`preprocesa.outliers.recortar_por_cuantiles`: los
    límites salen solo del conjunto de entrenamiento y se reutilizan en validación/prueba.
    """

    def __init__(self, inferior: float = 0.01, superior: float = 0.99):
        self.inferior = inferior
        self.superior = superior

    def fit(self, X, y=None):
        valores = np.asarray(X, dtype=float)
        if not 0 <= self.inferior < self.superior <= 1:
            raise ValueError("Se requiere 0 <= inferior < superior <= 1.")
        self.bajo_ = np.nanquantile(valores, self.inferior, axis=0)
        self.alto_ = np.nanquantile(valores, self.superior, axis=0)
        self.n_features_in_ = valores.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, ["bajo_", "alto_"])
        valores = np.asarray(X, dtype=float)
        return np.clip(valores, self.bajo_, self.alto_)


def construir_preprocesador(
    X: pd.DataFrame,
    *,
    ordinales: dict[str, list] | None = None,
    excluir: list[str] | None = None,
    escalador: str = "standard",
    imputar_num: str = "median",
    indicador_faltantes: bool = True,
    frecuencia_minima: float | int | None = None,
) -> ColumnTransformer:
    """Arma un ``ColumnTransformer`` sin ajustarlo, a partir de los tipos de ``X``.

    - Numéricas: ``SimpleImputer(strategy=imputar_num, add_indicator=...)`` + escalador.
    - Ordinales (``ordinales={"columna": [orden, ...]}``): imputación por la moda +
      ``OrdinalEncoder`` con el orden **explícito** (nunca alfabético).
    - Nominales: imputación con la constante ``"faltante"`` + ``OneHotEncoder`` con
      ``handle_unknown="infrequent_if_exist"`` si hay ``frecuencia_minima`` o ``"ignore"``
      si no, para que una categoría nueva en producción no rompa el modelo.

    La salida se configura como ``pandas`` para conservar los nombres de columna.

    Args:
        X: datos de **entrenamiento** (solo se usan sus tipos y nombres, no sus valores).
        ordinales: columnas ordinales y su orden de menor a mayor.
        excluir: columnas que no deben entrar al modelo (IDs, fugas conocidas).
        escalador: clave de :data:`ESCALADORES`.
    """
    ordinales = ordinales or {}
    excluir = set(excluir or [])
    columnas = [c for c in X.columns if c not in excluir]
    numericas = [c for c in columnas if c not in ordinales and pd.api.types.is_numeric_dtype(X[c])]
    nominales = [c for c in columnas if c not in ordinales and c not in numericas]

    pasos_num = Pipeline(
        [
            ("imputar", SimpleImputer(strategy=imputar_num, add_indicator=indicador_faltantes)),
            ("escalar", ESCALADORES[escalador]()),
        ]
    )
    pasos_nom = Pipeline(
        [
            ("imputar", SimpleImputer(strategy="constant", fill_value="faltante")),
            (
                "codificar",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist" if frecuencia_minima else "ignore",
                    min_frequency=frecuencia_minima,
                    sparse_output=False,
                ),
            ),
        ]
    )
    transformadores = []
    if numericas:
        transformadores.append(("num", pasos_num, numericas))
    if ordinales:
        pasos_ord = Pipeline(
            [
                ("imputar", SimpleImputer(strategy="most_frequent")),
                (
                    "codificar",
                    OrdinalEncoder(
                        categories=[ordinales[c] for c in ordinales],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]
        )
        transformadores.append(("ord", pasos_ord, list(ordinales)))
    if nominales:
        transformadores.append(("nom", pasos_nom, nominales))
    return ColumnTransformer(transformadores, remainder="drop").set_output(transform="pandas")


def filas_vistas_por_escaladores(modelo) -> dict[str, int]:
    """Devuelve ``n_samples_seen_`` de cada escalador dentro de un pipeline ajustado.

    Sirve para **auditar** que el escalador se ajustó con las filas de entrenamiento y no con
    todo el conjunto: si el número coincide con ``len(X)`` completo, hubo fuga.
    """
    vistos: dict[str, int] = {}

    def recorrer(objeto, prefijo: str) -> None:
        if hasattr(objeto, "n_samples_seen_") and np.ndim(objeto.n_samples_seen_) == 0:
            vistos[prefijo] = int(objeto.n_samples_seen_)
        if isinstance(objeto, Pipeline):
            for nombre, paso in objeto.steps:
                recorrer(paso, f"{prefijo}/{nombre}" if prefijo else nombre)
        if isinstance(objeto, ColumnTransformer) and hasattr(objeto, "transformers_"):
            for nombre, paso, _ in objeto.transformers_:
                recorrer(paso, f"{prefijo}/{nombre}" if prefijo else nombre)

    recorrer(modelo, "")
    return vistos
