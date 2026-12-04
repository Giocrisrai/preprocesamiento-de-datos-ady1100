"""Contratos de datos con pandera (transversal).

Un esquema es una afirmación verificable sobre una tabla: qué columnas existen, de qué
tipo son, en qué rango viven y qué valores admiten. Se valida **al entrar** (datos crudos)
y **al salir** (datos listos para el modelo).
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

ESPECIES = ["Adelie", "Chinstrap", "Gentoo"]
ISLAS = ["Biscoe", "Dream", "Torgersen"]

ESQUEMA_PINGUINOS = pa.DataFrameSchema(
    {
        "species": pa.Column(str, pa.Check.isin(ESPECIES)),
        "island": pa.Column(str, pa.Check.isin(ISLAS)),
        "bill_length_mm": pa.Column(float, pa.Check.in_range(25, 70), nullable=True),
        "bill_depth_mm": pa.Column(float, pa.Check.in_range(10, 25), nullable=True),
        "flipper_length_mm": pa.Column(float, pa.Check.in_range(150, 250), nullable=True),
        "body_mass_g": pa.Column(float, pa.Check.in_range(2000, 7000), nullable=True),
        "sex": pa.Column(str, pa.Check.isin(["female", "male"]), nullable=True),
        "year": pa.Column(int, pa.Check.in_range(2007, 2009)),
    },
    coerce=True,
    strict=True,
)

_CATEGORIAS_BANK = {
    "job": [
        "admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown",
    ],
    "marital": ["divorced", "married", "single", "unknown"],
    "default": ["no", "yes", "unknown"],
    "housing": ["no", "yes", "unknown"],
    "loan": ["no", "yes", "unknown"],
    "contact": ["cellular", "telephone"],
    "poutcome": ["failure", "nonexistent", "success"],
    "y": ["no", "yes"],
}  # fmt: skip

ESQUEMA_BANK_CRUDO = pa.DataFrameSchema(
    {
        "age": pa.Column(int, pa.Check.in_range(17, 100)),
        "duration": pa.Column(int, pa.Check.ge(0)),
        "campaign": pa.Column(int, pa.Check.ge(1)),
        # 999 = "nunca contactado": un centinela, no una cantidad de días.
        "pdays": pa.Column(int, pa.Check(lambda s: (s.between(0, 30)) | (s == 999))),
        "previous": pa.Column(int, pa.Check.ge(0)),
        **{c: pa.Column(str, pa.Check.isin(v)) for c, v in _CATEGORIAS_BANK.items()},
    },
    strict=False,
    coerce=True,
)


def validar(df: pd.DataFrame, esquema: pa.DataFrameSchema) -> pd.DataFrame:
    """Valida ``df`` en modo perezoso y devuelve la tabla de fallas (vacía si todo está bien).

    El modo perezoso (``lazy=True``) reúne **todos** los errores en vez de detenerse en el
    primero: más útil para un informe de calidad de datos.
    """
    try:
        esquema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as errores:
        return errores.failure_cases
    return pd.DataFrame(columns=["schema_context", "column", "check", "failure_case", "index"])
