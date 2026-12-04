import numpy as np
import pandas as pd
import pytest

from preprocesa import ingenieria


def test_pd_cut_solo_pierde_el_borde_inferior():
    x = pd.Series([0, 10, 18, 30])
    assert pd.cut(x, [0, 18, 60]).isna().sum() == 1  # la trampa que se enseña
    r = ingenieria.discretizar(x, [0, 18, 60], ["menor", "adulto"])
    assert r.isna().sum() == 0
    assert list(r) == ["menor", "menor", "menor", "adulto"]


def test_discretizar_avisa_fuera_de_rango():
    with pytest.raises(ValueError, match="fuera de los bordes"):
        ingenieria.discretizar(pd.Series([-1, 5, 120]), [0, 18, 100])


def test_discretizar_respeta_nan_originales():
    r = ingenieria.discretizar(pd.Series([1.0, np.nan, 50.0]), [0, 18, 100])
    assert r.isna().sum() == 1


def test_rasgos_de_fecha_ciclicos():
    df = pd.DataFrame({"f": pd.to_datetime(["2026-12-31", "2027-01-01", "2027-01-02"])})
    r = ingenieria.rasgos_de_fecha(df, "f")
    assert "mes_sin" in r and "f" in r and "mes" not in df  # no muta el original
    # Diciembre queda más cerca de enero en el círculo que en la recta.
    dic, ene = r.iloc[0], r.iloc[1]
    distancia = np.hypot(dic.mes_sin - ene.mes_sin, dic.mes_cos - ene.mes_cos)
    assert distancia < 0.6
    assert r["fin_de_semana"].tolist() == [0, 0, 1]


def test_transformador_fechas_en_column_transformer():
    from sklearn.compose import ColumnTransformer

    df = pd.DataFrame({"f": pd.date_range("2027-03-01", periods=10), "v": range(10)})
    ct = ColumnTransformer([("fecha", ingenieria.transformador_fechas(), ["f"])])
    ct.set_output(transform="pandas")
    salida = ct.fit_transform(df)
    assert list(salida.columns) == [
        "fecha__anio", "fecha__mes_sin", "fecha__mes_cos",
        "fecha__dia_semana_sin", "fecha__dia_semana_cos", "fecha__fin_de_semana",
    ]  # fmt: skip
