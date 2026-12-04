import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_wine

from preprocesa import outliers


@pytest.fixture
def serie():
    rng = np.random.default_rng(0)
    return pd.Series(np.r_[rng.normal(50, 5, 200), [150.0, 160.0, -40.0]])


def test_iqr_marca_los_inyectados(serie):
    m = outliers.mascara_iqr(serie)
    assert m.iloc[-3:].all()
    assert m.sum() < 10


def test_limites_iqr_formula():
    x = pd.Series([1, 2, 3, 4, 5, 6, 7, 8.0])
    q1, q3 = x.quantile([0.25, 0.75])
    assert outliers.limites_iqr(x) == pytest.approx((q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)))


def test_nan_no_se_marca():
    x = pd.Series([1.0, 2.0, np.nan, 3.0, 100.0])
    m = outliers.mascara_iqr(x)
    assert not m.iloc[2]
    assert m.iloc[4]


def test_zscore_robusto_resiste_enmascaramiento():
    # Con varios atípicos grandes, la desviación estándar se infla y el z clásico no los ve.
    x = pd.Series([10.0] * 5 + [11.0] * 5 + [12.0] * 5 + [100.0, 105.0, 110.0])
    assert (outliers.zscore_clasico(x).abs() > 3).sum() == 0
    assert outliers.mascara_zscore_robusto(x).iloc[-3:].all()


def test_zscore_robusto_mad_cero():
    with pytest.raises(ValueError, match="MAD"):
        outliers.zscore_robusto(pd.Series([1.0] * 10 + [2.0]))


def test_lof_sin_escalar_y_escalado_difieren_en_wine():
    X = load_wine(as_frame=True).data
    sin = outliers.mascara_multivariada(X, "lof", escalar=None, contaminacion=0.05)
    con = outliers.mascara_multivariada(X, "lof", escalar="standard", contaminacion=0.05)
    assert sin.sum() == con.sum() == 9
    # El hallazgo que motiva el escalado: los conjuntos casi no se solapan.
    assert (sin & con).sum() <= 3


def test_iforest_reproducible():
    X = load_wine(as_frame=True).data
    a = outliers.mascara_multivariada(X, "iforest", contaminacion=0.05, semilla=1)
    b = outliers.mascara_multivariada(X, "iforest", contaminacion=0.05, semilla=1)
    assert a.equals(b)


def test_multivariada_rechaza_nan_y_metodo():
    X = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="NaN"):
        outliers.mascara_multivariada(X)
    with pytest.raises(ValueError):
        outliers.mascara_multivariada(X.fillna(0), metodo="dbscan")


def test_recortar_no_borra_filas(serie):
    r = outliers.recortar_por_cuantiles(serie, 0.05, 0.95)
    assert len(r) == len(serie)
    assert r.max() <= serie.quantile(0.95) + 1e-9


def test_resumen_metodos_wine():
    tabla = outliers.resumen_metodos(load_wine(as_frame=True).data)
    assert {"iqr", "z_clasico_3", "z_robusto"} <= set(tabla.columns)
    assert len(tabla) == 13
