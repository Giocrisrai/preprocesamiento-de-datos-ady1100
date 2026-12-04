import numpy as np
import pandas as pd
import pytest
from scipy.stats.contingency import association

from preprocesa import asociacion


def test_cramer_sin_corregir_coincide_con_scipy():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.choice(list("abc"), 500))
    y = pd.Series(np.where(rng.random(500) < 0.7, x, rng.choice(list("abc"), 500)))
    tabla = pd.crosstab(x, y).to_numpy()
    esperado = association(tabla, method="cramer")
    assert asociacion.v_de_cramer(x, y, corregir_sesgo=False) == pytest.approx(esperado)


def test_cramer_asociacion_perfecta_e_independencia():
    x = pd.Series(list("ab") * 200)
    assert asociacion.v_de_cramer(x, x) == pytest.approx(1.0, abs=1e-6)
    rng = np.random.default_rng(2)
    a = pd.Series(rng.choice(list("abcd"), 2000))
    b = pd.Series(rng.choice(list("xyz"), 2000))
    assert asociacion.v_de_cramer(a, b) < 0.05


def test_correccion_reduce_sesgo_en_muestras_pequenas():
    rng = np.random.default_rng(3)
    a = pd.Series(rng.choice(list("abcde"), 40))
    b = pd.Series(rng.choice(list("vwxyz"), 40))
    assert asociacion.v_de_cramer(a, b) < asociacion.v_de_cramer(a, b, corregir_sesgo=False)


def test_cramer_una_categoria():
    with pytest.raises(ValueError):
        asociacion.v_de_cramer(pd.Series(["a"] * 5), pd.Series(list("abcab")))


def test_matriz_cramer_simetrica():
    df = pd.DataFrame({"a": list("xyxy" * 10), "b": list("ppqq" * 10), "c": list("xyyx" * 10)})
    m = asociacion.matriz_cramer(df)
    assert np.allclose(m.to_numpy(), m.to_numpy().T)
    assert np.allclose(np.diag(m), 1)


def test_punto_biserial_es_pearson_con_01():
    rng = np.random.default_rng(4)
    y = pd.Series(rng.integers(0, 2, 300))
    x = pd.Series(rng.normal(size=300) + y)
    r, p = asociacion.punto_biserial(x, y)
    assert r == pytest.approx(x.corr(y))
    assert p < 0.001


def test_punto_biserial_exige_binaria():
    with pytest.raises(ValueError, match="0 y 1"):
        asociacion.punto_biserial(pd.Series([1.0, 2, 3]), pd.Series(["s", "n", "s"]))


def test_ranking_y_pares():
    from sklearn.datasets import load_breast_cancer

    datos = load_breast_cancer(as_frame=True)
    ranking = asociacion.ranking_contra_objetivo(datos.data, datos.target)
    assert ranking["r_pb"].abs().is_monotonic_decreasing
    pares = asociacion.pares_muy_correlacionados(datos.data, umbral=0.95)
    assert {"mean radius", "mean perimeter"} <= set(pares.iloc[:, :2].to_numpy().ravel())
