import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from preprocesa import preparacion


@pytest.fixture
def tabla():
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame(
        {
            "edad": rng.normal(40, 10, n),
            "ingreso": rng.lognormal(10, 1, n),
            "ciudad": rng.choice(["Santiago", "Valparaíso", "Concepción"], n),
            "talla": rng.choice(["S", "M", "L"], n),
            "id_cliente": np.arange(n),
        }
    )
    df.loc[rng.choice(n, 30, replace=False), "edad"] = np.nan
    df.loc[rng.choice(n, 20, replace=False), "ciudad"] = np.nan
    y = pd.Series((df["edad"].fillna(40) > 40).astype(int))
    return df, y


def test_preprocesador_sin_nan_y_con_nombres(tabla):
    X, y = tabla
    pre = preparacion.construir_preprocesador(
        X, ordinales={"talla": ["S", "M", "L"]}, excluir=["id_cliente"]
    )
    salida = pre.fit_transform(X)
    assert isinstance(salida, pd.DataFrame)
    assert not salida.isna().any().any()
    assert not any("id_cliente" in c for c in salida.columns)
    assert "num__missingindicator_edad" in salida.columns
    # El orden ordinal es el declarado, no el alfabético (L < M < S).
    codigos = dict(zip(X["talla"], salida["ord__talla"], strict=True))
    assert codigos["S"] < codigos["M"] < codigos["L"]


def test_categoria_nueva_no_rompe(tabla):
    X, y = tabla
    pre = preparacion.construir_preprocesador(X, excluir=["id_cliente"]).fit(X)
    nuevo = X.head(2).assign(ciudad=["Punta Arenas", "Arica"])
    salida = pre.transform(nuevo)
    columnas_ciudad = [c for c in salida.columns if c.startswith("nom__ciudad")]
    assert (salida[columnas_ciudad].sum(axis=1) == 0).all()


def test_frecuencia_minima_agrupa_raras():
    X = pd.DataFrame({"c": ["a"] * 50 + ["b"] * 45 + ["rara1", "rara2"] * 2 + ["z"]})
    pre = preparacion.construir_preprocesador(X, frecuencia_minima=5).fit(X)
    assert "nom__c_infrequent_sklearn" in pre.get_feature_names_out()


def test_escalador_se_ajusta_solo_con_entrenamiento(tabla):
    X, y = tabla
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
    modelo = make_pipeline(
        preparacion.construir_preprocesador(X_tr, excluir=["id_cliente"]),
        LogisticRegression(max_iter=500),
    ).fit(X_tr, y_tr)
    vistos = preparacion.filas_vistas_por_escaladores(modelo)
    assert vistos, "debe encontrar al menos un escalador"
    assert set(vistos.values()) == {len(X_tr)}


@pytest.mark.parametrize("clave", list(preparacion.ESCALADORES))
def test_todos_los_escaladores(clave, tabla):
    X, _ = tabla
    salida = preparacion.construir_preprocesador(X, escalador=clave).fit_transform(X)
    assert len(salida) == len(X)


def test_recortador_usa_limites_de_entrenamiento():
    entrenamiento = pd.DataFrame({"x": np.arange(100.0)})
    prueba = pd.DataFrame({"x": [-50.0, 50.0, 500.0]})
    r = preparacion.RecortadorCuantiles(0.05, 0.95).fit(entrenamiento)
    salida = r.transform(prueba)
    assert salida[0, 0] == pytest.approx(np.quantile(np.arange(100.0), 0.05))
    assert salida[2, 0] == pytest.approx(np.quantile(np.arange(100.0), 0.95))
    assert list(r.get_feature_names_out()) == ["x"]
    with pytest.raises(ValueError):
        preparacion.RecortadorCuantiles(0.9, 0.1).fit(entrenamiento)
