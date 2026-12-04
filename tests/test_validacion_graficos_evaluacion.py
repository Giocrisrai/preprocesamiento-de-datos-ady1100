import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402

from preprocesa import datos, entorno, evaluacion, graficos, validacion  # noqa: E402


def test_pinguinos_cumplen_su_esquema():
    assert validacion.validar(datos.cargar_pinguinos(), validacion.ESQUEMA_PINGUINOS).empty


def test_esquema_detecta_errores():
    p = datos.cargar_pinguinos()
    malo = p.assign(body_mass_g=p["body_mass_g"].where(p.index != 0, -5.0))
    fallas = validacion.validar(malo, validacion.ESQUEMA_PINGUINOS)
    assert (fallas["column"] == "body_mass_g").any()


def test_bank_crudo_cumple_y_pdays_999_es_valido():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank = datos.cargar_bank_marketing()
    assert validacion.validar(bank, validacion.ESQUEMA_BANK_CRUDO).empty
    malo = bank.assign(pdays=bank["pdays"].where(bank.index != bank.index[0], 500))
    assert not validacion.validar(malo, validacion.ESQUEMA_BANK_CRUDO).empty


def test_okabe_ito_y_estilo():
    assert len(graficos.OKABE_ITO) == 8
    graficos.estilo_curso()
    assert matplotlib.rcParams["axes.prop_cycle"].by_key()["color"][0] == "#E69F00"


def test_guardar_con_alt(tmp_path):
    fig, ax = plt.subplots()
    ax.bar(["a", "b"], [1, 2])
    ruta = graficos.guardar_con_alt(fig, tmp_path / "g", "La categoría b duplica a la categoría a.")
    assert ruta.exists() and ruta.with_suffix(".txt").read_text().startswith("La categoría")
    with pytest.raises(ValueError):
        graficos.guardar_con_alt(fig, tmp_path / "h", "barras")
    plt.close(fig)


def test_factor_de_exageracion():
    assert graficos.proporcion_tinta_truncada([100, 110], 0) == pytest.approx(1)
    assert graficos.proporcion_tinta_truncada([100, 110], 95) == pytest.approx(3 / 1.1)


def test_preparar_pandas():
    assert "Copy-on-Write" in entorno.preparar_pandas()


def test_particion_temporal_y_comparacion():
    X = pd.DataFrame({"x": np.arange(100.0)})
    y = pd.Series(np.tile([0, 1], 50))
    X_tr, X_te, y_tr, y_te = evaluacion.particion_temporal(X, y, 0.2)
    assert X_tr.index.max() < X_te.index.min() and len(X_te) == 20
    tabla = evaluacion.comparar_validaciones(DummyClassifier(), X, y, n_pliegues=3)
    assert list(tabla.index) == ["aleatoria", "temporal"]
    assert tabla["auc_media"].tolist() == pytest.approx([0.5, 0.5])


def test_miles_formato_chileno():
    assert graficos.miles(5644) == "5.644"
    assert graficos.miles(1243103.456, 2) == "1.243.103,46"
    assert graficos.miles(12.5, 1) == "12,5"
