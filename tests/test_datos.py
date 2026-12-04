import hashlib
import warnings

import pandas as pd
import pytest

from preprocesa import datos


def test_sha256_de_coincide_con_hashlib(tmp_path):
    ruta = tmp_path / "a.txt"
    ruta.write_bytes(b"preprocesamiento")
    assert datos.sha256_de(ruta) == hashlib.sha256(b"preprocesamiento").hexdigest()


def test_sin_red_descargar_falla_con_error_propio():
    with pytest.raises(datos.ErrorDescarga):
        datos.descargar("bank_marketing")


def test_cache_corrupta_se_descarta(monkeypatch):
    destino = datos.carpeta_cache() / datos.FUENTES["adult"].archivo
    destino.write_bytes(b"no es el zip")
    with pytest.raises(datos.ErrorDescarga):
        datos.descargar("adult")
    assert not destino.exists(), "un archivo con SHA-256 distinto no debe quedar en caché"


def test_checksum_distinto_tras_descarga_se_rechaza(monkeypatch):
    monkeypatch.setenv("ADY_SIN_RED", "0")

    class RespuestaFalsa:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"contenido alterado"

    monkeypatch.setattr(datos.urllib.request, "urlopen", lambda *a, **k: RespuestaFalsa())
    with pytest.raises(datos.ErrorDescarga, match="SHA-256"):
        datos.descargar("bike_sharing")
    assert not any(datos.carpeta_cache().iterdir())


def test_auto_cae_a_la_muestra_con_aviso():
    with pytest.warns(UserWarning, match="muestra"):
        df = datos.cargar_bank_marketing()
    assert df.attrs["origen"] == "muestra"
    assert df.attrs["licencia"] == "CC BY 4.0"
    assert df.shape[1] == 21
    assert "duration" in df.columns


def test_origen_uci_sin_red_no_cae_a_la_muestra():
    with pytest.raises(datos.ErrorDescarga):
        datos.cargar_bank_marketing(origen="uci")


def test_origen_invalido():
    with pytest.raises(ValueError):
        datos.cargar_bank_marketing(origen="kaggle")


def test_muestra_bank_conserva_lo_que_ensena_el_caso():
    df = datos.cargar_bank_marketing(origen="muestra")
    assert df.duplicated().sum() > 0, "la muestra debe conservar duplicados exactos reales"
    assert (df["pdays"] == 999).mean() > 0.9
    assert (df["default"] == "unknown").any()
    assert set(df["y"]) == {"no", "yes"}


def test_muestra_adult_trae_faltantes_como_texto():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = datos.cargar_adult()
    assert len(df) == 8000
    assert (df["workclass"] == "?").any()
    assert df["native_country"].nunique() > 30


def test_pinguinos_y_bike():
    p = datos.cargar_pinguinos()
    assert p.shape == (344, 8)
    assert p["sex"].isna().sum() == 11
    b = datos.cargar_bike_sharing()
    assert len(b) == 731
    assert pd.api.types.is_datetime64_any_dtype(b["dteday"])
