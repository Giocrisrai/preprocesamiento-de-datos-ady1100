"""Carga de datasets abiertos con caché local y verificación de integridad (SHA-256).

Política del curso (ver ``datos/README.md``):

- Los conjuntos de UCI (CC BY 4.0) se **descargan en tiempo de ejecución** desde el sitio
  oficial, se guardan en una caché local y se verifican con su suma SHA-256.
- Si no hay red (por ejemplo, en la integración continua), se usa una **muestra pequeña
  versionada** en ``datos/muestras/``, permitida por la licencia (cómo se obtuvo cada una:
  ``datos/README.md``). El DataFrame devuelto indica su origen en
  ``df.attrs["origen"]`` para que nadie confunda la muestra con el conjunto completo.
- Palmer Penguins (CC0) y Bike Sharing diario (CC BY 4.0, 731 filas) viven completos en el
  repositorio porque son pequeños.

Variables de entorno:

``ADY_CACHE``
    Carpeta de caché (por defecto ``~/.cache/ady1100``).
``ADY_SIN_RED``
    Si vale ``1``, nunca se intenta descargar: se usa la caché o la muestra.
"""

from __future__ import annotations

import hashlib
import io
import os
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RAIZ_REPO = Path(__file__).resolve().parents[2]
CARPETA_MUESTRAS = RAIZ_REPO / "datos" / "muestras"


class ErrorDescarga(RuntimeError):
    """La descarga falló o el archivo no coincide con su suma SHA-256."""


@dataclass(frozen=True)
class Fuente:
    """Metadatos de un dataset descargable."""

    nombre: str
    url: str
    sha256: str
    archivo: str
    licencia: str
    cita: str


FUENTES: dict[str, Fuente] = {
    "bank_marketing": Fuente(
        nombre="UCI Bank Marketing",
        url="https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
        sha256="e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4",
        archivo="bank+marketing.zip",
        licencia="CC BY 4.0",
        cita=(
            "Moro, S., Rita, P. y Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine "
            "Learning Repository. https://doi.org/10.24432/C5K306 — Moro, S., Cortez, P. y "
            "Rita, P. (2014). A data-driven approach to predict the success of bank "
            "telemarketing. Decision Support Systems, 62, 22-31."
        ),
    ),
    "adult": Fuente(
        nombre="UCI Adult",
        url="https://archive.ics.uci.edu/static/public/2/adult.zip",
        sha256="7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
        archivo="adult.zip",
        licencia="CC BY 4.0",
        cita=(
            "Becker, B. y Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning "
            "Repository. https://doi.org/10.24432/C5XW20"
        ),
    ),
    "bike_sharing": Fuente(
        nombre="UCI Bike Sharing",
        url="https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
        sha256="b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
        archivo="bike+sharing+dataset.zip",
        licencia="CC BY 4.0",
        cita=(
            "Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository. "
            "https://doi.org/10.24432/C5W894"
        ),
    ),
}

COLUMNAS_ADULT = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]  # fmt: skip


def carpeta_cache() -> Path:
    """Carpeta de caché local (se crea si no existe)."""
    ruta = Path(os.environ.get("ADY_CACHE", Path.home() / ".cache" / "ady1100"))
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta


def sha256_de(ruta: Path) -> str:
    """Suma SHA-256 de un archivo, leída por bloques."""
    h = hashlib.sha256()
    with Path(ruta).open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def _sin_red() -> bool:
    return os.environ.get("ADY_SIN_RED", "0") == "1"


def descargar(clave: str, *, forzar: bool = False, timeout: float = 30.0) -> Path:
    """Devuelve la ruta local del archivo de ``FUENTES[clave]``, descargándolo si hace falta.

    Si el archivo ya está en caché y su SHA-256 coincide, no se descarga de nuevo. Si la
    suma no coincide (archivo corrupto o modificado en el origen) se lanza
    :class:`ErrorDescarga`: preferimos fallar a trabajar con datos distintos a los citados.
    """
    fuente = FUENTES[clave]
    destino = carpeta_cache() / fuente.archivo
    if destino.exists() and not forzar:
        if sha256_de(destino) == fuente.sha256:
            return destino
        destino.unlink()
    if _sin_red():
        raise ErrorDescarga(f"ADY_SIN_RED=1: no se descarga {fuente.nombre}.")
    temporal = destino.with_suffix(".parcial")
    try:
        peticion = urllib.request.Request(fuente.url, headers={"User-Agent": "ady1100-curso"})
        with urllib.request.urlopen(peticion, timeout=timeout) as respuesta:
            temporal.write_bytes(respuesta.read())
    except OSError as error:  # URLError, timeout, etc.
        temporal.unlink(missing_ok=True)
        raise ErrorDescarga(f"No se pudo descargar {fuente.url}: {error}") from error
    obtenido = sha256_de(temporal)
    if obtenido != fuente.sha256:
        temporal.unlink(missing_ok=True)
        raise ErrorDescarga(
            f"SHA-256 inesperado para {fuente.nombre}: {obtenido} (se esperaba {fuente.sha256})."
        )
    temporal.replace(destino)
    return destino


def _con_origen(df: pd.DataFrame, origen: str, clave: str | None = None) -> pd.DataFrame:
    df.attrs["origen"] = origen
    if clave is not None:
        df.attrs["licencia"] = FUENTES[clave].licencia
        df.attrs["cita"] = FUENTES[clave].cita
    return df


def _resolver(clave: str, origen: str, lector_completo, archivo_muestra: str) -> pd.DataFrame:
    """Aplica la política ``origen`` = ``auto`` | ``uci`` | ``muestra``."""
    if origen not in {"auto", "uci", "muestra"}:
        raise ValueError("origen debe ser 'auto', 'uci' o 'muestra'")
    if origen in {"auto", "uci"}:
        try:
            ruta = descargar(clave)
            return _con_origen(lector_completo(ruta), "uci", clave)
        except ErrorDescarga as error:
            if origen == "uci":
                raise
            warnings.warn(
                f"{error} Se usa la muestra versionada datos/muestras/{archivo_muestra}.",
                stacklevel=3,
            )
    df = pd.read_csv(CARPETA_MUESTRAS / archivo_muestra)
    return _con_origen(df, "muestra", clave)


# --------------------------------------------------------------------------------------
# Lectores de cada conjunto
# --------------------------------------------------------------------------------------


def _leer_bank_completo(ruta_zip: Path) -> pd.DataFrame:
    # El zip de UCI contiene otro zip (bank-additional.zip) con el CSV separado por ';'.
    with zipfile.ZipFile(ruta_zip) as externo:
        interno = zipfile.ZipFile(io.BytesIO(externo.read("bank-additional.zip")))
    with interno.open("bank-additional/bank-additional-full.csv") as f:
        return pd.read_csv(f, sep=";")


def cargar_bank_marketing(origen: str = "auto") -> pd.DataFrame:
    """UCI Bank Marketing (``bank-additional-full``, 41.188 filas × 21 columnas).

    Se devuelve **crudo**: los ``"unknown"`` siguen siendo texto, ``pdays=999`` sigue siendo
    un número y las filas están en el **orden temporal** original (mayo 2008 a
    noviembre 2010). Las decisiones de limpieza son parte del ejercicio, no del cargador.

    Args:
        origen: ``"auto"`` (UCI con caché y, si falla, la muestra), ``"uci"`` (solo UCI) o
            ``"muestra"`` (solo la muestra versionada, ~10 mil filas en el mismo orden).
    """
    return _resolver("bank_marketing", origen, _leer_bank_completo, "bank_marketing_muestra.csv.gz")


def _leer_adult_completo(ruta_zip: Path) -> pd.DataFrame:
    with zipfile.ZipFile(ruta_zip) as z, z.open("adult.data") as f:
        df = pd.read_csv(f, header=None, names=COLUMNAS_ADULT, skipinitialspace=True)
    return df


def cargar_adult(origen: str = "auto") -> pd.DataFrame:
    """UCI Adult (``adult.data``, 32.561 filas). Los faltantes vienen como ``"?"`` (texto).

    Igual que con Bank Marketing, el cargador **no** convierte ``"?"`` en NaN: decidirlo es
    parte de la actividad (``na_values="?"`` o ``df.replace("?", pd.NA)``).
    """
    return _resolver("adult", origen, _leer_adult_completo, "adult_muestra.csv.gz")


def _leer_bike_completo(ruta_zip: Path) -> pd.DataFrame:
    with zipfile.ZipFile(ruta_zip) as z, z.open("day.csv") as f:
        return pd.read_csv(f, parse_dates=["dteday"])


def cargar_bike_sharing() -> pd.DataFrame:
    """UCI Bike Sharing, tabla diaria (731 días, 2011-2012, Washington D.C.).

    Es pequeña, así que el archivo completo vive en ``datos/muestras/`` y no se descarga.
    """
    df = pd.read_csv(CARPETA_MUESTRAS / "bike_sharing_dia.csv", parse_dates=["dteday"])
    return _con_origen(df, "repositorio", "bike_sharing")


def cargar_pinguinos() -> pd.DataFrame:
    """Palmer Penguins (344 filas, CC0). Horst, Hill y Gorman (2020), paquete ``palmerpenguins``.

    Trae faltantes **reales** (``sex`` y medidas de dos individuos), útil para EA1 y EA3.
    """
    df = pd.read_csv(CARPETA_MUESTRAS / "pinguinos.csv")
    df.attrs["origen"] = "repositorio"
    df.attrs["licencia"] = "CC0 1.0"
    df.attrs["cita"] = (
        "Horst, A. M., Hill, A. P. y Gorman, K. B. (2020). palmerpenguins: Palmer Archipelago "
        "(Antarctica) penguin data. R package. https://doi.org/10.5281/zenodo.3960218"
    )
    return df
