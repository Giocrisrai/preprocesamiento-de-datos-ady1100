"""Funciones auxiliares de ADY1100 Preprocesamiento de Datos (Duoc UC, 2027-1).

Módulos:

- :mod:`preprocesa.datos`: carga de datasets abiertos con caché y SHA-256.
- :mod:`preprocesa.entorno`: pandas 3 (Copy-on-Write, dtype ``str``) también en Colab.
- :mod:`preprocesa.outliers`: IQR, z-score robusto (MAD), LOF/Isolation Forest con escalado.
- :mod:`preprocesa.asociacion`: V de Cramér, punto-biserial, pares correlacionados.
- :mod:`preprocesa.graficos`: paleta Okabe-Ito, estilo del curso, texto alternativo.
- :mod:`preprocesa.preparacion`: ``ColumnTransformer`` a prueba de fugas.
- :mod:`preprocesa.ingenieria`: discretización segura y rasgos de fecha.
- :mod:`preprocesa.validacion`: esquemas pandera.
- :mod:`preprocesa.evaluacion`: validación aleatoria vs temporal.
"""

__version__ = "2027.1.0"
