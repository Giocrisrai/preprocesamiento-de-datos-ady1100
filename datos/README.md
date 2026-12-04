# Datos del curso

Política: solo datos con **licencia abierta y explícita**, citados. Los conjuntos de UCI se
descargan en tiempo de ejecución desde el sitio oficial (caché en `~/.cache/ady1100`,
verificación SHA-256 en `src/preprocesa/datos.py`). En `datos/muestras/` viven solo archivos
pequeños cuya licencia permite redistribuirlos, para que los notebooks corran sin red.

| Archivo / función | Conjunto | Origen | Licencia | Uso en el curso |
|---|---|---|---|---|
| `muestras/pinguinos.csv` · `cargar_pinguinos()` | Palmer Penguins (344 × 8, completo) | [allisonhorst/palmerpenguins](https://github.com/allisonhorst/palmerpenguins) `inst/extdata/penguins.csv` · SHA-256 `f204db2c…a93` | CC0 1.0 | EA1, EA2, EA3 (faltantes reales) |
| `muestras/bike_sharing_dia.csv` · `cargar_bike_sharing()` | UCI Bike Sharing, `day.csv` (731 × 16, completo) | [UCI #275](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) | CC BY 4.0 | EA2 (series reales), EA3 (fechas) |
| `cargar_bank_marketing()` | UCI Bank Marketing, `bank-additional-full.csv` (41.188 × 21) | [UCI #222](https://archive.ics.uci.edu/dataset/222/bank+marketing), zip SHA-256 `e0bf5f5d…21bb` | CC BY 4.0 | Caso semestral |
| `muestras/bank_marketing_muestra.csv.gz` | Muestra del anterior (10.314 filas) | 1 de cada 4 filas en orden temporal + todas las filas con duplicado exacto | CC BY 4.0 | Respaldo sin red |
| `cargar_adult()` | UCI Adult, `adult.data` (32.561 × 15) | [UCI #2](https://archive.ics.uci.edu/dataset/2/adult), zip SHA-256 `7537312d…21bb` | CC BY 4.0 | EA3 (codificación, faltantes `?`) |
| `muestras/adult_muestra.csv.gz` | Muestra del anterior (8.000 filas, semilla 2027) | Muestreo aleatorio simple sin reemplazo; filas en su orden original | CC BY 4.0 | Respaldo sin red |
| `sklearn.datasets.load_wine` | UCI Wine (178 × 13) | incluido en scikit-learn (sin red) | CC BY 4.0 (datos UCI), BSD-3 (scikit-learn) | EA1 (atípicos), EA3 (escalamiento) |
| `sklearn.datasets.load_breast_cancer` | Breast Cancer Wisconsin Diagnostic (569 × 30) | incluido en scikit-learn (sin red) | CC BY 4.0 (datos UCI), BSD-3 | EA1 (correlación, PCA), EA3 |

## Citas

- Horst, A. M., Hill, A. P. y Gorman, K. B. (2020). *palmerpenguins: Palmer Archipelago (Antarctica) penguin data*. R package. https://doi.org/10.5281/zenodo.3960218
- Moro, S., Rita, P. y Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
- Moro, S., Cortez, P. y Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22-31. https://doi.org/10.1016/j.dss.2014.03.001
- Becker, B. y Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20
- Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
- Aeberhard, S. y Forina, M. (1992). *Wine* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PC7J
- Wolberg, W. et al. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B

Las muestras son **derivados** de los originales (subconjunto de filas, sin otros cambios); se
indican como tales según exige CC BY 4.0.

## Qué no se incluye y por qué

- Conjuntos sin licencia clara o con datos personales identificables (por ejemplo, tablas de
  "churn" bancario con apellidos e identificadores de clientes, o rankings de deportistas
  extraídos de revistas): no se usan ni se redistribuyen.
- Libros comerciales u otro material con derechos reservados: se citan, no se copian.
- Copias de los conjuntos de UCI modificadas por terceros: siempre se baja el original.

## Regenerar las muestras

Para el curso no hace falta: las muestras ya están en `datos/muestras/`. Quien mantiene el
material las regenera con un script de mantenimiento (`herramientas/crear_muestras.py`, que
descarga los originales de UCI y no forma parte de la versión para estudiantes).
