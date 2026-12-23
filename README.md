# ADY1100 · Preprocesamiento de Datos — material para estudiantes

Notebooks, datos y funciones de apoyo de la asignatura **ADY1100 Preprocesamiento de Datos**
(Ingeniería en Informática mención Ciencia de Datos), semestre **2027-1**.
Autor: **Giocrisrai Godoy Bonillo**.

[![CI](https://github.com/Giocrisrai/preprocesamiento-de-datos-ady1100/actions/workflows/ci.yml/badge.svg)](https://github.com/Giocrisrai/preprocesamiento-de-datos-ady1100/actions/workflows/ci.yml)

En el curso aprendes a dejar un conjunto de datos listo para *machine learning* sin engañarte:
describir, detectar atípicos, medir asociación, graficar con honestidad y preparar datos
(faltantes, escalamiento, codificación, ingeniería de características) **dentro de un
pipeline que aprende solo del entrenamiento**. Todos los ejemplos usan datos reales de
licencia abierta.

## Cómo se trabaja un notebook

Cada notebook trae explicaciones, ejemplos resueltos y ejercicios marcados con **TODO**. Después
de cada TODO hay una celda de **autoverificación** (no la modifiques): falla con un mensaje
orientador hasta que tu respuesta está bien. Que pase significa que la parte mecánica está
correcta; la interpretación la escribes tú y se conversa en clase.

Las soluciones no se publican en este repositorio.

## Abrir en Google Colab

1. Abre el notebook en la tabla de abajo y pulsa el botón **Abrir en Colab** de su primera
   celda.
2. Ejecuta la celda de preparación. Clona este repositorio dentro de Colab, instala solo lo que
   falte y, si Colab trae pandas 2.x, activa el comportamiento de pandas 3 (Copy-on-Write y
   dtype `str`).
3. Guarda tu trabajo con *Archivo → Guardar una copia en Drive*: Colab no guarda cambios en
   este repositorio.

## Trabajar en tu computador con uv

Necesitas [git](https://git-scm.com/) y [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/Giocrisrai/preprocesamiento-de-datos-ady1100.git
cd preprocesamiento-de-datos-ady1100
uv sync                      # instala Python 3.13 y las versiones exactas de uv.lock
uv run jupyter lab           # abre la carpeta notebooks/
```

Para recibir cambios publicados durante el semestre: `git pull` (si modificaste un notebook,
trabaja en una copia con otro nombre para no tener conflictos).

## Trabajar con Docker

Solo necesitas [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows, macOS
o Linux) y esta carpeta en tu computador. No hay que instalar Python.

```bash
docker compose up --build
```

Abre en el navegador el enlace que empieza con `http://127.0.0.1:8888/lab?token=` que aparece en
la terminal. Lo que guardes queda en tu carpeta. Para terminar, Ctrl+C. Para las pruebas:

```bash
docker compose run --rm curso pytest
```

Si el puerto 8888 está ocupado, define `PUERTO=8889` antes del comando (en PowerShell,
`$env:PUERTO=8889`) y cambia también el número en el enlace. JupyterLab solo acepta conexiones de tu computador y pide
el token: no lo desactives.

## Mapa de notebooks

| Notebook | Unidad | Indicador (paráfrasis) | Datos | Semanas |
|---|---|---|---|---|
| [01 Estadística descriptiva](notebooks/01_alumno_descriptiva.ipynb) | EA1 | **IL1.1** Describir con medidas de centro, dispersión y posición para responder al negocio | Palmer Penguins | 1–2 |
| [02 Valores atípicos](notebooks/02_alumno_atipicos.ipynb) | EA1 | **IL1.2** Detectar atípicos y decidir su tratamiento resguardando la integridad | Wine (UCI) | 3 |
| [03 Correlación y asociación](notebooks/03_alumno_correlacion.ipynb) | EA1 | **IL1.3** Medir asociación entre variables y decidir con contexto y ética | Breast Cancer (UCI), Penguins | 4 |
| [04 Elegir y construir gráficos](notebooks/04_alumno_graficos.ipynb) | EA2 | **IL2.1** Elegir el gráfico según datos y pregunta · **IL2.2** Construirlo con Matplotlib y seaborn | Penguins, Bike Sharing | 6–8 |
| [05 Comunicar con ética](notebooks/05_alumno_comunicar_con_etica.ipynb) | EA2 | **IL2.3** Presentar gráficos persuasivos, honestos y accesibles | Bike Sharing | 9–10 |
| [06 Datos faltantes](notebooks/06_alumno_faltantes.ipynb) | EA3 | **IL3.1** Identificar y tratar faltantes para que los datos sirvan al modelo | Penguins, Adult (UCI) | 12 |
| [07 Escalamiento](notebooks/07_alumno_escalamiento.ipynb) | EA3 | **IL3.2** Escalar variables numéricas para algoritmos sensibles a la escala | Wine | 13 |
| [08 Codificación](notebooks/08_alumno_codificacion.ipynb) | EA3 | **IL3.3** Codificar categóricas según su naturaleza y el proyecto | Adult (UCI) | 14 |
| [09 Ingeniería de características](notebooks/09_alumno_ingenieria.ipynb) | EA3 | **IL3.4** Crear variables nuevas y demostrar que aportan | Bike Sharing (UCI) | 15 |
| [10 Pipeline y contratos de datos](notebooks/10_alumno_pipeline_validacion.ipynb) | EA3 | **IL3.1–IL3.4** integrados: pandera + `ColumnTransformer` + validación + auditoría de código de IA | Adult (UCI) | 16 |
| [11 Caso semestral](notebooks/11_alumno_caso_bank_marketing.ipynb) | Caso | **IL1.1–IL3.4**: duplicados, centinelas, `"unknown"`, fuga por `duration`, validación temporal | Bank Marketing (UCI) | 5, 11, 16–18 |
| [12 Polars y DuckDB (opcional)](notebooks/12_opcional_polars_duckdb.ipynb) | — | Extensión de IL1.1: consultas perezosas y SQL | Bank Marketing | libre |

El notebook 12 es de profundización: no tiene TODO y es para quien quiera ir más allá.

Evaluaciones: EP1 20 % (semana 5), EP2 40 % (semana 11), EP3 15 % (semana 16) y EP4 25 %
(semana 17) forman el 60 % de la nota; la evaluación final (EFT, semana 18) vale 40 %.

## Caso semestral

Durante el semestre trabajas en equipo sobre el conjunto abierto **UCI Bank Marketing**: un
banco quiere decidir a quién llamar antes de marcar el número, y tu equipo debe entregarle
datos limpios, documentados y sin fugas, y una estimación honesta de cuánto ayuda un modelo.
El enunciado, las etapas y los criterios de calidad están en
[`docs/caso_semestral.md`](docs/caso_semestral.md); el notebook de trabajo es el
[11](notebooks/11_alumno_caso_bank_marketing.ipynb).

Uso de asistentes de IA (qué se permite, qué revisar y cómo declararlo):
[`docs/uso_ia.md`](docs/uso_ia.md).

## Datos sin conexión

Penguins y Bike Sharing vienen en [`datos/muestras/`](datos/muestras/); Wine y Breast Cancer
vienen con scikit-learn. Bank Marketing y Adult se descargan de UCI la primera vez y quedan en
caché. Sin internet, los cargadores usan una muestra incluida en el repositorio y lo avisan.
Para forzar la muestra (por ejemplo, en un laboratorio sin red): variable de entorno
`ADY_SIN_RED=1`. Fuentes, licencias y citas: [`datos/README.md`](datos/README.md).

## Estructura

```
notebooks/        notebooks del curso (NN_alumno_*) y uno opcional (NN_opcional_*)
src/preprocesa/   funciones de apoyo que usan los notebooks (con tests)
datos/            muestras pequeñas de licencia abierta y su README
docs/             caso semestral y política de uso de IA
tests/            pytest de las funciones de apoyo y de los notebooks
```

## Licencias

- Material (texto, notebooks, documentación): [CC BY-NC-SA 4.0](LICENSE).
- Código (`src/`, `tests/`): [MIT](LICENSE-CODE).
- Datos: cada conjunto conserva su licencia original (CC0 o CC BY 4.0); ver
  [`datos/README.md`](datos/README.md).
