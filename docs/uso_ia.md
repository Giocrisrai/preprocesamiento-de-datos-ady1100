# Uso responsable de asistentes de IA en ADY1100

Los asistentes de código (chat o integrados en el editor) son herramientas legítimas del
trabajo con datos. En este curso **se permite usarlos** con tres condiciones: que entiendas lo
que entregas, que lo verifiques y que lo declares.

## Qué se permite

- Pedir explicaciones de un error, de una función o de un concepto.
- Generar un primer borrador de código que luego revisas, ejecutas y corriges.
- Pedir alternativas ("¿de qué otra forma podría codificar esta variable?") y compararlas.
- Mejorar la redacción de un texto que ya escribiste tú.

## Qué no se permite

- Entregar código o texto que no puedes explicar en la defensa oral.
- Pegar datos personales o confidenciales en un servicio externo.
- Presentar como propias cifras que no ejecutaste en tu notebook.
- Usar asistentes durante las pruebas individuales, salvo indicación explícita.

## Lo que hay que verificar siempre en código generado

Los asistentes repiten patrones antiguos y frecuentes en internet. En preprocesamiento, los
errores típicos son exactamente los que este curso enseña a evitar:

| Revisa | Señal de alarma |
|---|---|
| Fuga de información | `fit` o `fit_transform` sobre todo el conjunto antes de partir; imputar, escalar o codificar fuera del `Pipeline` |
| Codificación | `LabelEncoder` aplicado a variables (es para el objetivo); orden alfabético en variables ordinales |
| Faltantes | `dropna()` sin diagnóstico; no detectar faltantes disfrazados (`"?"`, `"unknown"`, `999`) |
| Atípicos | LOF u otros métodos de distancia sin escalar; borrar filas por cada variable |
| Evaluación | métricas en el conjunto de entrenamiento; exactitud con clases desbalanceadas; validación aleatoria en datos ordenados por tiempo |
| Versiones | APIs eliminadas (`sparse=` en `OneHotEncoder`, `distplot`, `DataFrame.append`); `select_dtypes("object")` que en pandas 3 no encuentra columnas de texto |
| Gráficos | `plt.` suelto en vez de `fig, ax`; ejes truncados en barras; paletas no accesibles |

El notebook 10 incluye un ejercicio de auditoría de código generado: es el tipo de revisión que
se espera en cada entrega.

## Cómo declararlo

Al final de cada entrega agrega una sección **"Uso de IA"** con:

1. Herramienta y fecha.
2. Para qué la usaste (dos o tres líneas, no la conversación completa).
3. Qué corregiste o descartaste de lo que propuso, y cómo lo verificaste (test, autoverificación,
   comparación de métricas).

No declarar un uso evidente se trata como falta a la integridad académica. Declararlo no
descuenta puntaje: lo que se evalúa es la calidad y la justificación de tus decisiones, y la
defensa oral es donde se comprueba la autoría.
