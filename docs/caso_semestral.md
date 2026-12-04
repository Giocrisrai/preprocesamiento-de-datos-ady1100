# Caso semestral: priorizar llamadas de una campaña bancaria

Caso propio del curso ADY1100 (2027-1), construido sobre el conjunto abierto **UCI Bank
Marketing** (Moro, Rita y Cortez, 2014; CC BY 4.0). Notebook de trabajo:
[`notebooks/11_alumno_caso_bank_marketing.ipynb`](../notebooks/11_alumno_caso_bank_marketing.ipynb).

## Escenario

Un banco minorista de Portugal realizó campañas telefónicas entre mayo de 2008 y noviembre de
2010 para ofrecer depósitos a plazo. Cada llamada quedó registrada con datos del cliente
(edad, ocupación, estado civil, educación, créditos), del contacto (medio, mes, día, duración),
del historial con campañas anteriores y del contexto económico del momento (tasa Euribor,
empleo, índices de precios y confianza). La variable `y` indica si el cliente contrató.

La gerencia comercial quiere **decidir a quién llamar antes de marcar el número**. Tu equipo
(2–3 personas) es responsable de que los datos lleguen al modelo limpios, documentados y sin
trampas, y de entregar una estimación **honesta** de cuánto puede ayudar un modelo.

## Datos

- Archivo: `bank-additional-full.csv` (41.188 filas × 21 columnas, separador `;`).
- Se obtiene con `preprocesa.datos.cargar_bank_marketing()`: descarga desde UCI, caché local y
  verificación SHA-256. Sin red, usa una muestra versionada de 10.314 filas en el mismo orden.
- Cita obligatoria en toda entrega: Moro, S., Cortez, P. y Rita, P. (2014). *A data-driven
  approach to predict the success of bank telemarketing*. Decision Support Systems, 62, 22–31.

## Lo que el caso esconde (y que el equipo debe descubrir y documentar)

| Tema | Qué hay en los datos | Pregunta que debe responder el equipo |
|---|---|---|
| Duplicados | filas idénticas | ¿cuántas, qué se hace y por qué importa al partir? |
| Centinelas | `pdays = 999` significa "nunca contactado" | ¿cómo se representa sin contaminar promedios ni escalas? |
| Faltantes disfrazados | `"unknown"` en seis columnas | ¿categoría propia o faltante? decidir con evidencia, columna por columna |
| Fuga de información | `duration` solo se conoce al terminar la llamada | ¿cuánto "rinde" y por qué no puede usarse? |
| Tiempo | filas ordenadas por fecha; la tasa de éxito cambia mucho entre años | ¿qué validación refleja el uso real del modelo? |
| Variables de contexto | indicadores macro cambian en bloque con el tiempo | ¿describen al cliente o al período? |
| Ética | edad, estado civil, situación crediticia | ¿qué uso sería injusto o invasivo? |

## Entregables por etapa

### Etapa 1 — Exploración (semana 5, apoya EP1)
Notebook con: contrato de datos (pandera), tabla de calidad (duplicados, centinelas,
`"unknown"`), resumen descriptivo por grupos relevantes, atípicos de `campaign` y `age` con su
decisión justificada, y asociación con el objetivo usando la medida correcta para cada tipo de
variable.

### Etapa 2 — Comunicación visual (semana 11, EP2)
Un informe en notebook y una presentación grabada para la gerencia. Cada gráfico debe:
responder una pregunta escrita en su título, usar el tipo adecuado al dato, ser accesible
(paleta apta para daltonismo, texto alternativo) y no exagerar (ejes, ventanas temporales,
escalas). Incluir un gráfico que muestre el cambio de la tasa de éxito en el tiempo.
**Calidad sobre cantidad:** no hay mínimo de gráficos; cada uno debe justificar su lugar.

### Etapa 3 — Preprocesamiento reproducible (semana 17, EP4)
Un `Pipeline` de scikit-learn que reciba el DataFrame crudo y entregue la matriz para el
modelo, con: tratamiento de duplicados y centinelas antes de partir, imputación/codificación/
escalamiento dentro del pipeline, al menos dos variables nuevas justificadas, y una
**comparación medida** (línea base vs. pipeline, con y sin cada decisión importante) usando
validación temporal. Defensa oral individual de las decisiones.

### Etapa 4 — Retrospectiva (semana 18, EFT)
Informe final y defensa: qué se hizo bien, qué se corrigió y por qué, con el experimento de
fuga (`duration`) y el contraste entre validación aleatoria y temporal como evidencia central.
Incluir una ficha del modelo (*model card*) de una página: datos, exclusiones, validación,
limitaciones y usos no recomendados.

## Criterios de calidad (propios, orientados a evidencia)

Cada criterio se demuestra con una salida del notebook, no con una afirmación.

1. **Trazabilidad:** cada decisión de limpieza aparece escrita y con la cifra que la motiva.
2. **Sin fugas:** nada se ajusta fuera del pipeline; `duration` y cualquier variable posterior
   a la decisión quedan fuera; se audita `n_samples_seen_` o equivalente.
3. **Validación honesta:** la cifra comunicada viene de una validación que respeta el tiempo, y
   se reporta su variabilidad.
4. **Gráficos íntegros:** mensaje explícito, ejes honestos, accesibles, con fuente.
5. **Reproducibilidad:** el notebook corre de principio a fin con `uv sync` o en Colab, con
   semillas fijas.
6. **Responsabilidad:** se discuten atributos sensibles y se declara el uso de asistentes de IA
   según [`docs/uso_ia.md`](uso_ia.md).

## Preguntas de ejemplo para la defensa

- Si la gerencia ve 0,93 de AUC en otro informe, ¿qué le respondes?
- ¿Qué cambiaría en tu pipeline si mañana llegan datos de 2011?
- Muéstrame en tu código dónde se aprende la mediana que usas para imputar.
- ¿Por qué `"unknown"` en `default` no es lo mismo que un NaN?
- ¿Qué gráfico tuyo podría malinterpretarse y cómo lo evitaste?
