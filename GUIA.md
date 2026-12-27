# Guía técnica de entrenamiento de estilo con Anima

Esta guía propone un punto de partida controlado para LoRAs de estilo sobre Anima Base mediante el fork de `sd-scripts` del cuaderno. Los presets son **hipótesis iniciales**, no parámetros validados en Colab o en una T4. El resultado depende del dataset, del commit del fork, del modo de caché y de los flags reales que ejecuta el entrenamiento. Antes de una corrida extensa, conviene confirmar esos elementos y realizar una comparación pequeña.

## Objetivos y síntomas

- **Filtración de contenido (drift):** personajes, objetos, fondos o composiciones del conjunto aparecen aunque el prompt no los solicite.
- **Estilo débil:** se conserva el contenido pedido, pero no se reproducen de manera consistente los rasgos visuales compartidos por las referencias.

Ambos síntomas pueden coexistir. Aumentar epochs o rank sin auditar captions y composición puede reforzar la filtración en lugar de resolverla.

## Preparación del dataset y captions

En **Dataset → Automático**, probar **Solo la imagen abierta** con varias imágenes representativas antes de procesar el lote. [PixAI](https://huggingface.co/pixai-labs/pixai-tagger-v1.0) parte de 0.17 para etiquetas generales; [WD EVA02 2026 Canary](https://huggingface.co/ashen-sensored/wd-eva02-tagger-2026-canary) parte de 0.61. Cambiar de modelo restablece su umbral. Revisar los nombres propios y las etiquetas de estilo: corregir identidades falsas y excluir los rasgos que deba aprender el trigger, sin borrar la descripción del contenido recurrente. Los captions se editan en Colab; el original de Drive no cambia.


1. Trabajar con 50–200 imágenes que representen el estilo buscado. Eliminar duplicados, variantes casi idénticas, imágenes dañadas, marcas de agua y referencias que no correspondan al objetivo.
2. Revisar el balance de sujetos, objetos, encuadres, paletas, fondos y técnicas. Si la mayoría de las referencias muestra el mismo personaje en el mismo plano, hay poca evidencia para distinguir el estilo de ese contenido.
3. Mantener un pequeño conjunto de evaluación separado del entrenamiento. Debe incluir sujetos y escenas presentes y ausentes del dataset.
4. Asignar un token de activación único, por ejemplo `estilo_xqv`, y usarlo de manera constante en todas las captions. No incluir nombres de personajes u objetos recurrentes dentro de ese token.
5. Describir en cada caption el contenido visible que cambia: sujeto, rasgos, acción, ropa, encuadre, fondo y medio si puede identificarse. No inventar detalles ni repetir descripciones largas idénticas en todo el corpus.
6. No eliminar todas las etiquetas de contenido para evitar la filtración: el modelo podría asociar ese contenido al token de estilo. Tampoco añadir etiquetas ambiguas o irrelevantes.
7. Verificar manualmente una muestra de captions, sus nombres de archivo y la extensión que consume el trainer. Anima admite en su documentación tags tipo Danbooru, lenguaje natural y combinaciones; conviene elegir un formato consistente con el preprocesamiento real del fork.

### Ejemplos de caption

Ejemplo de tags:

```text
estilo_xqv, 1girl, short silver hair, looking over shoulder, loose blue coat, rainy alley, medium shot, muted teal palette, textured ink lines
```

Ejemplo en lenguaje natural:

```text
estilo_xqv. Una joven de pelo plateado corto mira por encima del hombro y lleva un abrigo azul holgado. Plano medio en un callejón lluvioso, con paleta verde azulada apagada y líneas de tinta con textura visible.
```

No combinar ambos ejemplos para una misma imagen. Utilizar una convención por corpus y asegurar que los sujetos u objetos recurrentes se describan fuera del token de estilo.

## Presets incluidos y diferencias

Los JSON mantienen campos del cuaderno y exponen `resolution` como entero: 512, 640, 768 o 1024. `how_many` representa **epochs**, porque `preferred_unit` es `Epochs`; no representa el número de imágenes. `preset(name, images)` ajusta `num_repeats` y epochs por tamaño del conjunto. Las exposiciones aproximadas para batch 1, sin acumulación, son:

| Estilo | 50 imágenes | 100 imágenes | 200 imágenes | Diferencia de partida |
| --- | --- | --- | --- | --- |
| Ilustración | 4 × 8 = 1,600 | 2 × 10 = 2,000 | 1 × 12 = 2,400 | Rank 32, alpha 32 y resolución 768. |
| Anime | 4 × 7 = 1,400 | 2 × 10 = 2,000 | 1 × 13 = 2,600 | Rank 32, alpha 32, resolución 768 y LR 2e-5. |
| Pintura | 4 × 8 = 1,600 | 2 × 9 = 1,800 | 1 × 12 = 2,400 | Rank 32 y LR 1.5e-5 como hipótesis de menor intensidad. |
| 3D | 4 × 6 = 1,200 | 2 × 8 = 1,600 | 1 × 11 = 2,200 | Rank/alpha 16 y resolución 640 como punto inicial más acotado. |

Las cifras son `imágenes × repeats × epochs` y sirven para comparar magnitudes, no para predecir calidad. Las diferencias entre estilos son heurísticas explícitas, no conclusiones empíricas. Si no existe evidencia local, no deben interpretarse como una jerarquía de estilos ni como valores óptimos.

El model card de Anima indica usar Anima-Base para entrenar LoRAs, sugiere comenzar con LR 2e-5 para rank 32 y advierte que el LLM adapter no debería entrenarse porque puede degradar conocimiento del modelo. El [fork define el argumento del adaptador](https://github.com/67372a/sd-scripts/blob/main/library/anima_train_utils.py). Anima Studio usa `--llm_adapter_lr 0` y no pide a la red LoRA que lo entrene. El perfil también fija en cero el LR de Qwen3 y entrena solo el DiT. Son dos decisiones distintas: el adaptador transforma las representaciones de texto y no es el propio encoder. El launcher registra la revisión y comprueba las opciones disponibles.

## Estimador de steps y diferencias con el trainer

El estimador presenta la fórmula solicitada y redondea batches incompletos hacia arriba:

```text
raw sin redondear = imágenes × repeats × epochs / batch_size
steps por epoch   = ceil(ceil(imágenes × repeats / batch_size) / acumulación)
steps totales     = steps por epoch × epochs
```

`raw` conserva el cálculo decimal de la fórmula simple. `weighted_images` sustituye `imágenes × repeats` por la suma `n × repeats` de subsets personalizados. `max_steps`, cuando se especifica, reemplaza el total derivado de epochs. La acumulación reduce el número de optimizer steps estimado; por ello el total se calcula desde el valor redondeado de cada epoch, no solo desde `raw`.

Las bandas de la interfaz son **orientativas y locales**, no límites publicados ni validados: 50–99 imágenes → 1,000–4,000; 100–149 → 1,500–5,000; 150–200 → 2,000–6,000. Fuera de ese rango no se propone una banda. El warning solicita revisar la configuración; no demuestra que el entrenamiento vaya a fallar.

El trainer real puede diferir debido a buckets por resolución, descarte de lotes incompletos, repeats distintos por carpeta, filtros de imágenes, subdatasets y comportamiento de gradient accumulation. Comparar el estimado con los logs reales de `sd-scripts` en un ensayo pequeño. El log es la evidencia de steps efectivos; esta calculadora no lo sustituye.

## Diagnóstico de filtración de contenido

1. **Auditar asociaciones.** Revisar si los sujetos u objetos recurrentes están descritos en captions y si aparecen junto al token de estilo en casi todas las imágenes. Un token único no separa estadísticamente conceptos si el conjunto carece de variedad.
2. **Corregir el corpus.** Reducir duplicados y equilibrar sujetos, planos y fondos. Cuando el dataset no contiene diversidad suficiente, limitar el alcance esperado del LoRA o reunir referencias nuevas es más fiable que aumentar entrenamiento.
3. **Congelar el LLM adapter.** Confirmar en el commit real del fork cómo se desactiva y comprobar el comando generado. No asumir equivalencia entre un flag genérico de text encoder y el adapter específico de Anima.
4. **Comprobar token y prompts.** Evaluar el token de estilo con sujetos y escenas no presentes en el entrenamiento. Mantener prompts, seeds y peso del LoRA iguales entre comparaciones.
5. **Inspeccionar checkpoints.** Si el drift empeora en checkpoints tardíos, comparar versiones tempranas y tardías. Probar menos epochs o una LR menor como experimentos separados, no como cambios simultáneos.
6. **Regularización.** No hay aquí una receta universal verificada para este fork y dataset. Solo probarla si el fork admite un método compatible y se puede medir; documentar las imágenes de clase y el cambio exacto.

## Diagnóstico de estilo débil

1. **Verificar objetivo y datos.** Confirmar Anima-Base y captions que registren rasgos observables compartidos: trazo, textura, formas, paleta o iluminación. No confundir la estética neutra del modelo base con un fallo del LoRA.
2. **Asegurar activación.** El token único debe figurar de forma consistente en las captions de entrenamiento. Probar prompts con y sin token, con el mismo seed y configuración de inferencia.
3. **LR.** El punto de referencia publicado para rank 32 es 2e-5. Es un inicio informado por el model card, no una garantía para cualquier fork o modo de caché. Si el efecto es débil, verificar primero carga de checkpoints y flags; luego probar un cambio pequeño de LR.
4. **Rank y alpha.** Los presets comienzan en rank/alpha 32 para ilustración, anime y pintura; 3D usa 16/16 como hipótesis de capacidad más acotada. Comparar 16 contra 32 con el resto fijo. Más rank puede memorizar contenido y no compensa captions deficientes. Cambiar alpha por separado y registrar cómo escala el trainer y el peso usado en inferencia.
5. **Epochs y repeats.** Ambos multiplican exposición. Utilizar checkpoints intermedios y detener la comparación cuando aumente la reproducción de objetos o escenas no solicitados, aunque el loss siga bajando.
6. **Optimizer y scheduler.** AdamW y cosine con warmup 0.05 son defaults explícitos para una comparación simple; no valores certificados por Anima. Mantenerlos fijos al variar captions, LR, rank o duración. AdamW8bit solo debe seleccionarse tras verificar que existe y funciona en el runtime.
7. **Regularización y dropout.** No activar por intuición. Los presets dejan shuffle de tags y dropout en cero para hacer el comportamiento más reproducible y evitar aleatorizar captions con embeddings cacheados. Si el pipeline requiere otro valor, revisar la compatibilidad con su caché y comparar en una corrida aislada.

## Protocolo de comparación controlada

1. Guardar una copia inmutable del dataset, captions, JSON, checkpoint base, commit del fork y comando generado. Registrar GPU, configuración de caché y fecha.
2. Preparar seis prompts fijos: tres con contenido ausente del entrenamiento, uno con contenido conocido y dos con variaciones de encuadre o paleta. Mantener seed, resolución, sampler, steps, CFG y peso LoRA constantes. Guardar también la salida sin LoRA como control.
3. Ejecutar el preset base y guardar checkpoints intermedios. Registrar steps, loss, uso de memoria y errores; el loss no reemplaza la evaluación visual.
4. Cambiar una variable a la vez. Por ejemplo, comparar LR 1.5e-5 con 2e-5 y luego regresar al baseline antes de comparar rank. No atribuir un resultado a un factor cuando cambiaron varios.
5. Puntuar de 1 a 5 la similitud de estilo, aparición no solicitada de contenido, fidelidad al prompt y diversidad entre escenas. Elegir el checkpoint equilibrado, no necesariamente el de menor loss.
6. Registrar resultados negativos y límites. Una comparación en una T4 no establece que los valores sean óptimos para otras GPUs o versiones del fork.

## Referencias primarias

- [Model card de circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima): versión base, recomendaciones de fine-tuning, captions y licencia.
- [Fork 67372a/sd-scripts](https://github.com/67372a/sd-scripts): identidad del fork y sus añadidos. Confirmar las opciones contra la rama/commit ejecutada por Colab.

## Primera prueba en una T4

1. Con 100 imágenes de ilustración, aplicar el preset: 2 repeats, 10 epochs, batch 1, 2.000 actualizaciones previstas. Para comprobar la instalación primero, cambiar **Límite por** a **Steps** y **Cantidad** a 3. Ese archivo no es una evaluación del estilo. Volver a aplicar el preset antes de la ejecución completa.
2. Comparar el modelo base sin LoRA y los checkpoints de las épocas 2, 4, 6, 8 y 10. Para conservarlos, ajustar **Guardar cada N epochs** a 2 y **Conservar últimas N epochs** a 10 desde el inicio. Mantener el mismo sampler, semilla, CFG, resolución y peso de inferencia.
3. Usar tres escenas ausentes del dataset y una habitual. Ejemplos de control: `a green ceramic teapot on a wooden shelf, no people`; `a snow-covered observatory under a clear night sky`; `a yellow tram crossing a bridge, wide shot`. Probar cada escena con y sin el trigger, en tres semillas. El trigger no funciona como interruptor: una LoRA cargada puede modificar el resultado aunque se omita la palabra.
4. Anotar por imagen: sujeto correcto (sí/no), elemento del dataset no solicitado (sí/no), parecido de línea, luz y textura (0–2 por rasgo). Si a igual parecido aumenta la filtración, conservar el checkpoint anterior. Si ninguna época transmite el estilo pero el contenido es correcto, comprobar primero que la LoRA está aplicada. Después ensayar un único cambio: aumentar 10–20 % las actualizaciones o comparar LR 2e-5 con 2.5e-5, nunca ambas cosas a la vez.

**Regularización.** Reequilibrar antes de añadir imágenes genéricas. Por ejemplo, si hay 80 retratos repetitivos y 20 paisajes, separar las carpetas y probar `{"retratos":1,"paisajes":2}` reduce la fracción de retratos de 80 % a 67 % sin borrar archivos. Recalcular las épocas para comparar presupuestos similares. No incluir imágenes de validación ni de otro estilo en subcarpetas de dataset: se entrenan como ejemplos normales, no como preservación de clase. La interfaz no agrega una pérdida de prior de forma automática.

**Rank y alpha.** La [red LoRA nativa](https://github.com/67372a/sd-scripts/blob/main/networks/lora_anima.py) escala por alpha/rank. Con 32/32 el factor es 1 y con rank 32 y alpha 16 es 0,5. Para medir capacidad manteniendo el factor, comparar 16/16 contra 32/32. No extrapolar esta regla a todas las variantes de LyCORIS.

**Si la memoria se agota.** Desactivar muestras, usar FP16 mixto y batch 1, bajar de 768 a 640 o 512 y mantener las cachés compatibles. Si sigue faltando memoria, elegir **Velocidad → Ahorrar VRAM** en **Red y precisión** o probar intercambio de bloques en CPU, que ralentiza el entrenamiento. Si se modifican imágenes o captions entre ensayos, comprobar que se regeneran las cachés correspondientes. El número de steps real aparece en el registro; por ejemplo, con 100 imágenes × 2 × 15 / 3 la fórmula produce 1.000, el redondeo por epoch estima 1.005 y la acumulación de 2 produce 510 antes de considerar buckets.
