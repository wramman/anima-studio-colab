# Primeros pasos

De abrir el cuaderno a tener un LoRA de prueba. Use un proyecto nuevo la primera vez.

## 1. Iniciar la sesión

1. [Abra el cuaderno en Colab](abrir-en-colab.md).
2. En **Entorno de ejecución → Cambiar tipo de entorno**, elija una GPU T4. La sesión consume su cuota o sus unidades de cómputo desde que se conecta, no desde que empieza a entrenar.
3. Ejecute la celda y autorice Google Drive en cuanto Colab lo pida. La instalación continúa mientras tanto.
4. Abra el enlace que aparece destacado en la consola. El usuario es **anima** y la clave está junto al enlace. Es nueva en cada ejecución.

La interfaz se abre antes de que termine de instalarse el entrenador. Puede crear el proyecto y escribir captions mientras tanto; si pulsa **Iniciar entrenamiento** antes de tiempo, un aviso se lo dice.

Mantenga la celda en ejecución: si la detiene, se cierra la interfaz.

## 2. Crear el proyecto

En **1. Proyecto**:

1. Escriba un nombre, por ejemplo `tinta-bosque`, y pulse **Abrir o crear proyecto**. Con el mismo nombre volverá a abrirlo otro día.
2. Elija el **Modelo base**. Un LoRA solo sirve para la familia con la que se entrenó. Si duda, vea [qué modelo elegir](entrenamiento.md#modelo-base).
3. Escriba el **Trigger de estilo**: una palabra inventada que activará el LoRA, por ejemplo `tinta_xqv`. Es opcional y no se añade sola a los captions.

Use un proyecto por estilo o personaje, y no abra el mismo en dos sesiones a la vez.

## 3. Añadir las imágenes

En **2. Dataset**, arrastre las imágenes y pulse **Importar a Colab**. Si ya tiene captions, súbalos en el mismo lote, con el mismo nombre que su imagen: `bosque_01.png` y `bosque_01.txt`.

- Formatos: JPEG, PNG, WEBP y BMP, hasta 48 MB por archivo.
- Para un estilo, 50 a 200 imágenes variadas son un buen comienzo.
- Si no tiene imágenes, **Crear dataset** las descarga. Vea [Dataset y captions](dataset-y-captions.md#crear-un-dataset).

> [!TIP]
> Para no perder el trabajo si Colab se desconecta, active la copia en Drive: **Crear dataset → Mi dataset**, avance hasta el paso 4 y marque **Guardar el dataset en Drive**.

## 4. Escribir los captions

Cada imagen necesita un texto que la describa. Lo más rápido es **Captions → Automático**, dejar marcado **Poner el trigger al inicio** y pulsar el botón **Describir**. Después, revise el resultado en **Una imagen**.

La barra de arriba indica cuántas están listas, sin caption y sin trigger. El entrenamiento no empieza mientras falte alguno.

![Sección Captions con la barra de recuento y el editor de una imagen](imagenes/captions.png)

## 5. Aplicar un preset

En **1. Proyecto**, elija **Ilustración**, **Anime**, **Pintura** o **3D** y pulse **Aplicar preset**. Ajusta los repeats y las epochs al número de imágenes, así que hágalo con el dataset completo y repítalo si añade más.

**Presupuesto de steps** muestra el total previsto.

## 6. Hacer una prueba corta

Antes de un entrenamiento largo, compruebe que todo funciona:

1. En **Ajustes principales**, ponga **Límite por** en **Steps** y **Cantidad** en **3**.
2. Pulse **Validar sin GPU**. Revisa los datos y la configuración, sin descargar modelos.
3. Pulse **Iniciar entrenamiento**. La primera vez descarga el modelo base, de varios GB.
4. Compruebe en **Registro en vivo** que llega al step 3 sin errores.

Esos tres pasos no enseñan nada al LoRA: no juzgue el estilo con ellos. Como el límite es por steps, el archivo de prueba queda solo en Colab.

## 7. Entrenar de verdad

1. Vuelva a pulsar **Aplicar preset**, para recuperar el límite por epochs.
2. Si quiere ver imágenes de prueba, active **Ajustes avanzados → Guardado y muestras → Generar muestras** e incluya el trigger en el prompt. Usa más memoria.
3. Pulse **Iniciar entrenamiento** y siga el **Registro en vivo**.

Cada epoch llega a su Drive al terminar, en `Loras/<proyecto>/output/`. Vea [Resultados y Drive](resultados-y-drive.md).

## 8. Elegir el mejor

El último archivo no siempre es el mejor. Pruebe varias epochs con la misma semilla y los mismos prompts, incluida alguna escena que no esté en su dataset. La [guía técnica](../GUIA.md) explica cómo compararlas y qué cambiar si el estilo queda débil o se cuela contenido del dataset.

Al acabar, desconecte la sesión en Colab para no seguir gastando GPU.
