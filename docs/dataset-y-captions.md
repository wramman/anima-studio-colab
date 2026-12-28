# Dataset y captions

- [Crear un dataset](#crear-un-dataset)
- [Carpetas y repeats](#carpetas-y-repeats)
- [Galería](#galería)
- [Captions automáticos](#captions-automáticos)
- [Captions en varias imágenes a la vez](#captions-en-varias-imágenes-a-la-vez)
- [Editar una imagen](#editar-una-imagen)

## Crear un dataset

**Crear dataset** abre una ventana de cuatro pasos. Puede cerrarla mientras descarga: el trabajo sigue y el progreso aparece también en **Registro en vivo**.

![Ventana Crear dataset, en el paso Fuente](imagenes/crear-dataset.png)

### 1. Fuente

Elija Danbooru, Gelbooru, Safebooru, Pixiv, DeviantArt u otro sitio y escriba las etiquetas, o pegue un enlace de cualquier [sitio compatible con gallery-dl](https://github.com/mikf/gallery-dl/blob/master/docs/supportedsites.md). **Mi dataset** pasa directamente a curar las imágenes que ya están en el proyecto.

**Datos de acceso** admite la clave del sitio y un archivo `cookies.txt`. Quedan solo en la memoria de la sesión. Pixiv exige un refresh token, que se obtiene en su propio computador con `gallery-dl oauth:pixiv`.

### 2. Descargar

Fije el máximo de imágenes y el lado mínimo. Se descartan vídeos, animaciones, archivos dañados e imágenes pequeñas. Puede sumar descargas de varias fuentes. Nada entra al dataset hasta el último paso.

Las publicaciones con etiquetas de contenido sexual con menores se omiten siempre.

### 3. Curar

**Buscar duplicados** compara las imágenes con [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32), conserva la más grande de cada grupo y desmarca las demás. **Parecido mínimo** cambia el resultado al instante; entre 0.97 y 0.99 suele bastar.

El modelo mira el conjunto de la escena, así que puede confundir variantes de un mismo dibujo: compruebe el resultado con **Revisar**. Pulse una imagen para incluirla o quitarla. La primera búsqueda tarda más, porque instala el mismo entorno que usan los captions automáticos. No funciona durante un entrenamiento.

### 4. Reducir y guardar

Convierte PNG y BMP a JPEG y reduce a la mitad las que pesan más de 2 MB, sin bajar de 1024 px en el lado corto. Un archivo solo se sustituye si el resultado pesa menos. Con muchas imágenes, el peso final que se muestra es una estimación.

Aquí está también **Guardar el dataset en Drive**, que vale para todo el proyecto. Vea [cómo funciona la copia](resultados-y-drive.md#guardar-el-dataset-en-drive).

Las imágenes descargadas se guardan sin caption. En **Mi dataset**, las que quite pasan a `excluidas/` y los originales de las reducidas a `.archive/`, con sus captions.

Respete los derechos de autor y las condiciones de cada sitio. Algunos bloquean las direcciones de Colab.

## Carpetas y repeats

Se entrenan la carpeta principal (**Raíz**) y un nivel de subcarpetas. En **Carpetas y archivos** puede crearlas, mover imágenes y archivarlas. Todo lo que esté en una subcarpeta se entrena: no guarde ahí imágenes de prueba ni de otro estilo.

**Repeats por carpeta** da más peso a unas que a otras. Es un objeto JSON; las carpetas que no aparezcan usan el valor general y la raíz se escribe con un punto:

```json
{"retratos": 1, "paisajes": 2}
```

Aplicar un preset borra estos valores, así que escríbalos después.

**Volver a leer el dataset** actualiza la página si cambió archivos por fuera, en el disco de Colab.

## Galería

**Galería** muestra todas las imágenes del proyecto y la casilla de cada una decide si entra al entrenamiento. Pulse una imagen para ampliarla con su caption y pase a la siguiente con los botones o las flechas del teclado.

Excluir una imagen la mueve, con su caption, a `excluidas/`. No se borra nada y los steps se recalculan solos. No se puede cambiar durante un entrenamiento ni mientras se generan captions.

## Captions automáticos

En **Captions → Automático** un modelo describe las imágenes y guarda los textos.

| Modelo | Escribe | Para | Certeza inicial |
|---|---|---|---|
| [WD EVA02 Large v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) | Etiquetas de Danbooru | Anime e ilustración. Buena primera opción. | 0.35 |
| [PixAI Tagger v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0) | Etiquetas por categoría | Umbrales separados para personajes, estilo y franquicia. | 0.17 |
| [WD EVA02 2026 Canary](https://huggingface.co/ashen-sensored/wd-eva02-tagger-2026-canary) | Etiquetas de Danbooru | Anime. | 0.61 |
| [Florence-2 Large](https://huggingface.co/florence-community/Florence-2-large) | Frases en inglés, en tres longitudes | Fotos y estilos realistas. | No usa |

1. Elija el modelo y, en **Qué imágenes describir**, **Solo la imagen abierta**, para probar.
2. Ajuste **Certeza mínima**: más baja añade etiquetas dudosas; más alta deja solo las seguras. No compare las puntuaciones de un modelo con las de otro.
3. Escriba en **Etiquetas que no quiere** las que deba aprender el trigger, por ejemplo las que nombran el estilo.
4. Cambie a **Las que no tienen caption** y pulse el botón **Describir**.
5. Revise los textos. Los modelos confunden a veces personajes, género y detalles.

Los textos se guardan juntos al terminar, y el mensaje final dice si están también en Drive. Vea [qué se guarda y dónde](resultados-y-drive.md#qué-se-guarda-y-dónde). **Detener y guardar lo terminado** conserva lo ya descrito y **Deshacer último lote** lo revierte. La primera vez se instala un entorno propio y se descarga el modelo en el disco de Colab. No funciona a la vez que un entrenamiento, porque comparten la GPU.

PixAI ejecuta código de su propio repositorio, fijado a una revisión concreta, con acceso a la máquina de Colab y al Drive montado.

## Captions en varias imágenes a la vez

En **Captions → Varias imágenes**:

1. Escriba el texto: una etiqueta, varias o una frase. **Usar el trigger** lo copia desde la columna Proyecto.
2. Elija qué hacer con él:

   | Opción | Resultado |
   |---|---|
   | **Añadir al inicio** | Lo pone delante. Las etiquetas que ya existan se mueven al inicio, sin repetirse. Útil para el trigger. |
   | **Añadir al final** | Agrega solo las etiquetas que falten. |
   | **Reemplazar todo** | Borra el caption anterior. |
   | **Quitar etiquetas** | Elimina las indicadas. |
   | **Una línea por imagen** | Reparte un grupo de captions en el orden de la lista. Exige tantas líneas como imágenes. |

3. Elija el grupo: todas, sin caption, sin trigger o una a una. También puede filtrar por parte del nombre del archivo.
4. Revise la vista previa, con el antes y el después, y pulse **Aplicar**.

**Deshacer último lote** restaura los textos anteriores y respeta los captions que haya editado después.

No deje el mismo caption completo en todas las imágenes. Use el lote para el trigger y las etiquetas comunes, y describa en cada una lo que cambia. La [guía técnica](../GUIA.md#preparación-del-dataset-y-captions) lo explica con ejemplos.

## Editar una imagen

En **Una imagen**, escriba el texto y pulse **Guardar caption**, o **Guardar y avanzar** para pasar a la siguiente. Mayús + Intro hace lo mismo que este último. Un caption sin guardar no se pierde al cambiar de imagen: un aviso le pide guardarlo.
