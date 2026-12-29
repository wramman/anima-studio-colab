# Anima Studio

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wramman/anima-studio-colab/blob/main/Anima-Studio.ipynb)

Entrene LoRA de estilo y de personaje con **Anima**, **SDXL**, **Illustrious** o **NoobAI** desde el navegador, en una GPU de Google Colab. Todo ocurre en una interfaz web: preparar las imágenes, escribir los captions, ajustar el entrenamiento y seguirlo en vivo.

![Pantalla principal de Anima Studio, con las columnas Proyecto, Dataset y Entrenamiento](docs/imagenes/principal.png)

> [!IMPORTANT]
> Este repositorio es privado. El botón **Abrir en Colab** solo funciona después de [autorizar a Colab a leer sus repositorios privados](docs/abrir-en-colab.md). Se hace una vez por cuenta.

## Empezar

1. [Autorice a Colab](docs/abrir-en-colab.md), si es la primera vez, y pulse **Abrir en Colab**.
2. En **Entorno de ejecución → Cambiar tipo de entorno**, elija una GPU. El cuaderno está pensado para la T4.
3. Ejecute la celda y autorice Google Drive cuando Colab lo pida.
4. Abra el enlace público que aparece destacado en la consola y entre con el usuario **anima** y la clave que lo acompaña.
5. Siga [Primeros pasos](docs/primeros-pasos.md), que llega hasta una prueba de tres steps.

Necesita una cuenta de Google con acceso a GPU en Colab y espacio en Drive para los LoRA.

> [!WARNING]
> El dataset y los captions viven en el disco de Colab y se pierden al cerrar la máquina, salvo que active **Guardar el dataset en Drive**. Si las imágenes ya estaban en Drive, sus captions sí vuelven allí. Drive recibe siempre los LoRA, las muestras de cada epoch y la configuración de cada entrenamiento.

## Qué puede hacer

| | |
|---|---|
| **Dataset** | Descargar imágenes con gallery-dl, quitar duplicadas, reducir su peso y elegir en la galería cuáles se entrenan. |
| **Captions** | Escribirlos uno a uno, aplicarlos a un grupo o generarlos con WD EVA02, PixAI, WD EVA02 2026 Canary o Florence-2. |
| **Entrenamiento** | Partir de cuatro presets, ver el cálculo de steps antes de empezar y seguir el registro en vivo. |
| **Modelos** | Usar Anima, SDXL Base 1.0, Illustrious XL 1.0 o NoobAI XL, o traer un checkpoint o un LoRA de Civitai o Hugging Face. |
| **Configuración** | Exportar los ajustes en JSON o TOML e importarlos en otra sesión. |
| **Resultados** | Recibir en Drive un `.safetensors` por epoch, en una carpeta con el proyecto, el modelo y la fecha. |

## Documentación

| Quiero… | Documento |
|---|---|
| Abrir el cuaderno desde este repositorio privado | [Abrir en Colab](docs/abrir-en-colab.md) |
| Entrenar por primera vez | [Primeros pasos](docs/primeros-pasos.md) |
| Conseguir imágenes, curarlas y describirlas | [Dataset y captions](docs/dataset-y-captions.md) |
| Elegir el modelo base, el optimizador y los ajustes | [Entrenamiento](docs/entrenamiento.md) |
| Saber qué se guarda, dónde y cómo recuperarlo | [Resultados y Drive](docs/resultados-y-drive.md) |
| Resolver un error | [Problemas frecuentes](docs/problemas-frecuentes.md) |
| Corregir un estilo débil o un contenido que se filtra | [Guía técnica de estilo](GUIA.md) |
| Cambiar el código y generar el cuaderno | [Desarrollo](docs/desarrollo.md) |

## Estado

Versión actual: **V1-22**. Los cambios de cada versión están al final de la [portada](PORTADA.md).

La interfaz y la preparación de los entrenamientos tienen pruebas automáticas, que se ejecutan sin GPU. Falta medir en una T4 real la calidad, el tiempo y el consumo de memoria: los valores de partida son hipótesis razonadas, no resultados comprobados. Haga siempre la prueba corta de [Primeros pasos](docs/primeros-pasos.md) antes de un entrenamiento largo.

## Proyectos que usa

El entrenamiento corre sobre el fork [67372a/sd-scripts](https://github.com/67372a/sd-scripts), la interfaz sobre [Gradio](https://www.gradio.app/) y las descargas de imágenes sobre [gallery-dl](https://github.com/mikf/gallery-dl). Ninguno se incluye en este repositorio: se instalan en la máquina de Colab. Cada uno, igual que cada modelo base, tiene su propia licencia; consúltela antes de publicar un LoRA o darle un uso comercial.

© 2026 Archi Di Caprio
