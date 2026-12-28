# Entrenamiento

- [Modelo base](#modelo-base)
- [Presets y steps](#presets-y-steps)
- [Ajustes principales](#ajustes-principales)
- [Optimizador y ritmo](#optimizador-y-ritmo)
- [Ajustes avanzados](#ajustes-avanzados)
- [Usar otro checkpoint o seguir desde un LoRA](#usar-otro-checkpoint-o-seguir-desde-un-lora)
- [Exportar e importar la configuración](#exportar-e-importar-la-configuración)

## Modelo base

Un LoRA solo sirve para la familia con la que se entrenó. Elija el modelo que usa, o piensa usar, para generar.

| Modelo | Familia | Punto de partida | Descarga |
|---|---|---|---|
| [Anima](https://huggingface.co/circlestone-labs/Anima) 1.0 Base, Preview 2 y 3 | Anima | 768 px, learning rate 0.00002, alpha 32 | Modelo, Qwen3 y VAE |
| [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | SDXL | 1024 px, 0.0001, alpha 16 | 6.9 GB y un VAE de 0.3 GB |
| [Illustrious XL 1.0](https://huggingface.co/OnomaAIResearch/Illustrious-XL-v1.0) | SDXL | igual | 6.9 GB y el mismo VAE |
| [NoobAI XL 1.1](https://huggingface.co/Laxhar/noobai-XL-1.1) (eps) | SDXL | igual | 7.1 GB y el mismo VAE |
| [NoobAI XL Vpred 1.0](https://huggingface.co/Laxhar/noobai-XL-Vpred-1.0) | SDXL, v-pred | igual | 7.1 GB y el mismo VAE |

Al cambiar de familia, la página pone esos valores y muestra solo los ajustes que esa familia usa. Los modelos se descargan en el disco de Colab, nunca en Drive; todos los proyectos de la sesión los comparten y una máquina nueva los descarga otra vez.

- **eps o v-pred:** con NoobAI, elija el mismo tipo que usa para generar. Con v-pred, los ajustes necesarios se activan solos.
- **VAE:** con SDXL se usa [sdxl-vae-fp16-fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix), porque el original falla en FP16.
- **Captions:** SDXL admite aquí hasta 225 tokens por caption. Illustrious y NoobAI esperan etiquetas de Danbooru.

## Presets y steps

**Ilustración**, **Anime**, **Pintura** y **3D** traen valores de partida y adaptan los repeats y las epochs al número de imágenes. Con SDXL conservan sus repeats y epochs, y usan la resolución, el learning rate y el alpha de su familia.

```text
steps por epoch = imágenes × repeats ÷ batch ÷ acumulación   (redondeado hacia arriba)
steps totales   = steps por epoch × epochs
```

El rango de referencia que muestra la calculadora es orientativo. El registro indica los steps reales, que pueden variar por cómo se agrupan las imágenes según su tamaño. Sin dataset, puede escribir una cantidad de imágenes para explorar.

## Ajustes principales

| Ajuste | Para qué sirve | Al empezar |
|---|---|---|
| **Repeats** | Veces que se usa cada imagen por epoch | El del preset |
| **Batch** | Imágenes por step. Más alto gasta más memoria | 1 |
| **Límite por** y **Cantidad** | Número de epochs o de steps | Epochs |
| **Rank** | Capacidad del LoRA. Más alto pesa más y puede memorizar contenido | El del preset |
| **Alpha** | Escala del LoRA. Igual al rank es neutro | El del preset |
| **Resolución** | 512, 640, 768 o 1024 px | 768 con Anima, 1024 con SDXL |

Con el límite por **steps**, el archivo final no se copia a Drive. Para un entrenamiento que quiera conservar, use **Epochs**.

## Optimizador y ritmo

![Sección Optimizador y ritmo, con la curva del learning rate](imagenes/ritmo.png)

- **Quién ajusta el LoRA:** el optimizador, con una nota sobre cada uno.
- **Con cuánta fuerza:** el learning rate, el scheduler y el warmup. La curva muestra el learning rate a lo largo del plan actual y no usa la GPU.
- **Qué se corrige:** la pérdida y el learning rate del encoder de texto.

La ruta recomendada es **AdamW** con **cosine** y **mixed fp16**, la de los presets. El resto es para comparar:

- **Prodigy, DAdaptation, DadaptAdam y DadaptLion** buscan el learning rate por su cuenta y multiplican la curva por el que encuentran.
- **RAdamScheduleFree, AdamWScheduleFree y Emosens** no siguen el scheduler elegido. AdamWScheduleFree sí usa el warmup.
- **adafactor** es un scheduler exclusivo de AdaFactor. Con los demás schedulers, AdaFactor usa el learning rate escrito.
- **rex y cosine_warm_restarts** hacen un warmup en cada ciclo, y cada ciclo empieza al 90 % del anterior.
- **CAME** tiene informes de pérdida NaN con Anima. Haga antes una prueba corta.
- **Argumentos recomendados** puede cambiar también el learning rate y el alpha.

**«full fp16»** solo se admite con Lion, SGDNesterov, AdaFactor, Compass, LPFAdamW y los de 8 bits, que no se han podido comprobar sin GPU. Con los demás, la pérdida acaba en NaN o el LoRA no aprende.

Casi todos se instalan con el entrenador. Emosens (Apache 2.0), Compass y LPFAdamW (GPL 3.0) se descargan de sus repositorios la primera vez que se eligen.

## Ajustes avanzados

| Grupo | Contiene |
|---|---|
| **Modelo y continuidad** | Checkpoint propio, LoRA inicial y adaptadores |
| **Red y precisión** | Velocidad, LoRA o LoCon, precisión, acumulación, semilla y bloques en CPU |
| **Etiquetas y caché** | Mezcla y dropout de etiquetas, volteo y cachés |
| **Ruido y módulos** | Muestreo temporal, ruido y qué partes se entrenan |
| **Guardado y muestras** | Cada cuánto se guarda y las imágenes de prueba |

- **Velocidad** (solo Anima): en **Automática** usa la VRAM libre para tardar menos por step, sin cambiar lo que aprende el LoRA. El registro anota el tiempo antes y después. Si falta memoria, elija **Ahorrar VRAM**. No actúa con **Bloques en CPU**.
- **Cachés:** la del encoder de texto exige el **LR del encoder** en 0 y no admite mezclar etiquetas ni dropout.
- **Acumulación:** simula un batch mayor, pero no reduce la memoria de cada imagen.
- **Muestras:** con Anima solo funciona el sampler **euler**. Para ver una imagen por epoch, ponga **Muestrear cada N epochs** en 1.
- **LLM adapter:** queda siempre congelado, porque entrenarlo puede degradar el modelo.

Para gastar menos memoria, en este orden: batch 1, sin muestras, **Ahorrar VRAM**, resolución 640 o 512 y, por último, **Bloques en CPU**, que ralentiza el entrenamiento.

## Usar otro checkpoint o seguir desde un LoRA

En **Configuración** (el engranaje, abajo a la derecha), **Descargar un modelo** acepta la página de un modelo de Civitai o la de un archivo `.safetensors` de Hugging Face. Lo guarda en `models/` del proyecto, en el disco de Colab, y lo deja elegido como checkpoint o como LoRA inicial. Si el sitio lo pide, pegue antes su token; vale solo para esa sesión.

- **Checkpoint propio:** en **Modelo base** elija su familia. Para un derivado de Illustrious, Pony o SDXL sirve cualquiera de SDXL; para uno v-pred, NoobAI-XL-Vpred-1.0. Si no coincide, la validación lo dice antes de empezar.
- **LoRA inicial:** carga los pesos de un archivo de `output/` o `models/` y sigue entrenando desde ahí. No recupera el optimizador, el scheduler ni la epoch.

También puede poner el archivo en `Drive/Loras/<proyecto>/models/` y escribir su ruta, por ejemplo `models/mi-modelo.safetensors`.

## Exportar e importar la configuración

El botón de la hoja, abajo a la derecha, descarga los ajustes en JSON o TOML. Para importarlos, arrastre el archivo a esa ventana: verá qué cambia antes de aplicar.

Cada entrenamiento guarda además los suyos antes de empezar, junto a sus LoRA y en `Drive/Loras/anima-studio-configuraciones/`, y aparecen en la misma ventana con el botón **Usar**.

El trigger, el nombre del archivo y los repeats por carpeta solo se recuperan con el mismo proyecto abierto. No se incluyen tokens, imágenes ni modelos.
