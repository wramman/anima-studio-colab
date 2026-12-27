# Problemas frecuentes

Si el botón **Abrir en Colab** no abre el cuaderno, vea [Abrir en Colab](abrir-en-colab.md#si-no-se-abre).

## Al iniciar

| Mensaje o síntoma | Qué hacer |
|---|---|
| «Seleccione una GPU en Entorno de ejecución…» | La máquina no tiene GPU. Cámbiela en **Entorno de ejecución → Cambiar tipo de entorno** y repita la celda. |
| Colab no ofrece GPU | Agotó la cuota o no hay disponibles. Espere o use unidades de cómputo. Vea los [límites de Colab](https://research.google.com/colaboratory/faq.html). |
| «Drive no está montado» | Ejecute otra vez la celda y acepte todos los permisos de Drive. |
| «Paquete incompleto» | El cuaderno se modificó o se descargó a medias. Ábralo otra vez desde el repositorio. |
| Parece detenido | La instalación tarda varios minutos. La consola avisa cada 15 segundos de que el proceso sigue. |
| La página no abre o el enlace caducó | Vuelva a ejecutar la celda: tendrá un enlace y una clave nuevos, y no reinstala lo que ya estaba. Si había un entrenamiento, compruebe antes en Drive si siguen llegando epochs. |
| No acepta la clave | Use la de la última ejecución. El usuario es `anima`. |

## La instalación del entrenador falla

La interfaz sigue abierta y puede trabajar en los captions. Vuelva a ejecutar la celda: reintenta y aprovecha lo ya descargado.

Si se repite, busque en la consola la etapa que falló: **5.1** identifica el fork, **5.2** instala PyTorch y las dependencias, y **5.3** comprueba CUDA y el entrenador. Al pedir ayuda, copie la etapa y las primeras líneas del error, sin el enlace ni la clave.

## Al preparar el entrenamiento

| Mensaje | Qué hacer |
|---|---|
| «El entrenador todavía se está instalando» | Espere al aviso de la consola. Mientras tanto puede escribir captions. |
| «Faltan N captions» | Complételos o use **Captions → Automático**. |
| «El trigger indicado falta en algunos captions» | En **Varias imágenes**, use **Añadir al inicio** con el trigger y el grupo **Sin trigger**, o deje vacío el campo del trigger. |
| «Hay un caption sin guardar» | Guárdelo en **Una imagen**. |
| «Hay nombres base repetidos» | Dos imágenes comparten nombre, por ejemplo `a.png` y `a.jpg`. Cambie una. |
| «Es un checkpoint de…» | Cambie **Modelo base** a la familia que indica el mensaje. |
| «La caché de salidas del encoder no es compatible…» | Desactive **Cachear salidas del encoder de texto**, o quite la mezcla y el dropout de etiquetas. |
| «No funciona con «full fp16»» | Ponga **Precisión** en **mixed fp16**. |
| «Se están generando captions» o «La ventana «Crear dataset» está trabajando» | Comparten la máquina. Espere a que termine o deténgalo. |

## Durante el entrenamiento

| Síntoma | Qué hacer |
|---|---|
| Falta memoria (`OutOfMemoryError`) | En este orden: batch 1, sin muestras, **Velocidad → Ahorrar VRAM**, resolución 640 o 512 y **Bloques en CPU**. |
| La pérdida es `nan` | Use AdamW con **mixed fp16** y un learning rate menor. |
| Colab se desconectó | Las epochs terminadas están en Drive. Vea [Seguir en otra sesión](resultados-y-drive.md#seguir-en-otra-sesión). |
| **Detener** no dejó archivo | Es normal: solo se conservan las epochs completas. |
| No encuentro el LoRA en Drive | Con el límite por steps, el archivo final queda en Colab, en `output/` del proyecto. Descárguelo antes de cerrar. |
| Cambié los captions y el resultado es igual | Compruebe en el registro que se regeneran las cachés. |

## El resultado no convence

| Qué ve | Por dónde empezar |
|---|---|
| Aparecen personajes o fondos del dataset | [Diagnóstico de filtración de contenido](../GUIA.md#diagnóstico-de-filtración-de-contenido) |
| El estilo apenas se nota | [Diagnóstico de estilo débil](../GUIA.md#diagnóstico-de-estilo-débil) |
| El LoRA no hace nada | Compruebe que genera con un modelo de la misma familia y, con NoobAI, del mismo tipo (eps o v-pred). |

## Al descargar imágenes o modelos

- **El sitio rechaza la descarga:** algunos bloquean las direcciones de Colab o piden cuenta. Pruebe con **Datos de acceso** o con otra fuente.
- **Civitai o Hugging Face piden permiso:** pegue su token en **Configuración → Cuentas**. En Hugging Face, acepte antes las condiciones del modelo en su página.
- **«No hay espacio en el disco»:** borre modelos que no use en `models/` del proyecto o empiece en una máquina nueva.
