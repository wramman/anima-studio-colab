# Anima Studio

Entrene LoRA de estilo y de personaje con **Anima**, **SDXL**, **Illustrious** o **NoobAI** desde el navegador, en una GPU de Google Colab. Todo ocurre en una interfaz web: preparar las imágenes, escribir los captions, ajustar el entrenamiento y seguirlo en vivo.

## Para empezar

1. En **Entorno de ejecución → Cambiar tipo de entorno**, elija una GPU. El cuaderno está pensado para la T4.
2. Ejecute la celda de abajo y autorice Google Drive cuando Colab lo pida.
3. Abra el **enlace público** que aparece destacado en la consola y entre con el usuario y la clave que lo acompañan.

La clave es nueva en cada ejecución. Queda escrita en la salida de la celda, así que borre esa salida antes de compartir el cuaderno.

## Qué puede hacer

| | |
|---|---|
| **Dataset** | Descargar imágenes de muchos sitios con gallery-dl, quitar duplicadas y reducir su peso. Importar las suyas con sus captions, organizarlas en carpetas y elegir en la galería cuáles se entrenan. |
| **Captions** | Escribirlos uno a uno, aplicarlos a un grupo o generarlos con WD EVA02, PixAI, WD EVA02 2026 Canary o Florence-2. |
| **Entrenamiento** | Partir de cuatro presets, ver el cálculo de steps antes de empezar y seguir el registro en vivo. |
| **Modelos** | Usar Anima, SDXL Base 1.0, Illustrious XL 1.0 o NoobAI XL, o traer un checkpoint o un LoRA de Civitai o Hugging Face. |
| **Configuración** | Exportar los ajustes en JSON o TOML, importarlos en otra sesión y recuperar los de cada entrenamiento desde Drive. |
| **Resultados** | Recibir en Drive un `.safetensors` por epoch, en una carpeta con el proyecto, el modelo y la fecha. |
| **Aspecto** | Modo claro y oscuro, con catorce temas. |

El dataset y los captions que edite aquí viven en el disco de Colab y se pierden al cerrar la máquina, salvo que active **Guardar el dataset en Drive** en **Crear dataset**. Si las imágenes ya estaban en Drive, sus captions sí vuelven allí. Drive recibe siempre los LoRA, las muestras de cada epoch y la configuración de cada entrenamiento.

<details>
<summary><font color="#8b929a" size="2">Cambios por versión</font></summary>
<font color="#8b929a" size="2"><small>
<p><b>V1-22</b><br>
• «Conservar últimas N epochs» se aplica también en Drive. Con 0 se conservan todas.<br>
• Al repetir los captions de un dataset, cada texto se actualiza junto a su imagen, sin crear la carpeta .archive.</p>
<p><b>V1-21</b><br>
• El entrenador y los paquetes de su autor se instalan siempre en la misma revisión, para que un cambio externo no rompa el cuaderno.<br>
• Los captions de un dataset que ya estaba en Drive se guardan también allí, junto a sus imágenes. Al terminar, el mensaje dice dónde quedaron.<br>
• Si un caption cambia mientras trabaja el modelo, ya no se pierde el resto del lote. Repetirlo con una página desactualizada tampoco falla.<br>
• Cada entrenamiento deja su configuración en la carpeta de sus LoRA antes de empezar. Si se detiene sin guardar ningún LoRA y vuelve a iniciarlo, se actualiza.</p>
<p><b>V1-20</b><br>
• El recuento de captions es ahora una barra partida: listas, sin caption y sin trigger.<br>
• La barra avanza en vivo con los captions automáticos y queda a la vista junto al registro.</p>
<p><b>V1-19</b><br>
• El progreso de los captions automáticos sube al inicio de «Captions», con las últimas imágenes descritas, y sigue a la vista mientras trabaja.<br>
• Botón «Configuración de entrenamiento»: exporta los ajustes en JSON o TOML y los importa arrastrando el archivo, tras mostrar qué cambia.<br>
• Cada entrenamiento guarda su configuración en Drive al empezar.</p>
<p><b>V1-18</b><br>
• Ajuste «Velocidad» para Anima, en «Red y precisión». En «Automática», usa la VRAM libre para tardar menos por step sin cambiar lo que aprende el LoRA.<br>
• Cada entrenamiento con Anima mide sus primeros steps y anota en el registro el tiempo antes y después.</p>
<p><b>V1-17</b><br>
• Entrena también sobre SDXL Base 1.0, Illustrious XL 1.0 y NoobAI XL, en sus versiones eps y v-pred.<br>
• «Modelo base» pasa a la columna Proyecto. Cada familia muestra solo sus ajustes y pone sus valores de partida.<br>
• Reconoce si un checkpoint propio es de Anima, de SDXL o v-pred.<br>
• A 1024 px, las imágenes altas o anchas ya no se recortan a un cuadrado.</p>
<p><b>V1-16</b><br>
• CAME, AdamW8bitKahan y rex vuelven a funcionar, sin descargas extra. Emosens también: su autor lo había retirado del repositorio.<br>
• Optimizadores nuevos: RMSProp, Compass, LPFAdamW, DAdaptAdaGrad, DAdaptAdan, RAdamScheduleFree y AdamWScheduleFree.<br>
• Schedulers nuevos: cosine_warm_restarts y adafactor.<br>
• «full fp16» se rechaza con los optimizadores que acaban en NaN o no aprenden con esa precisión.</p>
<p><b>V1-15</b><br>
• La curva se actualiza también antes de abrir un proyecto, y su altura cambia con el learning rate.<br>
• Las flechas de los campos decimales avanzan en pasos pequeños. Antes, un clic llevaba el learning rate a 1.</p>
<p><b>V1-14</b><br>
• «Optimizador y ritmo» sale de «Ajustes avanzados» y tiene su propia sección, con la curva del learning rate. Se dibuja sin usar la GPU.<br>
• El learning rate pasa de «Ajustes principales» a esa sección.</p>
<p><b>V1-13</b><br>
• El dataset y sus captions se pueden guardar en Drive y vuelven al abrir el proyecto en otra sesión.<br>
• El resultado de «Reducir y guardar» se ve desde el inicio y sus barras se llenan con el cálculo.<br>
• El modelo para captions se elige otra vez en una lista desplegable.</p>
<p><b>V1-12</b><br>
• Ventana «Crear dataset», en cuatro pasos: descargar con gallery-dl, curar, reducir el peso y guardar.<br>
• También cura y reduce las imágenes que ya están en el proyecto.<br>
• «Captions» y «Ajustes principales» tienen su propio contenedor. Pie de página con la autoría.</p>
<p><b>V1-11</b><br>
• Los modelos de captions quedan siempre a la vista, para cambiar de uno a otro.<br>
• La certeza mínima se muestra con dos decimales.<br>
• Lista de cambios plegable.</p>
<p><b>V1-10</b><br>
• Esta portada, con descripción y lista de cambios.<br>
• El enlace público aparece destacado en la consola, junto al usuario y la clave. Ya no se crea un archivo de texto.<br>
• Pantalla de acceso centrada, con el tema elegido.<br>
• Configuración en una ventana central. Los botones de modo y de configuración son círculos en la esquina inferior derecha.<br>
• Indicador de carga al abrir un proyecto, importar imágenes o volver a leer el dataset.</p>
<p><b>V1-9</b><br>
• Tema Drácula azul en claro y oscuro, tema Bosque y los temas de Gradio.<br>
• Tokens de Civitai y Hugging Face, y descarga de modelos por enlace.<br>
• Galería y ajustes avanzados plegables, con animaciones suaves.<br>
• Carpeta de las epochs con el formato <code>proyecto_ANI1B_DD-MM-AAAA</code>.</p>
<p><b>V1-8</b><br>
• El trabajo pasa al disco de Colab y Drive recibe solo los resultados de cada epoch.<br>
• Dos modelos de captions más: PixAI v1.0 y WD EVA02 2026 Canary.</p>
<p><b>V1-7</b><br>
• Galería para incluir o excluir imágenes, resoluciones predefinidas, nombre propio para el archivo y registro que sigue la última línea.</p>
<p><b>V1-6</b><br>
• Revisión de accesibilidad y diseño. Un caption sin guardar ya no se pierde.</p>
<p><b>V1-5</b><br>
• Captions automáticos y ajustes avanzados en una rejilla a todo el ancho.</p>
<p><b>V1-4</b><br>
• Los modelos se descargan en Colab y no en Drive. Cada epoch lleva su número en el nombre.</p>
<p><b>V1-3</b><br>
• Interfaz nueva, captions en varias imágenes a la vez e instalación más rápida.</p>
</small></font>
</details>
