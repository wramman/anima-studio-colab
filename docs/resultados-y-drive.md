# Resultados y Drive

## Qué se guarda y dónde

| | Disco de Colab | Google Drive |
|---|---|---|
| LoRA de cada epoch | Sí | **Siempre** |
| Muestras de cada epoch | Sí | **Siempre**, si activa las muestras |
| Configuración de cada entrenamiento | Sí | **Siempre** |
| Tema elegido | No | **Siempre** |
| Imágenes | Sí | Solo con **Guardar el dataset en Drive** |
| Captions | Sí | Con esa misma opción, o si su imagen ya estaba en Drive |
| Modelos base, cachés y registros | Sí | Nunca |
| LoRA final (`-step-N`) de un entrenamiento limitado por steps | Sí | Nunca |

Lo que está solo en el disco de Colab se pierde al cerrarse la máquina. Para conservar algo más, descárguelo antes desde el panel **Archivos** de Colab: el proyecto está en `/content/anima-studio/runtime/projects/<proyecto>/`.

## Carpetas en Drive

```text
MyDrive/Loras/
├── <proyecto>/
│   ├── output/
│   │   └── <proyecto>_ANI1B_27-12-2026/
│   │       ├── <nombre>-epoch-1.safetensors
│   │       ├── <nombre>-epoch-2.safetensors
│   │       ├── configuracion.json
│   │       └── sample/
│   ├── dataset/        (si guarda el dataset en Drive o lo preparó usted allí)
│   ├── excluidas/      (igual)
│   └── .archive/       (igual)
├── anima-studio-configuraciones/
└── anima-studio-apariencia.json
```

La carpeta de cada entrenamiento lleva el proyecto, el modelo abreviado y la fecha. Por ejemplo, `ANI1B` es Anima-1.0-Base e `ILLX1` es Illustrious-XL-1.0. Un segundo entrenamiento del mismo día, proyecto y modelo termina en `_2`.

`configuracion.json` se escribe antes de empezar a entrenar. En `anima-studio-configuraciones/` queda otra copia con el nombre de la carpeta, que es la que muestra la ventana de la aplicación. Si detiene un entrenamiento antes de su primer LoRA y vuelve a iniciarlo el mismo día, usa la misma carpeta y las dos copias se actualizan. Si ya había guardado algún LoRA, el nuevo intento usa otra carpeta, para que cada LoRA conserve la configuración con la que se hizo.

**Nombre del archivo (opcional)**, en la columna Proyecto, cambia el nombre de los `.safetensors` sin cambiar el proyecto.

**Conservar últimas N epochs** se aplica en Colab y en Drive: cuando se guarda una epoch nueva, se elimina el LoRA más antiguo que sobre de ese entrenamiento. Las muestras se conservan, y los demás entrenamientos no se tocan. El valor inicial es 5; con 0 se conservan todas. Drive los envía a su papelera: allí se pueden recuperar, pero ocupan espacio hasta que la vacíe o pasen 30 días.

## Guardar el dataset en Drive

Se activa en **Crear dataset**, paso 4. Para llegar sin descargar nada: **Crear dataset → Mi dataset** y avance.

- Copia las imágenes, los captions y `excluidas/`, y repite la copia unos segundos después de cada cambio, mientras el cuaderno esté abierto.
- En Drive no se borra nada: lo que sale del dataset pasa a `.archive/`, que ocupa espacio y puede vaciar a mano.
- Al desmarcarla se detienen las copias y se queda lo que ya había.

Si nunca ha marcado ni desmarcado la opción y las imágenes ya estaban en `MyDrive/Loras/<proyecto>/dataset/`, solo se copian los captions, junto a cada imagen. Cada caption nuevo sustituye al texto que hubiera en Drive. Solo si alguien cambió ese texto en Drive con el proyecto ya abierto, el de Drive pasa antes a `.archive/`. Los captions de imágenes que solo están en Colab no se copian.

## Seguir en otra sesión

1. Abra el cuaderno, conecte Drive y escriba el mismo nombre de proyecto. Las imágenes y los captions guardados en Drive vuelven solos.
2. Pulse el botón de la hoja, abajo a la derecha, y elija **Usar** en la última configuración.
3. Para continuar un entrenamiento, escriba en **LoRA inicial** la ruta de una epoch, por ejemplo `output/<carpeta>/<nombre>-epoch-8.safetensors`. Carga los pesos, pero empieza un entrenamiento nuevo.

También puede preparar las imágenes a mano en `MyDrive/Loras/<proyecto>/dataset/` antes de abrir el proyecto.

Si solo recarga la página, la máquina y el entrenamiento siguen, pero los ajustes vuelven a su valor inicial: abra otra vez el proyecto e importe la configuración.

## Al terminar

**Liberar la GPU al finalizar con éxito** desconecta la máquina 30 segundos después de un entrenamiento correcto. Actívela solo si el dataset está en Drive o ya no lo necesita.

## Privacidad

- Autorizar Drive da acceso a todo el código que se ejecuta en la sesión, incluidas las dependencias del entrenador. Si guarda archivos sensibles, use otra cuenta.
- El enlace público pasa por la infraestructura de Gradio y está protegido por la clave. No comparta la salida de la celda.
- Los tokens de Civitai y Hugging Face y los datos de acceso de los sitios quedan solo en la memoria de la sesión.
