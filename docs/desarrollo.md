# Desarrollo

## Cómo está hecho

`Anima-Studio.ipynb` se genera: **no lo edite a mano**. Tiene una portada (`PORTADA.md`) y una celda (`launch_colab.py`) que lleva dentro la aplicación comprimida, con su huella SHA-256. Por eso funciona solo, sin leer este repositorio.

Al ejecutarse, la celda extrae la aplicación en `/content/anima-studio` y crea dos entornos separados: el de la interfaz y el del entrenador. Los captions automáticos y la búsqueda de duplicados usan un tercero, que se instala la primera vez que se necesitan.

| Archivo | Contenido |
|---|---|
| `empaquetar.py` | Genera el cuaderno. `FILES` lista lo que se incluye |
| `launch_colab.py` | Plantilla de la celda: instalación, Drive y acceso. No es un comando local |
| `ui.py`, `style.css`, `*.js`, `themes.py` | Interfaz de Gradio, estilos y temas |
| `studio.py` | Proyectos y supervisión de los trabajos |
| `planning.py`, `presets/`, `rhythm.py`, `lr_curves.py` | Presets, cálculo de steps y curva del learning rate |
| `trainer.py`, `run_trainer.py`, `speedup.py`, `backend.py` | Configuración, ejecución e instalación del entrenador |
| `dataset.py`, `maker.py`, `fetcher.py`, `comparer.py` | Dataset, descargas y duplicados |
| `captioner.py`, `autocaption.py` | Captions automáticos |
| `keeper.py`, `recipes.py`, `downloads.py` | Copia en Drive, configuración exportable y descarga de modelos |
| `GUIA.md` | Guía técnica, que también se ve dentro de la aplicación |
| `tests/` | Pruebas |

## Probar en local

Con Python 3.12 o posterior:

```text
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (Linux y macOS)
python -m pip install -r requirements-ui.txt
python -m unittest discover -s tests
python ui.py
```

La interfaz queda en `127.0.0.1` y guarda los proyectos de prueba en `demo-data/`, junto a la carpeta del repositorio. En local no se entrena, no se conecta Drive y no se publica ningún enlace. Las pruebas no necesitan GPU, así que no sustituyen una ejecución real en Colab.

## Publicar una versión

1. Haga los cambios y pase las pruebas.
2. Añada la versión al principio de la lista de cambios de `PORTADA.md` y actualícela en el README, en **Estado**.
3. Genere el cuaderno, siempre con el mismo nombre, porque el botón **Abrir en Colab** depende de él:

   ```text
   python empaquetar.py Anima-Studio.ipynb
   ```

4. Pase otra vez las pruebas. `tests/test_notebook.py` falla si el cuaderno no corresponde al código.
5. Confirme el código y el cuaderno en el mismo commit, y etiquete la versión:

   ```text
   git add -A
   git commit -m "V1-21: …"
   git tag -a V1-21 -m "V1-21"
   git push --follow-tags origin main
   ```

El botón abre la nueva versión en cuanto llega a `main`. Para volver a una anterior, abra en GitHub el cuaderno de su etiqueta.

## A tener en cuenta

- **Archivos nuevos:** añádalos a `FILES` en `empaquetar.py` o no llegarán a Colab.
- **Dependencias de la interfaz:** están en `requirements-ui.txt` y también en `launch_colab.py`. Cambie las dos.
- **Finales de línea:** `.gitattributes` evita que Git los cambie, para que el cuaderno salga igual en cualquier sistema.
- **El fork del entrenador está fijado:** `REVISION`, en `backend.py`, indica la revisión de [67372a/sd-scripts](https://github.com/67372a/sd-scripts) que se instala, y `FORK_PACKAGES` la de otros cuatro paquetes del mismo autor. Para actualizarlo, cambie los cinco valores por el último commit de cada rama que pida su `requirements.txt`, compruebe que no haya añadido otro paquete `git+https` y haga un entrenamiento corto en Colab antes de publicar. Los paquetes de PyPI no están fijados: siguen los rangos de ese archivo.
- **Nunca suba** datasets, LoRA, tokens, cookies ni un cuaderno con la salida de una ejecución. `.gitignore` cubre los casos habituales.
- **Si cambia el nombre o el dueño del repositorio,** actualice el enlace del botón en el README.
