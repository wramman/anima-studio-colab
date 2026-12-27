# Abrir el cuaderno en Colab

El repositorio es privado, así que Colab necesita permiso para leerlo. Se autoriza una vez por cuenta; después basta con el botón **Abrir en Colab** del [README](../README.md).

## La primera vez

1. Inicie sesión en GitHub con una cuenta que tenga acceso a este repositorio.
2. Abra [colab.research.google.com/github](https://colab.research.google.com/github) con su cuenta de Google.
3. Marque **Incluir repositorios privados** (*Include private repos*).
4. En la ventana que se abre, inicie sesión en GitHub y autorice a Colab. Si no aparece, permita las ventanas emergentes de Colab en el navegador.
5. Vuelva al README y pulse **Abrir en Colab**.

GitHub muestra los permisos antes de aceptar. Léalos: la autorización no se limita a este repositorio. Si prefiere no darla, use la opción sin autorización.

## Sin autorizar a Colab

1. En GitHub, abra [Anima-Studio.ipynb](../Anima-Studio.ipynb) y descárguelo con el botón **Download raw file**.
2. En [Colab](https://colab.research.google.com/), use **Archivo → Subir cuaderno** y elija el archivo.

El cuaderno lleva dentro toda la aplicación, así que no necesita nada más del repositorio. A cambio, hay que repetir la descarga con cada versión nueva.

## Qué versión se abre

El botón abre siempre la última versión de la rama `main`. Colab trabaja sobre una vista propia: lo que cambie allí no modifica el repositorio.

Si usa **Archivo → Guardar una copia en Drive**, esa copia se queda en la versión de ese día y no se actualiza. Para usar la más reciente, vuelva al botón.

## Si no se abre

| Qué ocurre | Qué hacer |
|---|---|
| Colab dice que no encuentra el cuaderno | Suele faltar la autorización. Repita los pasos de arriba y compruebe que GitHub está abierto con la cuenta que tiene acceso. |
| Ya autorizó y sigue igual | En GitHub, **Settings → Applications → Authorized OAuth Apps**, revoque el acceso de Colab y autorícelo otra vez. |
| Tiene varias cuentas de Google | La autorización vale para la cuenta con la que se dio. Compruebe cuál está activa arriba a la derecha en Colab. |
| Nada de lo anterior funciona | Use la opción sin autorización. |

## Dar acceso a otra persona

En GitHub, **Settings → Collaborators → Add people**. Esa persona tendrá que aceptar la invitación y autorizar a Colab con su propia cuenta.

Antes de compartir una copia del cuaderno ya ejecutado, borre la salida de la celda: contiene el enlace y la clave de esa sesión.

Referencia: [Using Google Colab with GitHub](https://github.com/googlecolab/colabtools/blob/main/notebooks/colab-github-demo.ipynb), de Google.
