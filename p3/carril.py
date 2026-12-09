"""
Detección del carril a partir de la imagen de la cámara (frontal, mirando al suelo).

LO USAN A LA VEZ el simulador (follow_sim.py) y el entorno oficial (p1_environment.py): así la red recibe la misma
señal en los dos sitios. Sólo depende de numpy y scikit-image.

detectar_carril_x(img)   posición de la línea continua derecha de la carretera en la imagen, en [-1, 1], con signo
                         (detectar_linea_derecha; detectar_carril_bordes es la versión para una banda verde sobre suelo blanco):
                           0  el centro del carril está justo en el centro de la imagen
                          +   está a la derecha (hay que girar a la derecha: mismo convenio que obj_x / blob_x)
                          -   está a la izquierda
                         o None si no se ve el carril. Misma preparación que canny.py (media de canales, umbral 128,
                         Canny sigma 1) y Hough, pero usando las DOS rectas de borde del carril.

detectar_carril_canny(img)  tu canny.detectar_carril() tal cual (distancia en píxeles al centro de la imagen de la
                         recta de Hough más fuerte). Está para poder compararlas: ver la nota de abajo.

POR QUÉ NO SE USA canny.detectar_carril() DIRECTAMENTE:
  * devuelve una distancia en PÍXELES y siempre positiva, y el entorno hace np.clip(valor, -1, 1): casi siempre da 1.0
    (en el simulador: valores de 1 a 25 px), es decir, una entrada constante;
  * no tiene signo: no distingue carril a la izquierda o a la derecha;
  * la recta más fuerte de Hough es unas veces el borde izquierdo y otras el derecho, así que no varía de forma
    continua con la posición del robot;
  * falla (TypeError) cuando Hough no encuentra ninguna recta.
"""
import math

import numpy as np
from skimage import feature
from skimage.transform import hough_line, hough_line_peaks

ANCHO_PX = 80          # anchura a la que se trabaja. El simulador dibuja directamente a esta; una imagen más ancha
                       # (p. ej. 640 px) se reduce por promediado de bloques: más rápido y mismo resultado
UMBRAL = 220           # como canny.py: media de canales > 128 = fondo claro; el carril verde (media 85) queda oscuro
SIGMA = 1.0            # sigma de Canny (igual que canny.py)
N_PICOS = 6            # rectas de Hough que se consideran
COS_MIN = 0.25         # se descartan las casi horizontales (horizonte, final del carril): no son bordes laterales
SEPARACION_MIN = 0.15  # las dos rectas de borde deben cortar la fila de abajo separadas al menos esta fracción del ancho


def a_binaria(img, ancho_max=None):
    """Imagen (H, W) o (H, W, 3) -> matriz booleana (True = fondo claro), reducida a ancho_max si es más ancha."""
    if ancho_max is None:
        ancho_max = ANCHO_PX    # se lee aquí (no como valor por defecto) para que constantes.json pueda cambiarlo
    g = np.asarray(img)
    # sólo los 3 canales de color: con canal alfa (RGBA/BGRA) la media del verde puro subiría a 127,5, pegada al umbral
    g = g[..., :3].mean(axis=2) if g.ndim == 3 else g.astype(float)
    h, w = g.shape
    f = max(1, w // ancho_max)
    if f > 1:
        g = g[:h // f * f, :w // f * f].reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    return g > UMBRAL


def detectar_carril_bordes(img, ancho_max=None):
    """(Mundo de la banda verde sobre suelo blanco.) Posición del centro del carril en [-1, 1] con las dos rectas de borde."""
    g = a_binaria(img, ancho_max)
    alto, ancho = g.shape
    bordes = feature.canny(g, sigma=SIGMA)
    if not bordes.any():
        return None
    h, theta, d = hough_line(bordes)
    acum, angulos, dists = hough_line_peaks(h, theta, d, num_peaks=N_PICOS)
    y_fondo = alto - 1.0
    rectas = []
    for a, t, r in zip(acum, angulos, dists):
        c = math.cos(t)
        if abs(c) < COS_MIN:
            continue
        # columna en la que la recta corta la fila de abajo (aunque caiga fuera de la imagen)
        rectas.append((float(a), (r - y_fondo * math.sin(t)) / c))
    if len(rectas) < 2:
        return None
    rectas.sort(key=lambda p: -p[0])                    # el acumulador es entero SIN signo: pasar a float antes de ordenar
    base = rectas[0][1]                                 # la recta más fuerte
    otras = [x for _, x in rectas[1:] if abs(x - base) > SEPARACION_MIN * ancho]
    if not otras:
        return None
    centro = 0.5 * (base + otras[0])                    # punto medio de las dos rectas en la fila de abajo
    return float(np.clip((centro - ancho / 2.0) / (ancho / 2.0), -1.0, 1.0))


def detectar_carril_canny(img):
    """canny.detectar_carril() tal cual, devolviendo None en vez de fallar si no hay ninguna recta."""
    from canny import detectar_carril
    try:
        return float(detectar_carril(img))
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Carretera de RoboboSim: asfalto oscuro, línea CONTINUA a la derecha, discontinua a la izquierda.
# El seguidor va entre las dos. Se usa sólo la continua: está siempre y es una recta larga.
# --------------------------------------------------------------------------- #
FILA_INICIO = 0.62      # el ajuste usa sólo las filas de abajo (el tramo cercano): ahí la línea es casi recta aunque haya curva
ALTO_MIN = 0.25         # la línea continua es un trazo LARGO: alto mínimo (fracción del alto) de un componente para serlo.
                        # Las rayas de la discontinua, los carteles y las manchas pequeñas quedan fuera
RELLENO_MAX = 0.55      # y DELGADO: área / (alto x ancho) de su caja. La mancha del guía es compacta (~1); la línea, ~0,15
COL_MIN = 0.30          # centro de gravedad a la derecha de esta fracción del ancho
MIN_FILAS = 6           # filas de abajo con línea necesarias para dar la medida por buena
# La línea derecha corta la fila de abajo en ~0,89 (media anchuras desde el centro) con el robot centrado en el carril y
# recto, y se sale de la imagen por la derecha si el robot se acerca a la discontinua. Se centra en ese valor y se
# escala para que +-6 cm (el semiancho del carril) quepan sin saturar: 0 = centrado en el carril.
REF_CENTRADO = 0.80     # <- CENTRADO DEL CARRIL. La red mantiene la entrada cerca de 0, es decir, la medida cruda cerca de este valor.
                        #    Si el robot real va demasiado a la DERECHA, SUBE este valor (~ +0,15 por cada cm que lo quieras mover a la
                        #    izquierda); si va a la izquierda, bájalo. Para medirlo: fotograma del robot centrado ->
                        #    `python carril.py fotograma.png` y poner aquí el valor "crudo" que imprime.
ESCALA = 1.1          # sensibilidad (no tocar: sólo cambia cuánto reacciona la red)


def detectar_linea_derecha(img, ancho_max=None):
    """Posición lateral del robot en el carril según la línea continua derecha, en [-1, 1], o None si no se ve:
        0  centrado en el carril (la línea corta la fila de abajo en REF_CENTRADO)
        +  el robot está a la IZQUIERDA del centro (la línea se ve más a la derecha): hay que girar a la derecha
        -  el robot está a la derecha, cerca de la continua: hay que girar a la izquierda
    (mismo convenio de signo que obj_x: positivo = girar a la derecha). Mezcla desplazamiento lateral y rumbo.

    1) Se busca la línea continua entre los trazos claros de la imagen umbralizada: es el más grande de los que son
       largos (ALTO_MIN) y delgados (RELLENO_MAX) y están a la derecha. Así no se confunde con las rayas de la
       discontinua (cortas), con el guía (compacto) ni con la línea fina exterior (menos área).
    2) Medición LOCAL: se ajusta una recta a los centros de ese trazo en las filas de abajo y se mira dónde corta la
       fila inferior (puede caer fuera de la imagen, así que no satura). Una recta global de Hough no vale en las
       curvas, donde la línea es un arco: sus picos eran flojos y a veces ganaba una recta falsa.
    """
    crudo = medir_crudo(img, ancho_max)
    if crudo is None:
        return None
    return float(np.clip((crudo - REF_CENTRADO) / ESCALA, -1.0, 1.0))


def medir_crudo(img, ancho_max=None):
    """Dónde corta la línea continua derecha la fila de abajo, en media anchuras desde el centro de la imagen (1 = borde
    derecho), o None. Es la medida SIN referencia: para calibrar REF_CENTRADO con una imagen del robot centrado."""
    from scipy import ndimage as ndi
    g = a_binaria(img, ancho_max)
    alto, ancho = g.shape
    etiquetas, n = ndi.label(g, structure=np.ones((3, 3)))
    if n == 0:
        return None
    mejor, area_mejor = None, 0
    for i, caja in enumerate(ndi.find_objects(etiquetas), start=1):
        h = caja[0].stop - caja[0].start
        w = caja[1].stop - caja[1].start
        if h < ALTO_MIN * alto:
            continue
        pix = etiquetas[caja] == i
        area = int(pix.sum())
        if area / float(h * w) > RELLENO_MAX:
            continue
        ys, xs = np.nonzero(pix)
        if xs.mean() + caja[1].start < COL_MIN * ancho:
            continue
        if area > area_mejor:
            mejor, area_mejor = (etiquetas == i), area
    if mejor is None:
        return None
    filas, centros = [], []
    for y in range(int(FILA_INICIO * alto), alto):
        cols = np.nonzero(mejor[y])[0]
        if len(cols):
            filas.append(y)
            centros.append(cols.mean())
    if len(filas) < MIN_FILAS:
        return None
    pend, orig = np.polyfit(np.array(filas, dtype=float), np.array(centros, dtype=float), 1)   # x = orig + pend * y
    x_fondo = orig + pend * (alto - 1.0)
    return float((x_fondo - ancho / 2.0) / (ancho / 2.0))    # media anchuras desde el centro de la imagen


def detectar_carril_x(img, ancho_max=None):
    """Entrada de carril de la red, en [-1, 1], o None. Es la que usan el simulador y el entorno oficial."""
    return detectar_linea_derecha(img, ancho_max)


if __name__ == "__main__":
    # python carril.py fotograma.png [...]: imprime la medida cruda y la entrada de la red de cada imagen.
    import sys
    from PIL import Image
    for ruta in sys.argv[1:]:
        im = np.asarray(Image.open(ruta).convert("RGB"))
        crudo = medir_crudo(im)
        if crudo is None:
            print(f"{ruta}: no se ve la línea continua derecha")
        else:
            print(f"{ruta}: crudo = {crudo:+.3f} entrada de la red = {detectar_carril_x(im):+.3f} (si el robot estaba centrado en el carril: REF_CENTRADO = {crudo:.3f})")