"""
Detección del carril a partir de la imagen de la cámara (frontal, mirando al suelo).

LO USAN A LA VEZ el simulador (follow_sim.py) y el entorno oficial (p1_environment.py): así la red recibe la misma
señal en los dos sitios. Sólo depende de numpy y scikit-image.

detectar_carril_x(img)   posición del centro del carril en [-1, 1], con signo:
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
UMBRAL = 128           # como canny.py: media de canales > 128 = fondo claro; el carril verde (media 85) queda oscuro
SIGMA = 1.0            # sigma de Canny (igual que canny.py)
N_PICOS = 6            # rectas de Hough que se consideran
COS_MIN = 0.25         # se descartan las casi horizontales (horizonte, final del carril): no son bordes laterales
SEPARACION_MIN = 0.15  # las dos rectas de borde deben cortar la fila de abajo separadas al menos esta fracción del ancho


def a_binaria(img, ancho_max=ANCHO_PX):
    """Imagen (H, W) o (H, W, 3) -> matriz booleana (True = fondo claro), reducida a ancho_max si es más ancha."""
    g = np.asarray(img)
    # sólo los 3 canales de color: con canal alfa (RGBA/BGRA) la media del verde puro subiría a 127,5, pegada al umbral
    g = g[..., :3].mean(axis=2) if g.ndim == 3 else g.astype(float)
    h, w = g.shape
    f = max(1, w // ancho_max)
    if f > 1:
        g = g[:h // f * f, :w // f * f].reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    return g > UMBRAL


def detectar_carril_x(img, ancho_max=ANCHO_PX):
    """Posición del centro del carril en [-1, 1] (+ = a la derecha del centro de la imagen), o None."""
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
