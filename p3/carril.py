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


def detectar_carril_bordes(img, ancho_max=ANCHO_PX):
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
THETA_DERECHA = np.deg2rad(np.arange(-80.0, 10.5, 1.0))   # rectas que bajan hacia la derecha (como la línea continua);
                                                         # las discontinuas de la izquierda tienen el sentido contrario
VOTOS_MIN = 20          # píxeles claros alineados mínimos para dar la recta por buena
PASILLO_PX = 6          # el ajuste fino sólo usa píxeles a menos de esto de la recta de Hough
FRACCION_FILAS = 0.55   # ... y de las filas de abajo (el tramo cercano manda: en las curvas la línea se dobla)
MIN_PIXELES_AJUSTE = 15
# La línea derecha corta la fila de abajo en ~0,89 (media anchuras desde el centro) con el robot centrado en el carril y
# recto, y se sale de la imagen por la derecha si el robot se acerca a la discontinua. Se centra en ese valor y se
# escala para que +-6 cm (el semiancho del carril) quepan sin saturar: 0 = centrado en el carril.
REF_CENTRADO = 0.89
ESCALA = 1.10


def detectar_linea_derecha(img, ancho_max=ANCHO_PX):
    """Posición lateral del robot en el carril según la línea continua derecha, en [-1, 1], o None si no se ve:
        0  centrado en el carril (la línea corta la fila de abajo en REF_CENTRADO)
        +  el robot está a la IZQUIERDA del centro (la línea se ve más a la derecha): hay que girar a la derecha
        -  el robot está a la derecha, cerca de la continua: hay que girar a la izquierda
    (mismo convenio de signo que obj_x: positivo = girar a la derecha). Mezcla desplazamiento lateral y rumbo.

    Hough directamente sobre los píxeles claros de la imagen umbralizada (como canny.py: media de canales > 128), sin
    Canny: una línea gruesa daría dos bordes y habría que elegir uno. Sólo se miran rectas que bajan hacia la derecha.
    Después se ajusta una recta por mínimos cuadrados a los píxeles de su pasillo en el tramo de abajo (más cercano).
    """
    g = a_binaria(img, ancho_max)
    alto, ancho = g.shape
    if g.sum() < VOTOS_MIN:
        return None
    h, theta, d = hough_line(g, theta=THETA_DERECHA)
    acum, ang, dist = hough_line_peaks(h, theta, d, num_peaks=1)
    if len(acum) == 0 or float(acum[0]) < VOTOS_MIN:
        return None
    t, r = float(ang[0]), float(dist[0])
    c, s = math.cos(t), math.sin(t)
    if abs(c) < 1e-3:
        return None
    y_fondo = alto - 1.0
    x_fondo = (r - y_fondo * s) / c                      # corte de la recta de Hough con la fila de abajo
    ys, xs = np.nonzero(g)
    cerca = np.abs(xs * c + ys * s - r) <= PASILLO_PX
    cerca &= ys >= (1.0 - FRACCION_FILAS) * alto
    if cerca.sum() >= MIN_PIXELES_AJUSTE and np.ptp(ys[cerca]) > 0.1 * alto:
        b, a = np.polyfit(ys[cerca].astype(float), xs[cerca].astype(float), 1)   # x = a + b*y
        x_fondo = a + b * y_fondo
    crudo = (x_fondo - ancho / 2.0) / (ancho / 2.0)       # media anchuras desde el centro de la imagen
    return float(np.clip((crudo - REF_CENTRADO) / ESCALA, -1.0, 1.0))


def detectar_carril_x(img, ancho_max=ANCHO_PX):
    """Entrada de carril de la red, en [-1, 1], o None. Es la que usan el simulador y el entorno oficial."""
    return detectar_linea_derecha(img, ancho_max)
