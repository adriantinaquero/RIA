#!/usr/bin/env python3
"""
Robobo guía para la RoboboCity real (RIA, práctica 1).

Conduce el Robobo por su carril con la cámara y reproduce las configuraciones del
guía de RoboboSim: C1 (crucero 10/10), C2 (crucero 10/40), C3 (variable 10/40)
y C4 (variable con paradas 10/40).

Usa la calibración guardada en guia_config_opencv.json, que se hace una vez con el
cuaderno guia_real_carril_opencv.ipynb. No hay que calibrar nada para usarlo.

Instalación (una vez):
    pip install robobopy robobopy-videostream opencv-python numpy

Uso:
    python guia_robobo.py --ip 10.113.26.150 --perfil C3
    python guia_robobo.py --ip ... --perfil C2 --duracion 120 --semilla 7
    python guia_robobo.py --ip ... --comprobar      # sin moverse: ¿ve bien el carril?
    python guia_robobo.py --ip ... --recentrar      # rehace las referencias en una recta
    python guia_robobo.py --ip ... --odometria C1   # plan B, sin cámara
    python guia_robobo.py --simulado --perfil C3    # sin robot, para probar el script

Colocar el robot en su carril, al principio de una recta, antes de arrancar.
Ctrl+C para parar en cualquier momento.
"""
import argparse
import json
import math
import random
import shutil
import sys
import time
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

USAR_ROBOT_FALSO = False
CFG = {}
rob = video = reloj = None



# ======================================================================
# Parámetros por defecto (los valores reales vienen del JSON)
# ======================================================================
CONFIG_POR_DEFECTO = {
    # --- Robot ---------------------------------------------------------
    'radio_rueda_m': 0.0275,     # radio de rueda: medirlo si hay dudas
    'via_m': 0.10,               # distancia entre las dos ruedas

    # --- Motores (sección 1) -------------------------------------------
    # Relación entre la orden de robobopy (-100..100) y la velocidad real:
    #   v [m/s] = pendiente * (unidad - unidad_cero)
    'pendiente_izq': 0.0040, 'unidad_cero_izq': 5.0,
    'pendiente_der': 0.0040, 'unidad_cero_der': 5.0,

    # --- Cámara (sección 2) --------------------------------------------
    'tilt': 100,                 # 5..105; 75 es la posición central
    'ancho_proceso': 320,        # la imagen se reduce a este ancho antes de buscar líneas
    'alto_imagen': 240,          # alto de la imagen reducida (se mide en la sección 2)

    # --- Detección de líneas (sección 3) --------------------------------
    'umbral_brillo': 170,        # 0..255: brillo mínimo de un píxel de línea
    'saturacion_max': 70,        # 0..255: color máximo (las líneas blancas tienen poco)
    'lineas_oscuras': False,     # True si las líneas son oscuras sobre fondo claro
    'roi_desde': 0.45,           # se ignora la imagen por encima de esta fracción del alto
    'n_filas': 16,               # filas de la imagen donde se buscan puntos de las líneas
    'banda_filas': 2,            # filas por encima y por debajo que se suman a cada una
    'ancho_min_linea': 2,        # px: tramos más estrechos se descartan como ruido
    'grosor_max_linea': 32,       # px: grosor medio máximo de una línea; manchas más gruesas se borran (suelo claro)
    'separacion_min': 40,        # px: distancia mínima entre las dos líneas en una fila
    'min_puntos': 3,             # puntos mínimos para ajustar una línea

    # --- Carril (secciones 3 y 4) --------------------------------------
    'fila_cerca': 0.95,          # filas de la imagen donde se evalúan las líneas,
    'fila_lejos': 0.75,          # como fracción del alto (1 = abajo, junto al robot)
    'centro_ref_cerca': None,    # centro del carril con el robot bien colocado (px)
    'centro_ref_lejos': None,
    'ancho_cerca': None,         # ancho aparente del carril en cada fila (px)
    'ancho_lejos': None,
    'umbral_anticipa': 0.15,     # indicador de curva a partir del cual el guía frena (sección 4.2)
    'salida_curva_s': 1.0,       # tiempo en recta antes de volver a acelerar

    # --- Control --------------------------------------------------------
    'k_cerca': 0.6,              # ganancia del error cercano (desplazamiento)
    'k_lejos': 0.25,             # ganancia del error lejano (anticipación)
    'k_integral': 0.25,          # corrige el desvío que queda en las curvas largas
    'integral_max': 0.2,         # límite de lo que puede aportar el término integral
    'integral_olvido_s': 3.0,    # el término integral olvida el error pasado en este tiempo
    'sentido': 1.0,              # -1 si el robot corrige hacia el lado equivocado
    'giro_max': 0.6,             # reparto máximo entre ruedas (0..1)
    'v_giro_ms': 0.03,           # por encima de esta velocidad, el giro se suaviza (ver sección 6)
    'paso_s': 0.10,              # periodo de control
    'sin_carril_max_s': 1.5,     # tiempo a ciegas antes de pararse

    # --- Velocidades del guía (sección 5) -------------------------------
    # Equivalencia con las unidades de RoboboSim, medida en simulación:
    # el guía a 10 va a unos 0,05 m/s y a 40, a unos 0,22 m/s en recta.
    'ms_sim_10': 0.05,
    'ms_sim_40': 0.22,
    'acel_max_ms2': 0.10,        # aceleración máxima
    'frenada_max_ms2': 0.25,     # frenada máxima (más brusca, para llegar frenado a la curva)
    'prob_parada': 0.3,          # C4: probabilidad de pararse en cada cambio de velocidad (en recta)
    'parada_s': [2.0, 5.0],      # C4: duración de cada parada, entre estos dos valores

    # --- Plan B: medidas del recorrido del guía (sección 8) -------------
    # Línea media de su carril en el anillo exterior; medir con cinta.
    'largo_m': 3.40, 'ancho_m': 2.90, 'radio_curva_m': 0.45,
}


# ======================================================================
# Reloj, robot y cámara simulados (sólo con --simulado)
# ======================================================================
try:
    from robobopy.utils.Wheels import Wheels
except ImportError:
    class Wheels(Enum):
        R = 'right'
        L = 'left'
        BOTH = 'both'


class RelojReal:
    def ahora(self):
        return time.monotonic()
    def esperar(self, s):
        if s > 0:
            time.sleep(s)


class RelojSimulado:
    def __init__(self):
        self.t = 0.0
        self.robot = None
    def ahora(self):
        return self.t
    def esperar(self, s):
        while s > 1e-9:
            dt = min(s, 0.02)
            if self.robot is not None:
                self.robot._integrar(dt)
            self.t += dt
            s -= dt


class RobotFalso:
    ANCHO_CARRIL = 0.22          # m, entre las dos líneas

    def __init__(self, reloj):
        self.reloj = reloj
        reloj.robot = self
        self.s, self.d, self.psi = 0.0, 0.0, 0.0   # avance, desvío (+ dcha), rumbo (+ dcha)
        self.u_izq = self.u_der = 0.0
        self.vi = self.vd = 0.0                     # velocidad real de cada rueda
        self.pos_izq = self.pos_der = 0.0
        self.t = 0.0
        self.historia = [(0.0, 0.0, 0.0, 0.0)]      # (t, s, d, psi), para el retraso de la cámara
        self.tramos = [('recta', 2.5), ('curva', 0.7), ('recta', 2.0), ('curva', 0.7)] * 2
        self.longitud = sum(l for _, l in self.tramos)

    # --- API de robobopy que usa el cuaderno ---------------------------
    def connect(self): pass
    def disconnect(self): pass
    def wait(self, s): self.reloj.esperar(s)
    def moveWheels(self, r, l):
        self.u_der, self.u_izq = float(r), float(l)
    def stopMotors(self): self.moveWheels(0, 0)
    def moveTiltTo(self, grados, vel, wait=True): pass
    def startCamera(self): pass
    def startStream(self): pass
    def stopStream(self): pass
    def resetWheelEncoders(self): self.pos_izq = self.pos_der = 0.0
    def readWheelPosition(self, rueda):
        return int(self.pos_der if rueda == Wheels.R else self.pos_izq)
    def readBatteryLevel(self, dispositivo): return 87

    # --- Física, muy simplificada ----------------------------------------
    def _vel(self, u, factor):
        if abs(u) < 6:                      # zona muerta
            return 0.0
        return factor * 0.0036 * (u - math.copysign(5, u))

    def curvatura(self, s):
        s = s % self.longitud
        for clase, l in self.tramos:
            if s < l:
                return (1.0 / 0.45) if clase == 'curva' else 0.0
            s -= l
        return 0.0

    def _integrar(self, dt):
        a = min(1.0, dt / 0.15)                     # los motores tardan unos 0,15 s en responder
        self.vi += a * (self._vel(self.u_izq, 0.96) - self.vi)
        self.vd += a * (self._vel(self.u_der, 1.0) - self.vd)
        vi, vd = self.vi, self.vd
        v, w = (vi + vd) / 2, (vd - vi) / CFG['via_m']        # w > 0: giro a la izquierda
        k = self.curvatura(self.s)
        self.s += v * math.cos(self.psi) * dt
        self.d += v * math.sin(self.psi) * dt
        self.psi += (-w + v * k) * dt
        r = CFG['radio_rueda_m']
        self.pos_izq += math.degrees(vi / r * dt)
        self.pos_der += math.degrees(vd / r * dt)
        self.t += dt
        self.historia.append((self.t, self.s, self.d, self.psi))
        if len(self.historia) > 200:
            del self.historia[:100]

    def _colocar(self, s=None, d=None, psi=None):
        # Sólo para el robot falso: equivale a llevarlo a mano a otro sitio.
        if s is not None: self.s = s
        if d is not None: self.d = d
        if psi is not None: self.psi = psi
        self.vi = self.vd = 0.0
        self.historia = [(self.t, self.s, self.d, self.psi)]


class VideoFalso:
    # Cámara a 0,12 m del suelo, mirando hacia abajo: la fila de abajo de la
    # imagen ve el suelo a unos 0,30 m por delante del robot.
    W, H = 640, 480
    FOCAL = 720.0                # px; unos 48 grados de campo horizontal
    ALTURA = 0.12                # m

    def __init__(self, robot, reloj):
        self.robot, self.reloj = robot, reloj
        self.horizonte = self.H - 1 - self.FOCAL * self.ALTURA / 0.30
        self.az = np.random.default_rng(1)
    def connect(self): pass
    def disconnect(self): pass

    FPS = 7                      # imágenes por segundo, como el teléfono real
    RETRASO = 0.25               # s: cada imagen muestra lo que había hace un momento

    def getImageWithMetadata(self):
        n = int(self.reloj.ahora() * self.FPS)
        if n != getattr(self, '_n', None):
            self._n, self._img = n, self._dibujar_en(n / self.FPS - self.RETRASO)
        return self._img, n, 0, n

    def getImage(self):
        return self.getImageWithMetadata()[0]

    def _dibujar_en(self, t):
        # Dibuja lo que veía la cámara en el instante t.
        r = self.robot
        _, s, d, psi = min(r.historia, key=lambda h: abs(h[0] - t))
        ahora = r.s, r.d, r.psi
        r.s, r.d, r.psi = s, d, psi
        try:
            return self._dibujar()
        finally:
            r.s, r.d, r.psi = ahora

    def _dibujar(self):
        r = self.robot
        img = np.full((self.H, self.W, 3), 55, np.uint8)
        img = np.clip(img + self.az.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
        if abs(r.d) > 0.25:                       # fuera de la calzada: no ve líneas
            return img
        # Línea media del carril por delante, en el sistema del carril (X adelante, Y derecha).
        du = 0.01
        u = np.arange(0, 1.8, du)
        theta = -np.cumsum([r.curvatura(r.s + x) for x in u]) * du   # curvas a la izquierda
        X, Y = np.cumsum(np.cos(theta)) * du, np.cumsum(np.sin(theta)) * du
        c, s = math.cos(r.psi), math.sin(r.psi)
        def proyectar(desvio):
            # Curva paralela al centro del carril, desplazada desvio metros (+ dcha.), en la imagen.
            lx = X - desvio * np.sin(theta)
            ly = Y + desvio * np.cos(theta) - r.d
            f = lx * c + ly * s                   # al sistema del robot: adelante y derecha
            dcha = -lx * s + ly * c
            ok = (f > 0.25) & (f < 1.5)
            fila = self.horizonte + self.FOCAL * self.ALTURA / f[ok]
            col = self.W / 2 + self.FOCAL * dcha[ok] / f[ok]
            return col, fila, f[ok], u[ok]
        # Suelo claro de la sala, más allá del borde derecho de la maqueta (por fuera de las curvas).
        col, fila, _, _ = proyectar(0.45)
        if len(col) > 1:
            borde = np.concatenate([np.stack([col, fila], 1), [[3000, fila[-1]], [3000, fila[0]]]])
            cv2.fillPoly(img, [borde.astype(np.int32)], (205, 205, 210))
        # Línea izquierda continua y línea derecha discontinua (5 cm de trazo, 5 cm de hueco).
        for lado in (-1, 1):
            col, fila, f, uu = proyectar(lado * r.ANCHO_CARRIL / 2)
            grosor = np.maximum(2, self.FOCAL * 0.025 / f).astype(int)
            for k in range(len(fila) - 1):
                if lado == 1 and ((r.s + uu[k]) % 0.10) > 0.05:
                    continue
                p0 = (int(col[k]), int(fila[k])); p1 = (int(col[k + 1]), int(fila[k + 1]))
                cv2.line(img, p0, p1, (235, 235, 235), int(grosor[k]))
        return img


# ======================================================================
# Motores: m/s -> órdenes de robobopy
# ======================================================================
def distancia_rueda(grados):
    return math.radians(grados) * CFG['radio_rueda_m']

def a_ordenes(v_izq, v_der):
    # Velocidades de rueda en m/s  ->  (orden derecha, orden izquierda) para moveWheels.
    def una(v, lado):
        if abs(v) < 1e-4:
            return 0
        u = CFG['unidad_cero_' + lado] + abs(v) / CFG['pendiente_' + lado]
        return int(round(math.copysign(min(u, 100), v)))
    return una(v_der, 'der'), una(v_izq, 'izq')


# ======================================================================
# Cámara
# ======================================================================
def imagen():
    # Última imagen de la cámara, reducida a ancho_proceso. Devuelve (imagen, identificador).
    img, marca, _, numero = video.getImageWithMetadata()
    if img is None:
        return None, None
    escala = CFG['ancho_proceso'] / img.shape[1]
    img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    if marca or numero:
        ident = (marca, numero)
    else:                                   # sin metadatos: se distingue por el contenido
        ident = hash(img[::16, ::16].tobytes())
    return img, ident


# ======================================================================
# Detección de carriles con OpenCV
# ======================================================================
def mascara_lineas(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    if CFG['lineas_oscuras']:
        m = v < CFG['umbral_brillo']
    else:
        m = (v > CFG['umbral_brillo']) & (s < CFG['saturacion_max'])
    m = m.astype(np.uint8) * 255
    m[:int(CFG['roi_desde'] * m.shape[0]), :] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return quitar_zonas_gruesas(m)

def quitar_zonas_gruesas(m):
    # Borra las manchas más gruesas que una línea, como el suelo claro de la sala.
    # El grosor de cada mancha se mide con la transformada de distancia: cada píxel
    # vale su distancia al borde de la mancha, y en una banda de grosor w la media
    # es w/4. Funciona igual para líneas rectas, curvas o con el borde irregular.
    n, etiqueta = cv2.connectedComponents(m)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    suma = np.bincount(etiqueta.ravel(), weights=dist.ravel(), minlength=n)
    area = np.bincount(etiqueta.ravel(), minlength=n)
    grosor = 4 * suma / np.maximum(area, 1)
    gruesas = np.nonzero(grosor > CFG['grosor_max_linea'])[0]
    gruesas = gruesas[gruesas > 0]                 # la etiqueta 0 es el fondo
    m = m.copy()
    m[np.isin(etiqueta, gruesas)] = 0
    return m

def tramos_en_fila(m, y):
    # Centros (x) de los tramos de línea que cruzan la fila y, de izquierda a derecha.
    # Se descartan los muy estrechos (ruido). Los tramos pueden ser anchos si la línea
    # cruza la fila muy inclinada, como en las curvas.
    b = CFG['banda_filas']
    fila = m[max(0, y - b):y + b + 1].max(axis=0) > 0
    d = np.diff(np.concatenate([[0], fila.astype(int), [0]]))
    ini, fin = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(a + f - 1) / 2 for a, f in zip(ini, fin)
            if f - a >= CFG['ancho_min_linea']]

def x_en_fila(linea, y):
    a, b, c = linea
    return a * y * y + b * y + c

def ajustar_linea(puntos):
    # Curva x = a·y² + b·y + c por mínimos cuadrados, en dos pasadas para quitar
    # puntos sueltos. Con pocos puntos, o muy juntos, se ajusta una recta (a = 0).
    if len(puntos) < CFG['min_puntos']:
        return None
    y, x = np.array(puntos, dtype=float).T
    def ajuste(y, x):
        if len(y) >= 6 and y.max() - y.min() > 0.4 * CFG['alto_imagen']:
            return np.polyfit(y, x, 2)
        return np.concatenate([[0.0], np.polyfit(y, x, 1)])
    coef = ajuste(y, x)
    buenos = np.abs(x - np.polyval(coef, y)) < 12
    if buenos.sum() >= CFG['min_puntos'] and not buenos.all():
        coef = ajuste(y[buenos], x[buenos])
    return tuple(float(k) for k in coef)

def ancho_en_fila(y):
    # Ancho esperado del carril en la fila y (px), interpolando entre las dos filas de
    # medida de la sección 4.1. None si aún no se ha calibrado.
    if not CFG['ancho_cerca'] or not CFG['ancho_lejos']:
        return None
    alto = CFG['alto_imagen'] - 1
    yc, yl = CFG['fila_cerca'] * alto, CFG['fila_lejos'] * alto
    return CFG['ancho_lejos'] + (CFG['ancho_cerca'] - CFG['ancho_lejos']) * (y - yl) / (yc - yl)

def par_de_lineas(y, t, previo=None):
    # De los tramos de una fila, el par que mejor parece el carril: separados más o
    # menos un ancho de carril y, si se conoce, con el centro cerca del de la imagen
    # anterior. None si ningún par vale: pueden ser dos trazos de la misma línea
    # discontinua, que en las curvas cruza la imagen casi en horizontal, o el borde
    # del suelo claro junto a una línea.
    if len(t) < 2:
        return None
    w = ancho_en_fila(y)
    if w is None:                               # sin calibrar: los dos extremos
        return (t[0], t[-1]) if t[-1] - t[0] > CFG['separacion_min'] else None
    centro = None
    if previo:
        centro = (x_en_fila(previo['izq'], y) + x_en_fila(previo['der'], y)) / 2
    mejor, nota = None, None
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            sep = t[j] - t[i]
            if not 0.5 * w < sep < 2.0 * w:
                continue
            n = abs(sep - w) / w
            if centro is not None:
                n += abs((t[i] + t[j]) / 2 - centro) / w
            if nota is None or n < nota:
                mejor, nota = (t[i], t[j]), n
    return mejor

def detectar_carril(img, previo=None):
    # Busca las dos líneas en n_filas filas y ajusta una recta a cada una.
    m = mascara_lineas(img)
    alto, ancho = m.shape
    y0 = int(CFG['roi_desde'] * alto) + CFG['banda_filas']
    filas = np.linspace(alto - 1 - CFG['banda_filas'], y0, CFG['n_filas']).astype(int)
    puntos = {'izq': [], 'der': []}
    tramos = [(y, tramos_en_fila(m, y)) for y in filas]
    # Primero las filas donde se ven las dos líneas: la de la izquierda es la izquierda.
    pares = {y: par_de_lineas(y, t, previo) for y, t in tramos}
    for y, par in pares.items():
        if par:
            puntos['izq'].append((y, par[0]))
            puntos['der'].append((y, par[1]))
    # Sin imagen anterior (al arrancar), esas filas dan una primera idea del carril.
    if not previo:
        izq, der = ajustar_linea(puntos['izq']), ajustar_linea(puntos['der'])
        if izq and der:
            previo = {'izq': izq, 'der': der}
    # Tramos de filas sin par: cada uno va por separado.
    sueltos = [(y, float(x)) for y, t in tramos if not pares[y] for x in t]
    if not previo and sueltos:
        # Sólo se ve una línea y no hay imagen anterior (por ejemplo, arrancando en una
        # curva cerrada). Se prolonga hasta la fila de abajo, junto al robot: si allí
        # queda a la izquierda del centro de referencia es la izquierda; si no, la derecha.
        linea = ajustar_linea(sueltos)
        if linea:
            ref = CFG['centro_ref_cerca'] or ancho / 2
            lado = 'izq' if x_en_fila(linea, alto - 1) < ref else 'der'
            puntos[lado] += sueltos
            sueltos = []
    for y, x in sueltos:
        # Un solo tramo (por ejemplo, un hueco de la línea discontinua en esta fila):
        # va a la izquierda si queda a la izquierda del centro del carril de la imagen
        # anterior, y a la derecha si no. Sin imagen anterior, se usa el centro de la imagen.
        if previo:
            centro = (x_en_fila(previo['izq'], y) + x_en_fila(previo['der'], y)) / 2
        else:
            centro = ancho / 2
        puntos['izq' if x < centro else 'der'].append((y, x))
    return {'mascara': m, 'puntos': puntos,
            'izq': ajustar_linea(puntos['izq']), 'der': ajustar_linea(puntos['der'])}

def x_local(det, lado, y):
    # Columna de una línea en la fila y, con una recta ajustada sólo a sus puntos
    # cercanos a esa fila. En las curvas cerradas la curva de ajuste global no sigue
    # bien la línea, y medir el centro con ella desplaza el robot hacia dentro.
    linea = det[lado]
    if linea is None:
        return None
    alto = CFG['alto_imagen']
    cerca = [(py, px) for py, px in det['puntos'][lado]
             if abs(py - y) < 0.15 * alto and abs(px - x_en_fila(linea, py)) < 12]
    if len(cerca) < 3 or max(p[0] for p in cerca) - min(p[0] for p in cerca) < 0.05 * alto:
        return x_en_fila(linea, y)
    py, px = np.array(cerca, dtype=float).T
    b, c = np.polyfit(py, px, 1)
    return float(b * y + c)

def centro_en_fila(y, det, ancho_esperado):
    # Centro y ancho del carril en la fila y, con una o con las dos líneas.
    xi, xd = x_local(det, 'izq', y), x_local(det, 'der', y)
    if xi is not None and xd is not None:
        return (xi + xd) / 2, xd - xi
    if not ancho_esperado:
        return None, None
    if xd is not None:
        return xd - ancho_esperado / 2, ancho_esperado
    if xi is not None:
        return xi + ancho_esperado / 2, ancho_esperado
    return None, None

# Estado entre lecturas: última imagen procesada, dónde estaban las líneas
# y cuántas imágenes seguidas van sin un carril creíble.
estado = {'id': None, 'lectura': None, 'previo': None, 'fallos': 0, 'ancho': None}

def iniciar_carril():
    estado.update(id=None, lectura=None, previo=None, fallos=0, ancho=None)

def anchos_actuales():
    # Ancho del carril (px) en las filas cercana y lejana. En las curvas el carril se ve
    # más ancho que en la recta de la calibración (la imagen lo corta en diagonal), así
    # que se usa el último ancho medido con las dos líneas a la vista.
    return estado['ancho'] or (CFG['ancho_cerca'], CFG['ancho_lejos'])

def otra_linea(linea, lado_que_falta):
    # La línea que falta, a un ancho de carril de la que se ve. El ancho cambia con
    # la fila por la perspectiva: se interpola entre el de la fila cercana y la lejana.
    alto = CFG['alto_imagen'] - 1
    yc, yl = CFG['fila_cerca'] * alto, CFG['fila_lejos'] * alto
    ac, al = anchos_actuales()
    pendiente = (ac - al) / (yc - yl)
    corte = ac - pendiente * yc                               # ancho(y) = pendiente·y + corte
    signo = 1 if lado_que_falta == 'der' else -1
    a, b, c = linea
    return (a, b + signo * pendiente, c + signo * corte)

def filtrar_saltos(det, yc):
    # Descarta una línea si salta de golpe respecto a la imagen anterior, y las dos
    # si el ancho del carril que forman no es creíble.
    previo, ancho = estado['previo'], CFG['ancho_cerca']
    if not ancho:
        return det
    for lado in ('izq', 'der'):
        if det[lado] and previo and previo.get(lado):
            if abs(x_en_fila(det[lado], yc) - x_en_fila(previo[lado], yc)) > 0.5 * ancho:
                det[lado] = None
    if det['izq'] and det['der']:
        w = x_en_fila(det['der'], yc) - x_en_fila(det['izq'], yc)
        if not 0.5 < w / ancho < 2.0:        # en curva, el corte horizontal es más ancho
            det['izq'] = det['der'] = None
    return det

def leer_carril():
    # Medidas del carril en la última imagen: (id, medidas), o None si no se ve.
    img, ident = imagen()
    if img is None:
        return None
    if ident == estado['id']:               # imagen repetida: misma respuesta
        return estado['lectura']
    estado['id'] = ident
    alto = img.shape[0]
    yc, yl = CFG['fila_cerca'] * (alto - 1), CFG['fila_lejos'] * (alto - 1)
    det = filtrar_saltos(detectar_carril(img, estado['previo']), yc)
    ancho_c, ancho_l = anchos_actuales()
    cc, ac = centro_en_fila(yc, det, ancho_c)
    cl, al = centro_en_fila(yl, det, ancho_l)
    if cc is None:
        estado['fallos'] += 1
        if estado['fallos'] >= 5:          # perdido varias imágenes: se olvida lo anterior
            estado['previo'] = None
        estado['lectura'] = None
        return None
    estado['fallos'] = 0
    izq, der = det['izq'], det['der']
    if (izq and der and CFG['ancho_cerca'] and CFG['ancho_lejos']
            and 0.8 < ac / CFG['ancho_cerca'] < 1.8 and 0.8 < al / CFG['ancho_lejos'] < 1.8):
        estado['ancho'] = (0.7 * ancho_c + 0.3 * ac, 0.7 * ancho_l + 0.3 * al)
    if izq is None:
        izq = otra_linea(der, 'izq')
    if der is None:
        der = otra_linea(izq, 'der')
    estado['previo'] = {'izq': izq, 'der': der}
    med = {'centro_cerca': cc, 'centro_lejos': cl, 'ancho_cerca': ac, 'ancho_lejos': al,
           'curva': (cl - cc) / (ac / 2), 'deteccion': det}
    estado['lectura'] = (ident, med)
    return estado['lectura']

def medidas_carril(lec):
    return lec[1]


# ======================================================================
# Errores respecto a la referencia
# ======================================================================
def errores(med):
    e_cerca = (med['centro_cerca'] - CFG['centro_ref_cerca']) / (CFG['ancho_cerca'] / 2)
    e_lejos = (med['centro_lejos'] - CFG['centro_ref_lejos']) / (CFG['ancho_lejos'] / 2)
    return CFG['sentido'] * e_cerca, CFG['sentido'] * e_lejos


# ======================================================================
# Perfil de velocidad: C1, C2, C3 y C4
# ======================================================================
def sim_a_ms(u):
    # Velocidad del guía en RoboboSim (10..40)  ->  m/s.
    v10, v40 = CFG['ms_sim_10'], CFG['ms_sim_40']
    return v10 + (u - 10) * (v40 - v10) / 30.0

PERFILES = {
    'C1': {'modo': 'crucero',  'vel_min': 10, 'vel_max': 10},
    'C2': {'modo': 'crucero',  'vel_min': 10, 'vel_max': 40},
    'C3': {'modo': 'variable', 'vel_min': 10, 'vel_max': 40},
    'C4': {'modo': 'paradas',  'vel_min': 10, 'vel_max': 40},
}

class Perfil:
    def __init__(self, modo, vel_min, vel_max, cambio_s=(2.0, 5.0), semilla=None):
        self.modo = modo
        self.v_min, self.v_max = sim_a_ms(vel_min), sim_a_ms(vel_max)
        self.cambio_s = cambio_s
        self.az = random.Random(semilla)
        self.v = 0.0                       # velocidad actual (m/s)
        self.objetivo = self.v_max
        self.t_cambio = 0.0
        self.parado_hasta = -1.0           # C4: fin de la parada en curso

    def velocidad(self, en_curva, t, dt):
        if self.modo == 'crucero':
            destino = self.v_min if en_curva else self.v_max
        else:                              # variable, o variable con paradas (C4)
            if t >= self.t_cambio:         # nuevo objetivo al azar cada pocos segundos
                self.objetivo = self.az.uniform(self.v_min, self.v_max)
                self.t_cambio = t + self.az.uniform(*self.cambio_s)
                # C4: a veces, en lugar de cambiar de velocidad, se para un rato (nunca en curva).
                if (self.modo == 'paradas' and not en_curva
                        and self.az.random() < CFG['prob_parada']):
                    self.parado_hasta = t + self.az.uniform(*CFG['parada_s'])
                    self.t_cambio = self.parado_hasta
            destino = min(self.objetivo, self.v_min) if en_curva else self.objetivo
            if t < self.parado_hasta:
                destino = 0.0
        sube, baja = CFG['acel_max_ms2'] * dt, CFG['frenada_max_ms2'] * dt
        self.v += max(-baja, min(sube, destino - self.v))   # rampas de aceleración y frenada
        return self.v

def crear_perfil(nombre, semilla=None):
    return Perfil(semilla=semilla, **PERFILES[nombre])


# ======================================================================
# Controlador
# ======================================================================
class Guia:
    def __init__(self, perfil):
        self.perfil = perfil
        self.ultimo_id = None
        self.t_ultima = -1e9
        self.e_cerca = self.e_lejos = 0.0
        self.anticipa = 0.0                    # error lejano - error cercano, filtrado
        self.en_curva = False
        self.t_recta = None                    # desde cuándo parece recta, estando en curva
        self.t_estado = -1e9
        self.integral = 0.0
        self.ancho = 0.0                       # ancho del carril en la fila cercana (px)
        self.lineas = ''                       # líneas vistas: I (izquierda), D (derecha)
        self.registro = []

    def _leer(self, t):
        lec = leer_carril()
        if lec is None or lec[0] == self.ultimo_id:
            return False
        med = medidas_carril(lec)
        det = med['deteccion']
        self.ancho = med['ancho_cerca']
        self.lineas = ('I' if det['izq'] else '') + ('D' if det['der'] else '')
        if not 0.6 < abs(med['ancho_cerca'] / anchos_actuales()[0]) < 1.6:
            return False                       # ancho raro (un trazo o una mancha mal tomados): se descarta
        self.ultimo_id = lec[0]
        self.t_ultima = t
        self.e_cerca, self.e_lejos = errores(med)
        self.anticipa += 0.5 * ((self.e_lejos - self.e_cerca) - self.anticipa)
        return True

    def _curva(self, t):
        # Curva: el carril se tuerce entre la fila cercana y la lejana. Se entra en cuanto
        # se nota, para frenar antes de llegar, y se sale cuando lleva salida_curva_s
        # pareciendo recta. Así la velocidad no sube y baja dentro de la curva.
        a = abs(self.anticipa)
        if not self.en_curva:
            if a > CFG['umbral_anticipa']:
                self.en_curva, self.t_recta = True, None
        elif a > 0.5 * CFG['umbral_anticipa']:
            self.t_recta = None
        elif self.t_recta is None:
            self.t_recta = t
        elif t - self.t_recta > CFG['salida_curva_s']:
            self.en_curva = False
        return self.en_curva

    def paso(self, t, dt):
        nueva = self._leer(t)
        edad = t - self.t_ultima
        if edad > CFG['sin_carril_max_s']:
            rob.stopMotors()
            self.perfil.v = 0.0
            self.integral = 0.0
            v = g = 0.0
        else:
            en_curva = self._curva(t)
            v = self.perfil.velocidad(en_curva, t, dt)
            if edad > 3 * CFG['paso_s']:       # a ciegas un momento: despacio
                v = min(v, self.perfil.v_min)
            # La imagen llega con retraso: cuanto más rápido va, más se ha movido el robot
            # cuando corrige, y con las mismas ganancias empieza a oscilar. Por encima de
            # v_giro_ms las ganancias bajan en proporción a la velocidad.
            suave = min(1.0, CFG['v_giro_ms'] / max(v, 1e-3))
            if nueva and v > 0:
                # Integral con olvido: corrige el desvío que se mantiene dentro de una curva,
                # pero no lo arrastra a la salida. Si el error cambia de signo, olvida más deprisa;
                # si no, al salir de la curva seguiría girando hacia dentro y pisaría la línea.
                self.integral *= max(0.0, 1 - dt / CFG['integral_olvido_s'])
                if self.integral * self.e_cerca < 0:
                    self.integral *= 0.7
                lim = CFG['integral_max'] / max(CFG['k_integral'], 1e-6)
                self.integral = max(-lim, min(lim, self.integral + suave * self.e_cerca * dt))
            g = (suave * (CFG['k_cerca'] * self.e_cerca
                          + CFG['k_lejos'] * (self.e_lejos - self.e_cerca))
                 + CFG['k_integral'] * self.integral)
            g = max(-CFG['giro_max'], min(CFG['giro_max'], g))
            rob.moveWheels(*a_ordenes(v * (1 + g), v * (1 - g)))
        self.registro.append({
            't': round(t, 3), 'v_ms': round(v, 4), 'giro': round(g, 3),
            'e_cerca': round(self.e_cerca, 3), 'e_lejos': round(self.e_lejos, 3),
            'curva': round(self.anticipa, 3), 'en_curva': int(self.en_curva),
            'deteccion_nueva': int(nueva), 'edad_carril_s': round(min(edad, 99), 2),
            'ancho_px': round(self.ancho, 1), 'lineas': self.lineas or '-'})

def conducir(guia, segundos):
    # Bucle de control con periodo fijo. Se para con ■ (interrumpir el kernel).
    dt = CFG['paso_s']
    t0 = reloj.ahora()
    siguiente = t0
    try:
        while reloj.ahora() - t0 < segundos:
            guia.paso(reloj.ahora() - t0, dt)
            siguiente += dt
            reloj.esperar(siguiente - reloj.ahora())
    except KeyboardInterrupt:
        print('interrumpido')
    finally:
        parar()
    return guia.registro


# ======================================================================
# Plan B: anillo por odometría
# ======================================================================
def tramo(distancia_m, radio_m, perfil, t0, k_igualar=2.0):
    # Recorre un tramo recto (radio_m=None) o una curva a la izquierda.
    dt = CFG['paso_s']
    b = CFG['via_m']
    rob.resetWheelEncoders()
    reloj.esperar(0.05)
    siguiente = reloj.ahora()
    while True:
        si = distancia_rueda(rob.readWheelPosition(Wheels.L))
        sd = distancia_rueda(rob.readWheelPosition(Wheels.R))
        if (si + sd) / 2 >= distancia_m:
            return
        v = perfil.velocidad(radio_m is not None, reloj.ahora() - t0, dt)
        if radio_m is None:
            corr = max(-0.2, min(0.2, k_igualar * (si - sd)))   # si la izquierda va por delante, la frena
            vi, vd = v * (1 - corr), v * (1 + corr)
        else:
            vi, vd = v * (1 - b / (2 * radio_m)), v * (1 + b / (2 * radio_m))
        rob.moveWheels(*a_ordenes(vi, vd))
        siguiente += dt
        reloj.esperar(siguiente - reloj.ahora())

def anillo(perfil, vueltas=2):
    R = CFG['radio_curva_m']
    largo, ancho = CFG['largo_m'] - 2 * R, CFG['ancho_m'] - 2 * R
    cuarto = math.pi * R / 2
    t0 = reloj.ahora()
    try:
        for n in range(vueltas):
            print('vuelta', n + 1)
            for recta in (largo, ancho, largo, ancho):
                tramo(recta, None, perfil, t0)
                tramo(cuarto, R, perfil, t0)
    except KeyboardInterrupt:
        print('interrumpido')
    finally:
        parar()


def parar():
    rob.stopMotors()


def cargar_config(ruta):
    cfg = dict(CONFIG_POR_DEFECTO)
    if not ruta.exists():
        sys.exit('No existe {}. Hay que calibrar antes con el cuaderno.'.format(ruta))
    cfg.update(json.loads(ruta.read_text(encoding='utf-8')))
    if cfg['centro_ref_cerca'] is None or cfg['ancho_cerca'] is None:
        sys.exit('{} no tiene las referencias del carril (sección 4 del cuaderno).'.format(ruta))
    return cfg


def guardar_config(ruta):
    if ruta.exists():
        shutil.copy(ruta, ruta.with_suffix('.json.bak'))
    ruta.write_text(json.dumps(CFG, indent=2, ensure_ascii=False), encoding='utf-8')
    print('configuración guardada en {} (copia de la anterior en .bak)'.format(ruta))


def medir_quieto(segundos=3.0):
    # Mediana de las medidas del carril con el robot parado.
    filas, ultimo, nuevas, vistas = [], None, 0, set()
    t0 = reloj.ahora()
    while reloj.ahora() - t0 < segundos:
        lec = leer_carril()
        if estado['id'] not in vistas:
            vistas.add(estado['id'])
            nuevas += 1
        if lec is not None and lec[0] != ultimo:
            ultimo = lec[0]
            filas.append(medidas_carril(lec))
        reloj.esperar(0.03)
    if not filas:
        return None, 0, nuevas
    claves = ('centro_cerca', 'centro_lejos', 'ancho_cerca', 'ancho_lejos', 'curva')
    return {k: float(np.median([f[k] for f in filas])) for k in claves}, len(filas), nuevas


def guardar_deteccion(ruta):
    # Imagen de la cámara con lo detectado, y al lado la máscara.
    img, _ = imagen()
    if img is None:
        return
    det = detectar_carril(img, estado['previo'])
    vis = img.copy()
    alto = img.shape[0]
    ys = np.arange(int(CFG['roi_desde'] * alto), alto)
    for lado, color in (('izq', (255, 120, 0)), ('der', (0, 0, 255))):
        for y, x in det['puntos'][lado]:
            cv2.circle(vis, (int(x), int(y)), 3, color, -1)
        if det[lado]:
            pts = np.array([[x_en_fila(det[lado], y), y] for y in ys], np.int32)
            cv2.polylines(vis, [pts], False, color, 2)
    for nombre in ('cerca', 'lejos'):
        yf = int(CFG['fila_' + nombre] * (alto - 1))
        cv2.line(vis, (0, yf), (img.shape[1], yf), (0, 255, 255), 1)
        cx = CFG['centro_ref_' + nombre]
        cv2.drawMarker(vis, (int(cx), yf), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
        c, _ = centro_en_fila(yf, det, CFG['ancho_' + nombre])
        if c is not None:
            cv2.drawMarker(vis, (int(c), yf), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
    cv2.imwrite(str(ruta), np.hstack([vis, cv2.cvtColor(det['mascara'], cv2.COLOR_GRAY2BGR)]))
    print('imagen de la detección en', ruta, '(verde: centro visto; amarillo: referencia)')


def comprobar():
    # Sin mover el robot: ritmo de detección y errores respecto a la referencia.
    iniciar_carril()
    med, n, nuevas = medir_quieto(3.0)
    print('imágenes nuevas: {:.1f} por segundo · con carril: {} de {}'.format(nuevas / 3.0, n, nuevas))
    guardar_deteccion(Path('deteccion.png'))
    if med is None:
        print('NO se ve el carril. Revisar la imagen, la iluminación y el tilt '
              '({}), o recalibrar con el cuaderno.'.format(CFG['tilt']))
        return
    e_cerca, e_lejos = errores(med)
    print('error cercano {:+.2f} · error lejano {:+.2f} (en mitades de carril; 0 = centrado)'.format(
        e_cerca, e_lejos))
    print('ancho del carril: {:.0f} px (referencia {:.0f})'.format(med['ancho_cerca'], CFG['ancho_cerca']))
    if abs(med['ancho_cerca'] / CFG['ancho_cerca'] - 1) > 0.2:
        print('AVISO: el ancho no cuadra con la calibración: ¿otro tilt, otro soporte del teléfono?')
    elif abs(e_cerca) > 0.3:
        print('AVISO: si el robot está bien centrado, la referencia se ha movido '
              '(teléfono recolocado). Usar --recentrar.')
    else:
        print('todo en orden')


def recentrar(ruta):
    # Repite la sección 4.1 del cuaderno: robot centrado y alineado en una recta.
    input('Robot centrado y alineado en una recta. Enter para medir... ')
    iniciar_carril()
    guardado = {k: CFG[k] for k in ('ancho_cerca', 'ancho_lejos')}
    CFG['ancho_cerca'] = CFG['ancho_lejos'] = None      # se mide con las dos líneas
    ref, n, _ = medir_quieto(3.0)
    if ref is None:
        CFG.update(guardado)
        guardar_deteccion(Path('deteccion.png'))
        sys.exit('No se ve el carril; no se cambia nada.')
    CFG['centro_ref_cerca'], CFG['centro_ref_lejos'] = ref['centro_cerca'], ref['centro_lejos']
    CFG['ancho_cerca'], CFG['ancho_lejos'] = ref['ancho_cerca'], ref['ancho_lejos']
    print('{} detecciones · centro {:.1f} px · ancho {:.1f} px'.format(
        n, ref['centro_cerca'], ref['ancho_cerca']))
    guardar_config(ruta)


def conducir_mostrando(guia, segundos):
    # Como conducir(), pero escribe cada 2 s cómo va, para ver enseguida si algo falla.
    dt = CFG['paso_s']
    t0 = reloj.ahora()
    siguiente, aviso = t0, 0.0
    try:
        while reloj.ahora() - t0 < segundos:
            t = reloj.ahora() - t0
            guia.paso(t, dt)
            if t >= aviso:
                r = guia.registro[-1]
                if r['edad_carril_s'] > CFG['sin_carril_max_s']:
                    estado_txt = 'SIN CARRIL: parado (probar --comprobar)'
                else:
                    estado_txt = 'líneas {:2s} · error {:+.2f}{}'.format(
                        r['lineas'], r['e_cerca'], ' · curva' if r['en_curva'] else '')
                print('{:5.1f} s · {:.2f} m/s · {}'.format(t, r['v_ms'], estado_txt))
                aviso += 2.0
            siguiente += dt
            reloj.esperar(siguiente - reloj.ahora())
    except KeyboardInterrupt:
        print('interrumpido')
    finally:
        parar()


def guardar_registro(registro, perfil):
    if not registro:
        return
    carpeta = Path('registros_guia')
    carpeta.mkdir(exist_ok=True)
    ruta = carpeta / 'guia_{}_{}.csv'.format(perfil, time.strftime('%Y%m%d_%H%M%S'))
    with open(ruta, 'w', encoding='utf-8') as f:
        f.write(','.join(registro[0]) + '\n')
        for r in registro:
            f.write(','.join(str(v) for v in r.values()) + '\n')
    ok = sum(r['edad_carril_s'] <= CFG['sin_carril_max_s'] for r in registro)
    print('registro en {} · pasos con carril: {:.0f} %'.format(ruta, 100 * ok / len(registro)))


def conectar(ip, simulado):
    global rob, video, reloj, USAR_ROBOT_FALSO
    USAR_ROBOT_FALSO = simulado
    if simulado:
        reloj = RelojSimulado()
        rob = RobotFalso(reloj)
        video = VideoFalso(rob, reloj)
        return
    from robobopy.Robobo import Robobo
    from robobopy_videostream.RoboboVideo import RoboboVideo
    reloj = RelojReal()
    rob = Robobo(ip)
    rob.connect()
    rob.startCamera()            # antes que el vídeo: si no, getImage se queda esperando
    rob.startStream()
    video = RoboboVideo(ip)
    video.connect()
    rob.moveTiltTo(CFG['tilt'], 20)
    reloj.esperar(1.5)
    # La base informa de su batería cada pocos segundos; hasta entonces robobopy da 0.
    base = rob.readBatteryLevel('base')
    t0 = time.monotonic()
    while not base and time.monotonic() - t0 < 5:
        time.sleep(0.5)
        base = rob.readBatteryLevel('base')
    if not base:
        print('batería base: sin dato todavía · teléfono: {} %'.format(rob.readBatteryLevel('phone')))
    else:
        print('batería base: {} % · teléfono: {} %'.format(base, rob.readBatteryLevel('phone')))
        if base < 20:
            print('AVISO: con menos del 20 % los motores pierden fuerza y la calibración no vale')


def desconectar():
    try:
        parar()
        video.disconnect()
        rob.stopStream()
        rob.disconnect()
    except Exception:
        pass


def main():
    global CFG
    ap = argparse.ArgumentParser(description='Robobo guía en la RoboboCity real.')
    ap.add_argument('--ip', help='IP que muestra la app de Robobo')
    ap.add_argument('--perfil', choices=sorted(PERFILES), default='C1')
    ap.add_argument('--duracion', type=float, default=120, help='segundos (120 en el protocolo)')
    ap.add_argument('--semilla', type=int, default=7, help='secuencia de velocidades de C3')
    ap.add_argument('--config', default=str(Path(__file__).with_name('guia_config_opencv.json')))
    modo = ap.add_mutually_exclusive_group()
    modo.add_argument('--comprobar', action='store_true', help='ver si detecta bien el carril, sin moverse')
    modo.add_argument('--recentrar', action='store_true', help='rehacer las referencias del carril en una recta')
    modo.add_argument('--odometria', metavar='PERFIL', choices=sorted(PERFILES),
                      help='plan B: anillo a ciegas con los encoders')
    ap.add_argument('--vueltas', type=int, default=2, help='vueltas del plan B')
    ap.add_argument('--simulado', action='store_true', help='robot y cámara simulados, sin hardware')
    a = ap.parse_args()
    if not a.ip and not a.simulado:
        ap.error('falta --ip (o --simulado)')

    ruta = Path(a.config)
    CFG = cargar_config(ruta)
    conectar(a.ip, a.simulado)
    try:
        if a.comprobar:
            comprobar()
        elif a.recentrar:
            recentrar(ruta)
        elif a.odometria:
            print('plan B: {} · {} vueltas · Ctrl+C para parar'.format(a.odometria, a.vueltas))
            anillo(crear_perfil(a.odometria, semilla=a.semilla), a.vueltas)
        else:
            iniciar_carril()
            g = Guia(crear_perfil(a.perfil, semilla=a.semilla))
            print('guía en {} durante {:.0f} s · Ctrl+C para parar'.format(a.perfil, a.duracion))
            conducir_mostrando(g, a.duracion)
            guardar_registro(g.registro, a.perfil)
    finally:
        desconectar()


if __name__ == '__main__':
    main()
