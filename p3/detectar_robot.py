"""Detecta el anillo del soporte del móvil (agujero + círculo exterior, concéntricos).

Funciona con el robot visto de frente, de lado o a distintas distancias: con perspectiva
los círculos se ven como elipses, por eso se devuelven elipses (con círculo = caso particular).

Método:
  1. El agujero es una mancha AZUL (se ve el móvil a través) rodeada de anillo GRIS.
     Se buscan manchas azules casi elípticas y se puntúa cuánto gris las rodea.
  2. El borde exterior se mide lanzando rayos desde el centro, en coordenadas normalizadas
     por el agujero, hasta que el gris del anillo termina. La mediana ignora los rayos que
     escapan por el vástago o los brazos del soporte.

Uso:  python detectar_anillo.py imagen.jpg [salida.png]
"""
import sys

import cv2
import numpy as np

ANCHO = 600                       # ancho de trabajo (se devuelve en píxeles de la imagen original)
AZUL_H = (85, 135)                # tono OpenCV del móvil azul
AZUL_S_MIN, AZUL_V_MIN = 70, 40
GRIS_S_MAX = 70                   # el anillo es gris: poca saturación
AREA_MIN = 0.0003                 # área mínima del agujero (fracción de la imagen)
RATIO_MIN, CIRC_MIN = 0.40, 0.70  # forma mínima del agujero (elipse casi redonda)
RAYOS, T_MIN, T_MAX = 90, 1.15, 3.0


def _agujeros(sm):
    """Manchas azules aisladas con forma de elipse."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(sm, (0, 0), 1.0), cv2.COLOR_BGR2HSV)
    azul = ((hsv[..., 0] >= AZUL_H[0]) & (hsv[..., 0] <= AZUL_H[1]) &
            (hsv[..., 1] > AZUL_S_MIN) & (hsv[..., 2] > AZUL_V_MIN)).astype(np.uint8) * 255
    azul = cv2.morphologyEx(azul, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(azul, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cnts:
        area = cv2.contourArea(c)
        if len(c) < 5 or area < AREA_MIN * sm.shape[0] * sm.shape[1]:
            continue
        (x, y), (w, h), ang = cv2.fitEllipse(c)
        circ = 4 * np.pi * area / cv2.arcLength(c, True) ** 2
        if min(w, h) / max(w, h) >= RATIO_MIN and circ >= CIRC_MIN:
            out.append((x, y, w / 2, h / 2, ang, area))
    return out, hsv


def _exterior(hsv, x, y, a, b, ang):
    """Escala del borde exterior respecto al agujero (mediana de los rayos) y su calidad."""
    gris = (hsv[..., 1] < GRIS_S_MAX)
    H, W = gris.shape
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    ts = np.arange(T_MIN, T_MAX, 0.02)
    salidas = []
    for th in np.linspace(0, 2 * np.pi, RAYOS, endpoint=False):
        u, v = np.cos(th) * ts * a, np.sin(th) * ts * b
        px = np.round(x + u * ca - v * sa).astype(int)
        py = np.round(y + u * sa + v * ca).astype(int)
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        g = np.zeros(len(ts), bool)
        g[ok] = gris[py[ok], px[ok]]
        if not g[:3].all():                      # el anillo debe empezar pegado al agujero
            continue
        fin = np.where(~g)[0]
        fin = fin[(fin + 3 <= len(g)) & [(~g[i:i + 3]).all() for i in fin]] if len(fin) else fin
        if len(fin):
            salidas.append(ts[fin[0]])
    if len(salidas) < RAYOS * 0.35:
        return None
    s = float(np.median(salidas))
    calidad = np.mean(np.abs(np.array(salidas) - s) < 0.15) * len(salidas) / RAYOS
    return s, calidad


def _caja(e):
    """Ancho y alto (en píxeles de la imagen) de la caja que encierra la elipse, sin girar."""
    (_, _), (w, h), ang = e
    t = np.radians(ang)
    ancho = 2 * np.hypot(w / 2 * np.cos(t), h / 2 * np.sin(t))
    alto = 2 * np.hypot(w / 2 * np.sin(t), h / 2 * np.cos(t))
    return float(ancho), float(alto)


def detectar_anillo(img):
    """Devuelve dict con las elipses 'interior' y 'exterior' ((cx,cy),(ejeX,ejeY),ángulo)
    en píxeles de `img`, o None si no hay anillo."""
    k = ANCHO / img.shape[1]
    sm = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    cands, hsv = _agujeros(sm)
    mejor = None
    for x, y, a, b, ang, area in cands:
        r = _exterior(hsv, x, y, a, b, ang)
        if r and (mejor is None or r[1] > mejor[0]):
            mejor = (r[1], r[0], x, y, a, b, ang)
    if mejor is None or mejor[0] < 0.30:
        return None
    _, s, x, y, a, b, ang = mejor
    f = lambda v: v / k
    interior = ((f(x), f(y)), (f(2 * a), f(2 * b)), ang)
    exterior = ((f(x), f(y)), (f(2 * a * s), f(2 * b * s)), ang)
    area = lambda e: np.pi * (e[1][0] / 2) * (e[1][1] / 2)      # área de la elipse, en píxeles²
    return {"centro": (f(x), f(y)),                             # (x, y) en píxeles; origen arriba-izquierda
            "interior": interior, "exterior": exterior,
            "ancho_interior": _caja(interior)[0], "alto_interior": _caja(interior)[1],
            "ancho_exterior": _caja(exterior)[0], "alto_exterior": _caja(exterior)[1],
            "area_interior": area(interior),
            "area_exterior": area(exterior),                    # área del círculo más grande
            "area_corona": area(exterior) - area(interior),     # solo la parte gris del anillo
            "escala": s, "calidad": mejor[0]}


def dibujar(img, res):
    out = img.copy()
    g = max(2, img.shape[1] // 300)
    for k in ("interior", "exterior"):
        cv2.ellipse(out, res[k], (0, 0, 255), g)
    cv2.circle(out, tuple(int(v) for v in res["interior"][0]), 2 * g, (0, 255, 0), -1)
    return out


if __name__ == "__main__":
    img = cv2.imread(sys.argv[1])
    res = detectar_anillo(img)
    if res is None:
        print("No se ha encontrado el anillo")
    else:
        (cx, cy), (w, h), _ = res["interior"]
        print("centro=(%.0f, %.0f)  interior=%.0fx%.0f  exterior=%.0fx%.0f  calidad=%.2f" % (
            cx, cy, w, h, res["exterior"][1][0], res["exterior"][1][1], res["calidad"]))
        print("área exterior=%.0f px²  área corona=%.0f px²  área interior=%.0f px²" % (
            res["area_exterior"], res["area_corona"], res["area_interior"]))
        cv2.imwrite(sys.argv[2] if len(sys.argv) > 2 else "resultado.png", dibujar(img, res))