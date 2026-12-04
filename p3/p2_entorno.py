"""
Evaluación de genomas NEAT en el entorno oficial (RoboboSim) y función de calidad.

Requiere el p1_environment.py actualizado: su info trae pose_sim, pose_objetivo, distancia_pose_mm, t y obj_x.

De dónde sale cada dato que usa la calidad (el entorno oficial NO los devuelve todos):
    blob_x                   posición del objeto en la imagen                               -> info['obj_x'] (el entorno la llama así)
    action, prev_action      acción aplicada (recortada a [-1, 1]) y la del paso anterior   -> aquí, en evaluar_genoma
    separacion_m             distancia REAL entre robots (poses, centro a centro)           -> info['distancia_pose_mm']
    v_seguidor               velocidad del seguidor (m/s)                                   -> de dos poses seguidas y 't'
    cierre_m_s               velocidad con la que se acerca al guía (m/s)                   -> de la separación y 't'
    desvio_m, error_rumbo,   distancia (m) a la línea central del carril, ángulo (rad) con   -> del archivo de camino (abajo)
    fuera_camino             la dirección del carril y si se ha salido de él

EL CARRIL: la cámara de carril (info['distancia_carril']) es lo que ve la red, pero no está en metros y mezcla
desplazamiento y rumbo, así que para PUNTUAR el desvío hace falta la línea central del carril en coordenadas del
simulador (mm). Se graba con grabar_camino.py (el guía da una vuelta). Mientras no exista CAMINO_ARCHIVO se
desactivan los términos de carril de la calidad (desvío, rumbo, bonus de centrado, fuera_camino) y se avisa.
"""
import math
import os

import numpy as np
import neat
from p1_environment import RoboboSeguimientoEnv # el entorno de la Práctica 1
import p2_metricas as met                       # constantes de unidades (POSE_A_M, YAW_EN_GRADOS)

env = RoboboSeguimientoEnv() # un único entorno y un único nodo
PASOS_EVAL = 150 # 30 s con pasos de 0,2 s
CONTADOR = {"pasos": 0, "evaluaciones": 0}
N_ITERACIONES = 3
PASO_S = 0.2     # periodo de control del entorno (sólo se usa si info no trae 't')


# --------------------------------------------------------------------------- #
# El carril en coordenadas del simulador
# --------------------------------------------------------------------------- #
CAMINO_ARCHIVO = os.environ.get("CAMINO_UNITY", "camino_unity.csv")   # x_mm,z_mm de la línea central (grabar_camino.py)
LANE_HALF_M = 0.0625    # semiancho del carril (m): el de la pista de la práctica (25 px a 200 px/m = 12,5 cm).
                        # COMPROBAR con la anchura real del carril en RoboboSim


class Camino:
    """Línea central del carril: polilínea cerrada en metros, en el sistema de coordenadas (x, z) del simulador."""

    def __init__(self, puntos_mm):
        p = np.asarray(puntos_mm, dtype=float) * met.POSE_A_M
        if np.hypot(*(p[0] - p[-1])) > 1e-9:
            p = np.vstack([p, p[:1]])                       # cerrarla
        self.pts = p
        self._a = p[:-1]
        self._ab = p[1:] - p[:-1]
        self._ab2 = np.maximum((self._ab ** 2).sum(axis=1), 1e-12)

    def _cercano(self, x_m, z_m):
        ap = np.array([x_m, z_m]) - self._a
        t = np.clip((ap * self._ab).sum(axis=1) / self._ab2, 0.0, 1.0)
        d2 = ((ap - self._ab * t[:, None]) ** 2).sum(axis=1)
        i = int(np.argmin(d2))
        return i, math.sqrt(d2[i])

    def desvio_m(self, x_m, z_m):
        """Distancia (m) del punto a la línea central."""
        return self._cercano(x_m, z_m)[1]

    def error_rumbo(self, x_m, z_m, yaw):
        """Ángulo (rad, en (-pi, pi]) entre hacia dónde mira el robot y la dirección de avance del carril ahí.
        Convención de Unity: el frente es (sin yaw, cos yaw) en (x, z), con el yaw medido desde +z hacia +x."""
        i, _ = self._cercano(x_m, z_m)
        carril = math.atan2(self._ab[i, 0], self._ab[i, 1])
        yaw_rad = math.radians(yaw) if met.YAW_EN_GRADOS else yaw
        e = yaw_rad - carril
        return (e + math.pi) % (2 * math.pi) - math.pi


def cargar_camino(ruta):
    """Camino desde un CSV x_mm,z_mm (con cabecera x_mm,z_mm o sin ella), o None si no existe."""
    if not os.path.isfile(ruta):
        return None
    with open(ruta) as f:
        cabecera = any(c.isalpha() for c in f.readline())
    pts = np.genfromtxt(ruta, delimiter=",", skip_header=1 if cabecera else 0)
    return Camino(pts.reshape(-1, 2))


CAMINO = cargar_camino(CAMINO_ARCHIVO)
if CAMINO is None:
    print(f"AVISO p2_entorno: no existe {CAMINO_ARCHIVO}. Se desactivan los términos de carril de la calidad "
          "(desvío, rumbo, bonus de centrado, fuera_camino). Grábalo con grabar_camino.py.")


# --------------------------------------------------------------------------- #
# Completar el info del entorno con lo que la calidad necesita
# --------------------------------------------------------------------------- #
def enriquecer(info, accion, accion_prev, previo):
    """Copia de info con: blob_x, action, prev_action, separacion_m, v_seguidor, cierre_m_s, desvio_m, error_rumbo,
    fuera_camino. `previo` es el resultado de enriquecer() del paso anterior (None en el primero)."""
    p = dict(info)
    if "blob_x" not in p:
        p["blob_x"] = info.get("obj_x", 0.0)                # el entorno actual lo llama obj_x
    p["action"] = np.clip(np.asarray(accion, dtype=np.float32), -1.0, 1.0)
    p["prev_action"] = accion_prev

    # separación REAL (poses); si no hay poses (sin simulador) la que estima el entorno (en metros)
    d_pose = info.get("distancia_pose_mm")
    p["separacion_m"] = d_pose * met.POSE_A_M if d_pose is not None else float(info["distancia_real_mm"])

    t, pose = info.get("t"), info.get("pose_sim")
    if previo is not None:
        dt = (t - previo["t"]) if (t is not None and previo.get("t") is not None) else PASO_S
        dt = max(dt, 1e-3)
        p["cierre_m_s"] = (previo["separacion_m"] - p["separacion_m"]) / dt
        if pose is not None and previo.get("pose_sim") is not None:
            p["v_seguidor"] = math.hypot(pose[0] - previo["pose_sim"][0], pose[1] - previo["pose_sim"][1]) * met.POSE_A_M / dt
        else:
            p["v_seguidor"] = 0.0
    else:
        p["cierre_m_s"], p["v_seguidor"] = 0.0, 0.0

    if CAMINO is not None and pose is not None:
        x, z = pose[0] * met.POSE_A_M, pose[1] * met.POSE_A_M
        p["desvio_m"] = CAMINO.desvio_m(x, z)
        p["error_rumbo"] = CAMINO.error_rumbo(x, z, pose[2])
        p["fuera_camino"] = p["desvio_m"] > LANE_HALF_M
    else:
        p["desvio_m"], p["error_rumbo"], p["fuera_camino"] = None, None, False
    return p


def evaluar_genoma(genoma, config):
    red = neat.nn.FeedForwardNetwork.create(genoma, config)
    obs, info = env.reset()
    registro = [] # lo que necesite la calidad
    accion_prev = np.zeros(2, dtype=np.float32)
    previo = None
    for _ in range(PASOS_EVAL):
        accion = np.array(red.activate(obs), dtype=np.float32)
        resultado = env.step(accion)
        if resultado is None:
            # p1_environment.step() devuelve None si no llega la lectura de la cámara (y reinicia el entorno):
            # equivale a haber perdido al guía
            registro.append({"choque": False, "perdido": True, "fuera_camino": False})
            break
        obs, _, terminado, truncado, info = resultado
        paso = enriquecer(info, accion, accion_prev, previo)
        registro.append(paso)
        previo, accion_prev = paso, paso["action"]
        # salirse del carril acaba el episodio a efectos de calidad: no se pierde tiempo simulando más
        if terminado or truncado or paso["fuera_camino"]:
            break
    CONTADOR["pasos"] += len(registro)
    CONTADOR["evaluaciones"] += 1
    return calidad(registro, PASOS_EVAL) # la define cada grupo (apartado 4)


def eval_genomes(genomas, config):
    pos = 1
    for _, genoma in genomas:
        print(f"Individuo {pos}:")
        scores = []
        for _ in range(N_ITERACIONES):
            scores.append(evaluar_genoma(genoma, config))
        scores = np.array(scores)
        genoma.fitness = float(scores.mean() - 0.5 * scores.std())
        print(f"Fitness = {genoma.fitness}")
        pos += 1


# --------------------------------------------------------------------------- #
# Calidad
# --------------------------------------------------------------------------- #
D_PREF = -0.10   # 0.27 m: a little inside the task's 0.30 m target (corners are cut less). If your sensor saturates
                 # (see --saturacion) the net cannot see closer than ~0.30 m: then use 0.0 (0.30 m)
SIGMA_CERCA, SIGMA_LEJOS, SIGMA_X = 0.20, 0.30, 0.20     # closer than preferred is punished harder than farther
W_DESVIO = 1.5        # penalty weight for the (normalised, squared) distance to the lane centre line
W_BORDE = 4.0         # extra penalty slope once past 80 % of the lane half width
W_SUAVE_W = 2.0       # quadratic penalty on the change of the steering command (anti-wobble)
W_SUAVE_W1 = 0.3      # linear penalty on the change of the steering command
W_SUAVE_V = 0.5       # quadratic penalty on the change of the speed command
W_CIERRE = 1.0        # penalty for closing in on the leader faster than ~2 cm/s (steady pace, no rushing)
W_GIRO_PARADO = 0.6   # penalty for steering while (almost) stopped with the leader already centred (no dithering)
W_ZIGZAG = 0.8        # penalty for flipping the steering sign from one step to the next
W_RUMBO = 0.3         # penalty for heading away from the lane direction (0.5 rad -> full penalty). 0 disables it

DIST_CHOQUE_M = 0.12
DIST_TARGET_M = 0.3
BANDA_OBJETIVO_M = (0.2, 0.45)
NORM_BANDA_OBJETIVO = tuple((b - DIST_TARGET_M) / DIST_TARGET_M for b in BANDA_OBJETIVO_M)
X_TOLERANCIA = 0.15


def _r_dist(info):
    d_real = info["separacion_m"]                            # distancia real entre robots (poses)
    d = (d_real - DIST_TARGET_M) / DIST_TARGET_M - D_PREF   # unclipped, from ground truth, centred on D_PREF
    s = SIGMA_CERCA if d < 0 else SIGMA_LEJOS
    return float(np.exp(-0.5 * (d / s) ** 2))


def r_paso(info):
    """Reward of one non-terminal step. `info` es el resultado de enriquecer()."""
    r_cam = 0.0
    if info["desvio_m"] is not None:                         # sólo si se conoce el carril
        e_c = info["desvio_m"] / LANE_HALF_M                 # 0 = on the centre line, 1 = at the lane edge
        r_cam = -W_DESVIO * min(e_c, 1.5) ** 2 - W_BORDE * max(0.0, e_c - 0.8)
        if W_RUMBO > 0:
            r_cam -= W_RUMBO * min(1.0, (info["error_rumbo"] / 0.5) ** 2)
    d_a1 = abs(info["prev_action"][1] - info["action"][1])
    d_a0 = abs(info["prev_action"][0] - info["action"][0])
    r_suave = -min(1.0, W_SUAVE_W * d_a1 ** 2 + W_SUAVE_W1 * d_a1 + W_SUAVE_V * d_a0 ** 2)   # capped: never swamps the rest
    a1, p1 = info["action"][1], info["prev_action"][1]
    # steady behaviour: do not rush towards the leader, do not turn on the spot, do not zig-zag
    if info["separacion_m"] < 0.45:
        r_suave -= W_CIERRE * min(1.0, max(0.0, (info["cierre_m_s"] - 0.02) / 0.06) ** 2)
    if info["v_seguidor"] < 0.03 and abs(info["blob_x"]) < 0.2:
        r_suave -= W_GIRO_PARADO * min(1.0, abs(a1))
    if a1 * p1 < 0:
        r_suave -= W_ZIGZAG * min(1.0, min(abs(a1), abs(p1)) / 0.3)

    if not info["visible"]:
        err = min(1.0, abs(info["separacion_m"] - DIST_TARGET_M) / DIST_TARGET_M)
        return -1.0 - 0.3 * err + r_cam + r_suave

    e_x = abs(info["blob_x"])
    r = _r_dist(info) * (0.3 + 0.7 * float(np.exp(-0.5 * (e_x / SIGMA_X) ** 2)))
    if e_x <= X_TOLERANCIA and NORM_BANDA_OBJETIVO[0] <= info["dist"] <= NORM_BANDA_OBJETIVO[1]:
        racha = min(info["en_banda_consecutivos"], 50) / 50.0
        r += 0.3 * (0.5 + 0.5 * racha)

    if info["fuera_camino"]:
        r -= 1

    if info["desvio_m"] is not None and info["desvio_m"] <= 0.04:
        r += 0.5

    return r + r_cam + r_suave


def calidad(registro, pasos_eval=PASOS_EVAL):
    total, n = 0.0, len(registro)
    for info in registro:
        if info["choque"] or info["perdido"] or info["fuera_camino"]:
            total -= 1.0 * (pasos_eval - n + 1)            # charge the steps never played
            if info["choque"]:
                total -= 2.0
            break
        total += r_paso(info)
    return total / pasos_eval
