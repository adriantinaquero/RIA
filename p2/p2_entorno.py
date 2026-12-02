import numpy as np
import neat
from p1_environment import RoboboSeguimientoEnv # el entorno de la Práctica 1
import math 

env = RoboboSeguimientoEnv() # un único entorno y un único nodo
PASOS_EVAL = 150 # 30 s con pasos de 0,2 s
CONTADOR = {"pasos": 0, "evaluaciones": 0}
N_ITERACIONES = 3

def evaluar_genoma(genoma, config):
    red = neat.nn.FeedForwardNetwork.create(genoma, config)
    obs, info = env.reset()
    registro = [] # lo que necesite la calidad
    for _ in range(PASOS_EVAL):
        accion = np.array(red.activate(obs), dtype=np.float32)
        obs, _, terminado, truncado, info = env.step(accion)
        registro.append(info)
        if terminado or truncado:
            break
    CONTADOR["pasos"] += len(registro)
    CONTADOR["evaluaciones"] += 1
    return calidad(registro) # la define cada grupo (apartado 4)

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


PX_PER_M = 200.0
WORLD_W_PX, WORLD_H_PX = 449, 503
LANE_WIDTH_PX = 25
LANE_HALF_M = LANE_WIDTH_PX / 2.0 / PX_PER_M            # 0.0625 m: the follower must stay this close to the centre line
RECT = dict(left=23.3, right=416.7, top=24.5, bottom=476.3, radius=61.9)

def _rounded_rect_px(left, right, top, bottom, r, n=24):
    """Closed polyline (px, y down) travelling counter-clockwise (up the right edge first), and a flag
    per segment telling whether it belongs to a curve (True) or to a straight (False)."""
    def arc(cx, cy, a0, a1):
        a = np.radians(np.linspace(a0, a1, n))
        return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])

    pts = np.vstack([
        arc(right - r, top + r, 0, -90),
        arc(left + r, top + r, -90, -180),
        arc(left + r, bottom - r, 180, 90),
        arc(right - r, bottom - r, 90, 0),
    ])
    # segments inside an arc are curve segments; the one joining two arcs (index n-1 of each block,
    # and the closing one) is a straight
    seg_curva = (np.arange(4 * n) % n) != (n - 1)
    return np.vstack([pts, pts[:1]]), seg_curva


class Path:
    """Closed path in world metres (y up) parametrised by arc length."""

    def __init__(self, pts_px, seg_curva):
        p = np.asarray(pts_px, dtype=float)
        self.pts_px = p
        self.pts = np.column_stack([p[:, 0] / PX_PER_M, (WORLD_H_PX - p[:, 1]) / PX_PER_M])
        seg = np.hypot(*np.diff(self.pts, axis=0).T)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.s[-1])
        self.seg_curva = np.asarray(seg_curva, dtype=bool)
        self._a = self.pts[:-1]
        self._ab = self.pts[1:] - self.pts[:-1]
        self._ab2 = np.maximum((self._ab ** 2).sum(axis=1), 1e-12)

    def _seg(self, s):
        return min(int(np.searchsorted(self.s, s % self.length, side="right")) - 1, len(self.s) - 2)

    def distance_to(self, x, y):
        """Shortest distance (m) from the point (x, y) to the path polyline."""
        p = np.array([x, y])
        ap = p - self._a
        t = np.clip((ap * self._ab).sum(axis=1) / self._ab2, 0.0, 1.0)
        d = p - (self._a + self._ab * t[:, None])
        return float(np.sqrt((d ** 2).sum(axis=1).min()))

    def es_curva(self, s):
        return bool(self.seg_curva[self._seg(s)])

    def at(self, s):
        s = s % self.length
        x = np.interp(s, self.s, self.pts[:, 0])
        y = np.interp(s, self.s, self.pts[:, 1])
        i = self._seg(s)
        th = math.atan2(self.pts[i + 1, 1] - self.pts[i, 1], self.pts[i + 1, 0] - self.pts[i, 0])
        return float(x), float(y), th


def _make_path():
    g = RECT
    pts, seg_curva = _rounded_rect_px(g["left"], g["right"], g["top"], g["bottom"], g["radius"])
    return Path(pts, seg_curva)


PATH = _make_path()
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

def _err_rumbo(info):
    """Heading of the follower minus the direction of the nearest lane segment (rad, ground truth)."""
    x, y, th = info["pose_sim"]
    ap = np.array([x, y]) - PATH._a
    t = np.clip((ap * PATH._ab).sum(axis=1) / PATH._ab2, 0.0, 1.0)
    d = ap - PATH._ab * t[:, None]
    i = int(np.argmin((d ** 2).sum(axis=1)))
    e = th - np.arctan2(PATH._ab[i, 1], PATH._ab[i, 0])
    return float((e + np.pi) % (2 * np.pi) - np.pi)


# --------------------------------------------------------------------------- #
# Fitness
# --------------------------------------------------------------------------- #
def _r_dist(info):
    d_real = info["dist_camara_mm"] / 1000.0                  # camera -> ball, the quantity the real env measures
    d = (d_real - DIST_TARGET_M) / DIST_TARGET_M - D_PREF   # unclipped, from ground truth, centred on D_PREF
    s = SIGMA_CERCA if d < 0 else SIGMA_LEJOS
    return float(np.exp(-0.5 * (d / s) ** 2))

def r_paso(info):
    """Reward of one non-terminal step."""
    e_c = info["desvio_m"] / LANE_HALF_M                   # 0 = on the centre line, 1 = at the lane edge
    r_cam = -W_DESVIO * min(e_c, 1.5) ** 2 - W_BORDE * max(0.0, e_c - 0.8)
    if W_RUMBO > 0:
        r_cam -= W_RUMBO * min(1.0, (_err_rumbo(info) / 0.5) ** 2)
    d_a1 = abs(info["prev_action"][1] - info["action"][1])
    d_a0 = abs(info["prev_action"][0] - info["action"][0])
    r_suave = -min(1.0, W_SUAVE_W * d_a1 ** 2 + W_SUAVE_W1 * d_a1 + W_SUAVE_V * d_a0 ** 2)   # capped: never swamps the rest
    a1, p1 = info["action"][1], info["prev_action"][1]
    # steady behaviour: do not rush towards the leader, do not turn on the spot, do not zig-zag
    if info["distancia_real_mm"] < 450.0:
        r_suave -= W_CIERRE * min(1.0, max(0.0, (info["cierre_m_s"] - 0.02) / 0.06) ** 2)
    if info["v_seguidor"] < 0.03 and abs(info["blob_x"]) < 0.2:
        r_suave -= W_GIRO_PARADO * min(1.0, abs(a1))
    if a1 * p1 < 0:
        r_suave -= W_ZIGZAG * min(1.0, min(abs(a1), abs(p1)) / 0.3)

    if not info["visible"]:
        d_real = info["dist_camara_mm"] / 1000.0
        err = min(1.0, abs(d_real - DIST_TARGET_M) / DIST_TARGET_M)
        return -1.0 - 0.3 * err + r_cam + r_suave

    e_x = abs(info["blob_x"])
    r = _r_dist(info) * (0.3 + 0.7 * float(np.exp(-0.5 * (e_x / SIGMA_X) ** 2)))
    if e_x <= X_TOLERANCIA and NORM_BANDA_OBJETIVO[0] <= info["dist"] <= NORM_BANDA_OBJETIVO[1]:
        racha = min(info["en_banda_consecutivos"], 50) / 50.0
        r += 0.3 * (0.5 + 0.5 * racha)
    
    if info["fuera_camino"]:
        r -= 1

    if info["desvio_m"] <= 0.04:
        r += 0.5

    return r + r_cam + r_suave


def calidad(registro, pasos_eval):
    total, n = 0.0, len(registro)
    for info in registro:
        if info["choque"] or info["perdido"] or info["fuera_camino"]:
            total -= 1.0 * (pasos_eval - n + 1)            # charge the steps never played
            if info["choque"]:
                total -= 2.0
            break
        total += r_paso(info)
    return total / pasos_eval