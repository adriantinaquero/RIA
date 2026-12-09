"""
Calibra la relación entre la distancia que ESTIMA el entorno (la que ve la red) y la distancia REAL entre robots.

    python p2_entrenar.py --evaluar ... --csv-pasos pasos.csv        (con las columnas separacion_m y dist_estimada_m)
    python calibrar_distancia.py pasos.csv

Ajusta  estimada = k * real^b  sobre los pasos en los que se veía al guía e imprime k, b y la tabla estimada/real. Con eso:
  * en el simulador: follow_sim.K_CAL = k  y  follow_sim.DIST_EST_EXP = b  (así la red entrena viendo lo que verá de verdad);
  * la separación REAL que corresponde a la distancia objetivo del entorno (DIST_TARGET_M = 0.3 estimada) es la que se imprime
    como "separación real cuando la estimada vale 0,30 m": úsala para D_PREF / DIST_TARGET en train.py y en p2_entorno.py.
"""
import csv
import sys

import numpy as np


def cargar(ruta):
    real, est = [], []
    with open(ruta) as f:
        for r in csv.DictReader(f):
            if r["visible"] != "1":
                continue
            s, e = float(r["separacion_m"]), float(r["dist_estimada_m"])
            if np.isfinite(s) and np.isfinite(e) and s > 0.05 and e > 0.05:
                real.append(s)
                est.append(e)
    return np.array(real), np.array(est)


def main(ruta):
    real, est = cargar(ruta)
    if len(real) < 20:
        sys.exit("Muy pocos pasos con guía visible y las dos distancias.")
    b, logk = np.polyfit(np.log(real), np.log(est), 1)
    k = float(np.exp(logk))
    res = np.log(est) - (logk + b * np.log(real))
    print(f"{len(real)} pasos con guía visible; separación real entre {real.min():.2f} y {real.max():.2f} m")
    print(f"estimada = {k:.3f} * real^{b:.3f}    (desviación típica del ajuste: {100 * res.std():.1f} %)")
    print("\n  real (m) | estimada (m) | estimada / real")
    for d in (0.15, 0.20, 0.30, 0.40, 0.50, 0.60):
        if real.min() * 0.9 <= d <= real.max() * 1.1:
            e = k * d ** b
            print(f"    {d:.2f}   |    {e:.3f}     |     {e / d:.2f}")
    d_obj = (0.30 / k) ** (1.0 / b)
    print(f"\nseparación real cuando la estimada vale 0,30 m (DIST_TARGET_M): {d_obj:.2f} m")
    print(f"para el simulador: K_CAL = {k:.3f},  DIST_EST_EXP = {b:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
