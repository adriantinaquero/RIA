"""
Graba la línea central del carril en las coordenadas del simulador (mm) para la calidad de p2_entorno.py.

El guía recorre el carril por su centro, así que basta anotar sus poses durante una vuelta completa.

Uso (con RoboboSim, el contenedor del seguidor y el del guía en marcha, y el guía recorriendo la pista):
    python grabar_camino.py --segundos 220 --salida camino_unity.csv

  * --segundos: lo que tarde el guía en dar UNA vuelta (a 0,04 m/s, 7,9 m de pista = unos 200 s). Si das más de una,
    no pasa nada: se descartan las repeticiones. Si das menos, el camino queda abierto y el script avisa.
  * Hay que dejar quieto al seguidor (este script no le manda ninguna acción).
"""
import argparse
import time

import numpy as np


def construir_camino(puntos_mm, paso_mm=20.0):
    """Limpia las poses grabadas y devuelve (camino (N, 2) en mm, cerrado, longitud_m): sin repeticiones (la pose se
    actualiza menos a menudo que el muestreo), con un punto cada ~paso_mm y sin dar más de una vuelta."""
    p = np.asarray(puntos_mm, dtype=float).reshape(-1, 2)
    if len(p) < 3:
        raise ValueError("Muy pocas poses del guía: ¿llegan los mensajes de /robobo/robot_1/sim/robot_location?")
    out = [p[0]]
    for q in p[1:]:
        if np.hypot(*(q - out[-1])) >= paso_mm:
            out.append(q)
    out = np.array(out)
    lejos = np.hypot(*(out - out[0]).T) > 10 * paso_mm
    if lejos.any():
        primero_lejos = int(np.argmax(lejos))
        vuelve = np.where(~lejos[primero_lejos:])[0]
        if len(vuelve):                                     # ha vuelto al principio: cortar ahí
            out = out[:primero_lejos + int(vuelve[0])]
            cerrado = True
        else:
            cerrado = bool(np.hypot(*(out[-1] - out[0])) < 3 * paso_mm)
    else:
        cerrado = False
    cierre = np.vstack([out, out[:1]]) if cerrado else out
    longitud = float(np.hypot(*np.diff(cierre, axis=0).T).sum()) * 1e-3
    return out, bool(cerrado), longitud


def grabar(segundos):
    import rclpy
    from p1_environment import RoboboSeguimientoEnv
    env = RoboboSeguimientoEnv(pasos_max=10 ** 6, usar_simulador=True)
    env.reset()                                   # reinicia la escena: el guía arranca desde su sitio
    puntos, n_visto, t0 = [], env._n_pose_obj, time.time()
    while time.time() - t0 < segundos:
        rclpy.spin_once(env.nodo, timeout_sec=0.05)
        if env._n_pose_obj != n_visto and env._pose_robot_objetivo is not None:
            n_visto = env._n_pose_obj
            puntos.append(env._pose_robot_objetivo[:2])
    env.close()
    return puntos


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segundos", type=float, default=220.0, help="duración de la grabación (una vuelta del guía)")
    p.add_argument("--salida", default="camino_unity.csv")
    p.add_argument("--paso-mm", type=float, default=20.0, help="separación entre puntos del camino")
    args = p.parse_args()

    print(f"Grabando {args.segundos:.0f} s de poses del guía...")
    camino, cerrado, longitud = construir_camino(grabar(args.segundos), args.paso_mm)
    np.savetxt(args.salida, camino, delimiter=",", header="x_mm,z_mm", comments="", fmt="%.1f")
    print(f"{len(camino)} puntos, {longitud:.2f} m, {'CERRADO' if cerrado else 'ABIERTO'} -> {args.salida}")
    if not cerrado:
        print("AVISO: el camino no se cierra: el guía no ha completado la vuelta. Repite con más --segundos.")
    print(f"Rango x: {camino[:, 0].min():.0f}..{camino[:, 0].max():.0f} mm   z: {camino[:, 1].min():.0f}..{camino[:, 1].max():.0f} mm")


if __name__ == "__main__":
    main()
