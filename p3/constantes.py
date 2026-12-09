"""
Carga de constantes desde un archivo .json.

El JSON tiene dos secciones:
    "entorno"  -> constantes de p1_environment.py
    "carril"   -> constantes de carril.py

aplicar(ruta) sobrescribe esas constantes en los módulos ya importados. Hay que llamarlo UNA vez,
antes de crear el entorno o de usar la detección del carril (p2_entrenar.main() lo hace).
"""
import json
import os

import numpy as np

SECCIONES = {'entorno': 'p1_environment', 'carril': 'carril'}

# constantes.json junto a este archivo (valor que usan los módulos al importarse)
RUTA_POR_DEFECTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'constantes.json')


def cargar(ruta):
    with open(ruta, 'r', encoding='utf-8') as f:
        return json.load(f)


def seccion(nombre, ruta=RUTA_POR_DEFECTO):
    """Diccionario de una sección del JSON ('entorno' o 'carril')."""
    return cargar(ruta).get(nombre, {})


def aplicar(ruta):
    import importlib
    cfg = cargar(ruta)

    desconocidas = set(cfg) - set(SECCIONES)
    if desconocidas:
        raise SystemExit(f"{ruta}: secciones desconocidas {sorted(desconocidas)} "
                         f"(válidas: {sorted(SECCIONES)})")

    for seccion, nombre_modulo in SECCIONES.items():
        modulo = importlib.import_module(nombre_modulo)
        for nombre, valor in cfg.get(seccion, {}).items():
            if not hasattr(modulo, nombre):
                raise SystemExit(f"{ruta}: '{nombre}' no existe en {nombre_modulo}.py")
            actual = getattr(modulo, nombre)
            # se conserva el tipo original (ndarray, int, float, str)
            if isinstance(actual, np.ndarray):
                valor = np.array(valor, dtype=actual.dtype)
            elif isinstance(actual, bool):
                valor = bool(valor)
            elif isinstance(actual, int):
                valor = int(valor)
            elif isinstance(actual, float):
                valor = float(valor)
            setattr(modulo, nombre, valor)

    # constante derivada de otras dos de p1_environment
    p1 = importlib.import_module('p1_environment')
    p1.NORM_BANDA_OBJETIVO = (p1.BANDA_OBJETIVO_M - p1.DIST_TARGET_M) / p1.DIST_TARGET_M
    return cfg
