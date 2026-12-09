"""
Protección cuando el robot deja de ver al guía.

Sin ella, si el detector pierde al guía en la curva la red sólo tiene la entrada de carril y sigue avanzando: se acerca al
guía sin verlo y choca. Con ella, mientras `visible` vale 0 el robot FRENA (no avanza) y GIRA hacia el lado por el que se
vio al guía por última vez (last_x), que es por donde ha salido del campo de visión; en cuanto vuelve a verlo, la red
recupera el control.

La usan el simulador (FollowEnv(proteccion=True), --proteccion en train.py) y el entorno oficial (PROTECCION_PERDIDO en
p1_environment.py): el MISMO código, para que la red entrene y se despliegue con lo mismo.

Supone el orden de la observación de follow_sim.OBS_ORDEN: [x, dist, visible, last_x, last_dist, carril, a0, a1].
"""
I_VISIBLE = 2
I_ULTIMO_X = 3
GIRO_BUSQUEDA = 0.8     # fracción del giro máximo mientras busca (1 = a tope)


def aplicar(a0, a1, obs):
    """(a0, a1) de la red -> (a0, a1, protegido). protegido = True si se ha sustituido la acción."""
    if obs[I_VISIBLE] > 0.5:
        return a0, a1, False
    lado = 1.0 if obs[I_ULTIMO_X] >= 0.0 else -1.0       # + : el guía se vio a la derecha -> girar a la derecha (a1 < 0)
    return -1.0, -GIRO_BUSQUEDA * lado, True
