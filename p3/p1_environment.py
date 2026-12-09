#!/usr/bin/env python3
"""
Práctica 1 — Entorno Gymnasium para el Robobo en RoboboSim.

Tarea: nuestro robot (robot_0) debe perseguir a otro robot (robot_1), detectado
por la cámara como un objeto (DetectedObject) con una etiqueta concreta,
manteniéndose siempre a una distancia d de él.


--------------------------------------------------------------------
PARÁMETROS QUE HAY QUE CALIBRAR
--------------------------------------------------------------------

Es necesario calibrar LABEL_OBJETIVO, IMG_ANCHO_PX, DIST_K_M_PX y
OBJ_TAM_SATURACION a partir de

    python3 entrenar_seguir.py --calibrar

"""

import time
import sys
import numpy as np

import gymnasium as gym
from gymnasium import spaces

import rclpy
from rclpy.node import Node

from cv_bridge import CvBridge

# Interfaces propias del puente para poder reiniciar la escena
from robobo_ros2_interfaces.msg import RobotLocation
from robobo_ros2_interfaces.srv import ResetSimulation

from carril import detectar_carril_x   # misma detección que usa el simulador (follow_sim.py)

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.action import ActionClient
    from rclpy.utilities import remove_ros_args
    from rcl_interfaces.msg import ParameterDescriptor
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Image as Img

    # Import required service and action types
    from robobo_ros2_interfaces.srv import StopWheels, MoveWheels, MoveWheelsTime as MoveWheelsTimeSrv, MoveWheelsDegrees
    from robobo_ros2_interfaces.msg import DetectedObject
    from robobo_ros2_interfaces.action import MoveTilt, MovePan, MoveWheelsTime as MoveWheelsTimeAction

    # Tipo del mensaje que publica el topic detected_object. Se asume un mensaje
    # contenedor con un campo `detected_objects` (lista de DetectedObject). Si el
    # topic publica DetectedObject directamente, se usa ese tipo. Ajustar el
    # nombre si en vuestro paquete de interfaces se llama de otra forma.
    try:
        from robobo_ros2_interfaces.msg import DetectedObjectArray as MsgObjetos
    except ImportError:
        MsgObjetos = DetectedObject

    from std_msgs.msg import Int32
    HAY_INTERFACES_ROBOT = True
except ImportError as e:
    sys.stderr.write(
        f"[ERROR] Failed to import ROS 2 dependencies: {e}\n"
        "Please ensure your ROS 2 environment and workspace are sourced:\n"
        "  Windows:      .\\install\\setup.ps1\n"
        "  Linux/macOS:  source install/setup.bash\n"
    )
    sys.exit(1)
    HAY_INTERFACES_ROBOT = False

AVISO_SIN_SIM = (
    'No se encuentran las interfaces del módulo sim '
    '(robobo_ros2_interfaces.msg.RobotLocation).\n'
    'Suele ser una de estas dos cosas:\n'
    '  1. La terminal no tiene cargado el espacio de trabajo del puente:\n'
    '         source /opt/ros/robobo/setup.bash\n'
    '  2. La imagen del contenedor es anterior al módulo sim y hay que\n'
    '     reconstruirla.\n'
    'Mientras tanto, el entorno funciona con usar_simulador=False '
    '(--sin-simulador),\ncon los robots repuestos a mano entre episodios.')

AVISO_SIN_ROBOT = (
    'No se encuentran robobo_ros2_interfaces.srv.MoveWheels/StopWheels o '
    'robobo_ros2_interfaces.msg.DetectedObject.\n'
    'La terminal no tiene cargado el espacio de trabajo del puente, o el '
    'paquete de interfaces instalado es anterior a estos mensajes:\n'
    '         source /opt/ros/robobo/setup.bash\n')


# =====================================================================
# Constantes del problema
# =====================================================================

# Espacio de nombres de nuestro robot
NS_BASE = '/robobo/robot_0/base'
NS_SMARTPHONE = '/robobo/robot_0/smartphone'
NS_SIM = '/robobo/robot_0/sim'

# Espacio de nombres del robot objetivo. Solo se usa para leer su posición.
NS_SIM_ROBOT_OBJETIVO = '/robobo/robot_1/sim'

# OBJETO DETECTADO

# Etiqueta (DetectedObject.label) del objeto que hay que seguir.
# CALIBRAR: poner la etiqueta con la que el detector clasifica al otro robot.
LABEL_OBJETIVO = 'robobo'

# Confianza mínima (DetectedObject.confidence, 0.0 a 1.0) para aceptar la detección.
CONFIANZA_MIN = 0.4

# Ancho de la imagen de la cámara en píxeles. Sirve para pasar la coordenada x del
# centro del bounding box a la escala [0, 100] (50 = centro de la imagen).
# CALIBRAR: comprobar la resolución real que usa el detector.
IMG_ANCHO_PX = 640.0

# Distancia estimada (m) = DIST_K_M_PX / alto del bounding box (px).
# CALIBRAR con --calibrar: alto en píxeles frente a la distancia real entre robots.
DIST_K_M_PX = 1000.0

# Área del bounding box (px²) a partir de la cual se considera saturada.
# CALIBRAR con --calibrar.
OBJ_TAM_SATURACION = 60000.0

# posx del centro del objeto en [0, 100], donde 50 es el centro de la imagen.
OBJ_X_CENTRO = 50.0

DIST_CHOQUE_M = 0.12
DIST_PERDIDO_M = 0.9
DIST_TARGET_M = 0.3
BANDA_OBJETIVO_M = np.array([0.2, 0.45])
NORM_BANDA_OBJETIVO = (BANDA_OBJETIVO_M - DIST_TARGET_M)/DIST_TARGET_M


# Desviación horizontal del objeto que se tolera
# En las mismas unidades que obj_x normalizado ([-1, 1]).
X_TOLERANCIA = 0.15

# Pasos consecutivos sin ver el objeto antes de dar el episodio por perdido.
PASOS_PERDIDO_MAX = 4

# Tiempo máximo desde la última detección del objeto para seguir
# considerándolo "visible ahora mismo"
OBJ_VIGENCIA_S = 0.4

V_MIN = 0.0
V_MAX = 0.115
W_MAX = 0.28
# El simulador de entrenamiento (follow_sim.py) asume que w > 0 gira a la IZQUIERDA (convención ROS).
# Si en RoboboSim w > 0 gira a la derecha, poner -1.0 aquí (o W_SIGN = -1.0 en follow_sim.py y reentrenar).
W_SIGN = 1.0

PAN_MAX= 90.0

PASO_S = 0.2

ESPERA_MAX_S = 1.0

SIGMA = 0.18
MU = 0.0


# =====================================================================
# Utilidades para DetectedObject
# =====================================================================

def _extraer_objetivo(msg):
    """Devuelve el DetectedObject objetivo contenido en un mensaje, o None.

    Admite tanto un mensaje contenedor con el campo `detected_objects` como un
    DetectedObject suelto. Filtra por label y confianza, y si hay varios
    candidatos se queda con el de mayor confianza.
    """
    objetos = getattr(msg, 'detected_objects', None)
    if objetos is None:
        objetos = [msg]
    candidatos = [o for o in objetos
                  if o.label == LABEL_OBJETIVO and o.confidence >= CONFIANZA_MIN]
    if not candidatos:
        return None
    return max(candidatos, key=lambda o: o.confidence)


def _centro_x_0_100(obj):
    """Coordenada x del centro del bounding box en [0, 100]."""
    centro_px = obj.x + obj.width / 2.0
    return float(np.clip(centro_px / IMG_ANCHO_PX * 100.0, 0.0, 100.0))


def _tam_objeto(obj):
    """Tamaño del objeto: área del bounding box en píxeles cuadrados."""
    return float(obj.width * obj.height)


def _estimar_distancia_m(obj):
    """Distancia estimada (m) a partir del alto del bounding box."""
    return DIST_K_M_PX / max(float(obj.height), 1.0)


# =====================================================================
# El entorno
# =====================================================================

class RoboboSeguimientoEnv(gym.Env):
    """Seguimiento de un robot detectado como objeto, con el Robobo en RoboboSim.

    Observación (Box, float32, dimensión 7)
        [0]  posición horizontal del objeto, normalizada a [-1, 1]
             (0 = centrado, -1 = borde izquierdo, +1 = borde derecho)
        [1]  distancia estimada al objeto, normalizada a [-1, 1]
        [2]  objeto visible ahora mismo: 1.0 si sí, 0.0 si no
        [3]  última posición horizontal vista del objeto, normalizada
        [4]  última distancia vista, normalizada
        [5]  acción previa, rueda izquierda, en [-1, 1]
        [6]  acción previa, rueda derecha, en [-1, 1]

        Cuando el objeto no es visible, las componentes [0] y [1] se
        ponen a 0, y la componente [2] ya indica que no es visible

    Acción (Box, float32, dimensión 2)
        [0]  velocidad de la rueda izquierda, en [-1, 1], reescalada a
             [V_RUEDA_MIN, V_RUEDA_MAX]
        [1]  velocidad de la rueda derecha, en [-1, 1], reescalada igual

        Sin componente de velocidad angular: control puramente
        diferencial, como el robot real. Se convierte a (v, w) sólo
        para publicar en cmd_vel (ver step()); la política nunca ve v
        ni w.

    Recompensa
        Definida en _recompensa(). Mantiene penalización entre "mantener la
        distancia" y "mantener el centrado", y la penalización por perder
        de vista al otro robot.
    """

    metadata = {'render_modes': []}

    def __init__(self,
                 pasos_max=600,
                 usar_simulador=False,
                 verbose=True,
                 robot_name='0'):
        super().__init__()

        self.pasos_max = pasos_max
        self.verbose = verbose
        self.robot_name = robot_name

        # -------------------------------------------------- ROS 2
        if not rclpy.ok():
            rclpy.init()

        self.nodo = Node('seguir_entorno_rl')

        if not HAY_INTERFACES_ROBOT:
            raise RuntimeError(AVISO_SIN_ROBOT)

        self._obj_posx = None
        self._dist = None
        self._last_obj_x = None
        self._last_dist = None
        self._obj_size = 0
        self._last_seen_obj_x = 0.0
        self._last_seen_dist = 0.0
        self._obj_t_ultimo = -1.0   # time.time() de la última detección
        self.pan_actual = 0.0

        self.base_ns = f'/robobo/robot_{self.robot_name}/base'
        self.smartphone_ns = f'/robobo/robot_{self.robot_name}/smartphone'

        self.stop_wheels_client = self.nodo.create_client(
            StopWheels, f'{self.base_ns}/stop_wheels'
        )
        self.move_wheels_client = self.nodo.create_client(
            MoveWheels, f'{self.base_ns}/move_wheels'
        )

        self.move_wheels_degrees_client = self.nodo.create_client(
            MoveWheelsDegrees, f'{self.base_ns}/move_wheels_degrees'
        )

        # Último mensaje recibido, agrupado por label (ver _cb_detected_object)
        self.latest_object_dict = {}
        self.object_detection_sub = self.nodo.create_subscription(
            MsgObjetos, f'{self.smartphone_ns}/detected_object', self._cb_detected_object, 10
        )

        self.latest_img = None
        self.last_carril_x = 0.0           # última posición del centro del carril vista, en [-1, 1]
        self.image_sub = self.nodo.create_subscription(
            Img, f'{self.smartphone_ns}/camera/image_raw', self._cb_raw_image, 10
        )

        self.move_wheels_time_srv_client = self.nodo.create_client(
            MoveWheelsTimeSrv, f'{self.base_ns}/move_wheels_time'
        )

        self.move_wheels_time_action_client = ActionClient(
            self.nodo, MoveWheelsTimeAction, f'{self.base_ns}/move_wheels_time'
        )

        self.move_tilt_action_client = ActionClient(
            self.nodo, MoveTilt, f'{self.base_ns}/move_tilt'
        )

        self.move_pan_action_client = ActionClient(
            self.nodo, MovePan, f'{self.base_ns}/move_pan'
        )

        self.get_pan_subscription = self.nodo.create_subscription(
            Int32, f'{self.base_ns}/pan/position', self._get_pan_callback, 10
        )

        self.latest_right_wheel_speed = None
        self.latest_left_wheel_speed = None

        self.right_wheel_speed = self.nodo.create_subscription(
            Int32, f'{self.base_ns}/wheel/right/speed', self._right_wheel_speed_callback, 10
        )
        self.left_wheel_speed = self.nodo.create_subscription(
            Int32, f'{self.base_ns}/wheel/left/speed', self._left_wheel_speed_callback, 10
        )

        self.pub_vel = self.nodo.create_publisher(Twist, NS_BASE + '/cmd_vel', 10)

        self._pan_goal_handle = None

        # -------------------------------------------------- simulador
        self.cli_reset = None
        self._pose = None                  # (x_mm, z_mm, yaw_grados) de nuestro robot (robot_0)
        self._pose_robot_objetivo = None   # (x_mm, z_mm, yaw_grados) del guía (robot_1)
        self._n_pose = 0                   # mensajes de pose recibidos (para saber si ha llegado uno nuevo)
        self._n_pose_obj = 0
        self._t_reset = time.time()
        if usar_simulador:
            self.cli_reset = self.nodo.create_client(
                ResetSimulation, NS_SIM + '/reset_simulation')
            if not self.cli_reset.wait_for_service(timeout_sec=5.0):
                raise RuntimeError(
                    'No responde el servicio {}/reset_simulation.\n'
                    'Comprobar que robobo_container se ha lanzado con el '
                    'módulo sim, o crear el entorno con '
                    'usar_simulador=False y reponer los robots a mano.'
                    .format(NS_SIM))

        # -------------------------------------------------- espacios
        self.observation_space = spaces.Box(
            # [obj_x, dist, visible, ultimo_obj_x, ultima_dist, distancia_carril, ultima_accion_0, ultima_accion_1]
            # (es el orden en el que _observacion() construye el vector y el de OBS_ORDEN en follow_sim.py)
            low=np.array([-1.0, -1.0, 0.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # -------------------------------------------------- estado
        self.pasos = 0
        self.en_banda = 0
        self.pasos_perdido = 0
        self._n_detected_object_msgs = 0
        self._n_msgs = 0                   # mensajes procesados por callbacks (para _vaciar_cola)
        self.ultima_accion = np.zeros((2,), dtype=np.float32)


    # -----------------------------------------------------------------
    # Comunicación con ROS 2
    # -----------------------------------------------------------------
    def _get_pan_callback(self, msg):
        """Store the most recent pan position reading (int)."""
        self._n_msgs += 1
        self.pan_actual = msg.data

    def _right_wheel_speed_callback(self, msg):
        """Store the most recent right wheel speed reading (int)."""
        self._n_msgs += 1
        self.latest_right_wheel_speed = msg.data

    def _left_wheel_speed_callback(self, msg):
        """Store the most recent left wheel speed reading (int)."""
        self._n_msgs += 1
        self.latest_left_wheel_speed = msg.data

    def _cb_raw_image(self, msg):
        """Se ejecuta cada vez que llega un mensaje de imagen de la cámara.

        Se guarda la última imagen recibida, sin procesar.
        """
        self._n_msgs += 1
        bridge = CvBridge()
        self.latest_img = bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

    def _cb_detected_object(self, msg):
        """Se ejecuta cada vez que llega un mensaje de objetos detectados.

        Este topic no es periódico: sólo publica cuando hay algo detectado.
        Por eso no se cuentan "lecturas nuevas" para esperar aquí; se guarda
        el momento de la detección y _objeto_visible() decide, por
        antigüedad, si todavía es de fiar.

        Se cuenta un mensaje por llamada (no un objeto), y se actualiza la
        detección del objetivo sólo si en el mensaje aparece un objeto con la
        etiqueta LABEL_OBJETIVO y confianza suficiente.
        """
        self._n_detected_object_msgs += 1
        self._n_msgs += 1

        # Último mensaje agrupado por label (se reemplaza, no se acumula)
        objetos = getattr(msg, 'detected_objects', None)
        if objetos is None:
            objetos = [msg]
        por_label = {}
        for o in objetos:
            por_label.setdefault(o.label, []).append(o)
        self.latest_object_dict = por_label
        
        objetivo = _extraer_objetivo(msg)
        if objetivo is None:
            return
        self._obj_posx = _centro_x_0_100(objetivo)
        self._obj_size = _tam_objeto(objetivo)
        self._dist = _estimar_distancia_m(objetivo)
        self._obj_t_ultimo = time.time()

    def _actualizar_poses(self):
        """Procesa los mensajes de pose que ya han llegado.

        spin_once() sólo atiende UN mensaje por llamada, y _esperar_lectura_nueva() deja de hacer spin en cuanto
        llega la detección del paso: las poses que llegaron a la vez pueden seguir sin procesar. Sin esto, la pose
        del guía que se devuelve en info podría ser la de uno o varios pasos atrás.
        """
        if self.cli_reset is None:          # sin simulador no hay topics de pose
            return
        for _ in range(20):
            antes = (self._n_pose, self._n_pose_obj)
            rclpy.spin_once(self.nodo, timeout_sec=0.0)
            if (self._n_pose, self._n_pose_obj) == antes:
                return

    def _esperar_poses(self, n_pose0, n_obj0, timeout=2.0):
        """Espera a que llegue una pose NUEVA de cada robot (posterior a n_pose0 / n_obj0)."""
        if self.cli_reset is None:
            return True
        t0 = time.time()
        while self._n_pose <= n_pose0 or self._n_pose_obj <= n_obj0:
            rclpy.spin_once(self.nodo, timeout_sec=0.05)
            if time.time() - t0 > timeout:
                self.nodo.get_logger().warn(
                    'No llega la pose de {}{} tras reiniciar la escena: se usa la última conocida. '
                    '¿Está lanzado el contenedor del guía (robot_name/robot_id) con el módulo sim?'
                    .format(NS_SIM if self._n_pose <= n_pose0 else '',
                            NS_SIM_ROBOT_OBJETIVO if self._n_pose_obj <= n_obj0 else ''))
                return False
        return True

    def _distancia_poses_mm(self):
        """Distancia (mm) entre los dos robots según sus poses del simulador, o None si falta alguna."""
        if self._pose is None or self._pose_robot_objetivo is None:
            return None
        return float(((self._pose[0] - self._pose_robot_objetivo[0]) ** 2 +
                      (self._pose[1] - self._pose_robot_objetivo[1]) ** 2) ** 0.5)

    def move_tilt(self, angle, speed=20.0):
        """Send tilt motor action goal synchronously."""
        goal_msg = MoveTilt.Goal()
        goal_msg.angle = float(angle)
        goal_msg.speed = float(speed)

        send_goal_future = self.move_tilt_action_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self.nodo, send_goal_future, timeout_sec=5.0)

        if not send_goal_future.done():
            self.nodo.get_logger().error("  -> Timed out sending tilt goal")
            return False

        goal_handle = send_goal_future.result()
        if not goal_handle or not goal_handle.accepted:
            self.nodo.get_logger().error("  -> Tilt movement goal rejected")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self.nodo, result_future, timeout_sec=10.0)

        if not result_future.done():
            self.nodo.get_logger().error("  -> Timed out waiting for tilt result")
            return False

        result = result_future.result()
        success = result.result.success if result and result.result else False
        return success

    def move_pan_async(self, angle, speed=20.0):
        """Envía el goal del pan sin esperar. Devuelve True si se envió."""
        if not self.move_pan_action_client.server_is_ready():
            return False

        goal_msg = MovePan.Goal()
        goal_msg.angle = float(angle)
        goal_msg.speed = float(speed)

        # Si el movimiento anterior sigue en curso, se cancela
        if self._pan_goal_handle is not None:
            self._pan_goal_handle.cancel_goal_async()
            self._pan_goal_handle = None

        fut = self.move_pan_action_client.send_goal_async(goal_msg)
        fut.add_done_callback(self._pan_goal_response_cb)
        return True

    def _pan_goal_response_cb(self, future):
        gh = future.result()
        if not gh.accepted:
            self.nodo.get_logger().warn("Pan goal rechazado")
            self._pan_goal_handle = None
            return
        self._pan_goal_handle = gh
        gh.get_result_async().add_done_callback(self._pan_result_cb)

    def _pan_result_cb(self, future):
        self._pan_goal_handle = None

    def read_right_wheel_speed(self, timeout_sec=2.0):
        """Return the most recent right wheel speed reading (int)."""
        self.latest_right_wheel_speed = None
        start_time = time.time()

        while self.latest_right_wheel_speed is None and (time.time() - start_time) < timeout_sec:
            rclpy.spin_once(self.nodo, timeout_sec=timeout_sec)

        if self.latest_right_wheel_speed is None:
            self.nodo.get_logger().warning(
                f"  -> No right wheel speed data received within {timeout_sec:.1f}s"
            )
            return None

        return self.latest_right_wheel_speed

    def read_left_wheel_speed(self, timeout_sec=2.0):
        """Return the most recent left wheel speed reading (int)."""
        self.latest_left_wheel_speed = None
        start_time = time.time()

        while self.latest_left_wheel_speed is None and (time.time() - start_time) < timeout_sec:
            rclpy.spin_once(self.nodo, timeout_sec=timeout_sec)

        if self.latest_left_wheel_speed is None:
            self.nodo.get_logger().warning(
                f"  -> No left wheel speed data received within {timeout_sec:.1f}s"
            )
            return None

        return self.latest_left_wheel_speed

    def move_wheels_time(self, right_speed, left_speed, duration):
        """Send wheel movement action goal synchronously."""
        goal_msg = MoveWheelsTimeAction.Goal()
        goal_msg.right_speed = float(right_speed)
        goal_msg.left_speed = float(left_speed)
        goal_msg.time = float(duration)

        send_goal_future = self.move_wheels_time_action_client.send_goal_async(
            goal_msg
        )
        rclpy.spin_until_future_complete(self.nodo, send_goal_future, timeout_sec=5.0)

        if not send_goal_future.done():
            self.nodo.get_logger().error("  -> Timed out sending wheel movement goal")
            return False

        goal_handle = send_goal_future.result()
        if not goal_handle or not goal_handle.accepted:
            self.nodo.get_logger().error("  -> Wheel movement goal rejected")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(
            self.nodo, result_future, timeout_sec=duration + 10.0
        )

        if not result_future.done():
            self.nodo.get_logger().error("  -> Timed out waiting for wheel movement result")
            return False

        result = result_future.result()
        success = result.result.success if result and result.result else False
        return success

    def move_left_wheel_degrees(self, degrees, speed):
        """Send left wheel movement action goal synchronously."""
        req = MoveWheelsDegrees.Request()
        req.wheel = 'L'
        req.left_degrees = float(degrees)
        req.left_speed = float(speed)

        future = self.move_wheels_degrees_client.call_async(req)
        rclpy.spin_until_future_complete(self.nodo, future, timeout_sec=5.0)

        if future.done():
            try:
                response = future.result()
                if response and response.success:
                    return True
                else:
                    msg = response.message if response else "Empty response"
                    self.nodo.get_logger().error(f"  -> Failed to move wheels: {msg}")
            except Exception as e:
                self.nodo.get_logger().error(f"  -> Error reading move_wheels response: {e}")
        else:
            self.nodo.get_logger().error("  -> Call to move_wheels service timed out")
        return False

    def move_right_wheel_degrees(self, degrees, speed):
        """Send right wheel movement action goal synchronously."""
        req = MoveWheelsDegrees.Request()
        req.wheel = 'R'
        req.right_degrees = float(degrees)
        req.right_speed = float(speed)

        future = self.move_wheels_degrees_client.call_async(req)
        rclpy.spin_until_future_complete(self.nodo, future, timeout_sec=5.0)

        self.nodo.get_logger().info(f"Setting right wheel degrees to: {req.right_degrees}, speed: {req.right_speed}...")

        if future.done():
            try:
                response = future.result()
                if response and response.success:
                    return True
                else:
                    msg = response.message if response else "Empty response"
                    self.nodo.get_logger().error(f"  -> Failed to move wheels: {msg}")
            except Exception as e:
                self.nodo.get_logger().error(f"  -> Error reading move_wheels response: {e}")
        else:
            self.nodo.get_logger().error("  -> Call to move_wheels service timed out")
        return False

    def move_wheels(self, right_speed, left_speed):
        """Send wheel movement action goal synchronously."""
        req = MoveWheels.Request()
        req.right_speed = float(right_speed)
        req.left_speed = float(left_speed)

        future = self.move_wheels_client.call_async(req)
        rclpy.spin_until_future_complete(self.nodo, future, timeout_sec=5.0)

        if future.done():
            try:
                response = future.result()
                if response and response.success:
                    return True
                else:
                    msg = response.message if response else "Empty response"
                    self.nodo.get_logger().error(f"  -> Failed to move wheels: {msg}")
            except Exception as e:
                self.nodo.get_logger().error(f"  -> Error reading move_wheels response: {e}")
        else:
            self.nodo.get_logger().error("  -> Call to move_wheels service timed out")
        return False

    def _publicar_velocidad(self, v, w):
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.pub_vel.publish(msg)

    def stop_robot(self):
        """Safely stop wheels and reset LEDs (useful on abort / shutdown)."""
        try:
            if self.stop_wheels_client.wait_for_service(timeout_sec=0.5):
                req = StopWheels.Request()
                future = self.stop_wheels_client.call_async(req)
                rclpy.spin_until_future_complete(self.nodo, future, timeout_sec=1.0)
        except Exception:
            pass

    def _reiniciar_escena(self):
        self.nodo.get_logger().info("Reiniciando escena...")
        futuro = self.cli_reset.call_async(ResetSimulation.Request())
        rclpy.spin_until_future_complete(self.nodo, futuro, timeout_sec=5.0)
        if futuro.result() is None or not futuro.result().success:
            raise RuntimeError('El reinicio de la escena ha fallado.')

    def _vaciar_cola(self):
        """Descarta los mensajes pendientes.

        Se llama justo antes de pedir la observación del paso. Todo lo
        que hay en la cola en ese momento se publicó ANTES o DURANTE la
        aplicación de la acción, y por tanto no refleja necesariamente su
        efecto completo.
        """
        for _ in range(100):
            antes = self._n_msgs
            rclpy.spin_once(self.nodo, timeout_sec=0.0)
            if self._n_msgs == antes:
                return

    def _esperar_lectura_nueva(self, inicial=False):
        """Bloquea hasta recibir una lectura POSTERIOR a este instante.

        Éste es el punto delicado de acoplar Gymnasium con ROS 2.
        Gymnasium exige que step() devuelva la observación resultante de
        la acción; ROS 2 entrega los mensajes cuando quiere. Si se
        devuelve sin más la última lectura guardada, se devuelve una
        observación ANTERIOR a la acción aplicada.

        El fallo no produce ningún error: el entrenamiento se ejecuta
        con normalidad y simplemente no converge, porque la pareja
        (observación, acción) que recibe el algoritmo está desplazada un
        paso en el tiempo.
        """
        objetivo = self._n_detected_object_msgs + 1
        t0 = time.time()
        while self._n_detected_object_msgs < objetivo:
            rclpy.spin_once(self.nodo, timeout_sec=0.05)
            if time.time() - t0 > ESPERA_MAX_S:
                return "error"
        return None

    # -----------------------------------------------------------------
    # Observación
    # -----------------------------------------------------------------

    def _objeto_visible(self):
        if self._obj_size == 0:
            return False
        return (time.time() - self._obj_t_ultimo) <= OBJ_VIGENCIA_S

    def _leer_objeto(self):
        """Devuelve (visible, obj_x, dist) ya normalizados."""
        visible = self._objeto_visible()
        if visible:
            obj_x = 1 - float(np.clip(
                (self._obj_posx - OBJ_X_CENTRO) / OBJ_X_CENTRO, -1.0, 1.0))
            dist = float(np.clip(
                (self._dist - DIST_TARGET_M) / DIST_TARGET_M, -1.0, 1.0))
        else:
            obj_x, dist = 0.0, 0.0
        return visible, obj_x, dist

    def _detectar_carril(self):
        """Posición lateral del robot en el carril según la línea continua derecha de la carretera, en [-1, 1], o
        None si no se ve la línea. 0 = centrado en el carril; + = a la izquierda del centro (girar a la derecha, como
        obj_x); - = cerca de la continua. Usa carril.detectar_carril_x, el mismo código que el simulador.

        (Antes: canny.detectar_carril + np.clip(.., -1, 1). Esa función devuelve una distancia en PÍXELES, sin signo
        y casi siempre > 1, así que la entrada quedaba fija en 1.0; además fallaba si Hough no encontraba rectas.)
        IMPORTANTE: el detector está calibrado para frames con la geometría de imagen_gris.png (170x225, vertical,
        inclinación ~26 deg): si el entorno pasa otra cosa (otro recorte, otra orientación), la escala no será la misma.
        """
        if self.latest_img is None:
            return None
        x = detectar_carril_x(self.latest_img)
        if x is not None:
            self.last_carril_x = x          # si no se ve la línea, la red conserva la última posición conocida
        return x

    def _observacion(self):
        visible, obj_x, dist = self._leer_objeto()
        if visible:
            # Última lectura vista, YA NORMALIZADA como obj_x y dist ([-1, 1]).
            # Antes se guardaba self._last_obj_x / self._last_dist, que son la lectura
            # ANTERIOR sin normalizar (posx en [0, 100] y distancia en metros, y None en la
            # primera detección): la red entrenada en el simulador recibía entradas 3 y 4
            # con otra escala que en el entrenamiento.
            self._last_seen_obj_x = obj_x
            self._last_seen_dist = dist
        obs = np.array(
            [obj_x, dist, 1.0 if visible else 0.0, self._last_seen_obj_x, self._last_seen_dist, self.last_carril_x,] + # self.pan_actual/PAN_MAX] +
            list(self.ultima_accion)[:2],
            dtype=np.float32)
        return np.nan_to_num(obs, nan=0.0)

    # -----------------------------------------------------------------
    # Recompensa
    # -----------------------------------------------------------------

    def _recompensa(self, obj_x, dist, visible, accion, accion_prev,
                    perdido, choque):
        if choque:
            return -3.0
        if perdido:
            return -2.0
        if not visible:
            return -0.25 * self.pasos_perdido
        # ---- 1) término principal: distancia + centrado ----
        e_x = abs(obj_x)

        # Error de distancia respecto al objetivo
        reward_e_dist = np.exp(-((dist - MU) ** 2) / (2 * SIGMA ** 2)) / (SIGMA * np.sqrt(2 * np.pi))
        # Recompensa continua en el rango (0, 1] cuando está bien posicionado
        r_posicion = (1.0 - e_x) * 0.4 + reward_e_dist * 0.6

        # Bonus adicional si se encuentra dentro de la tolerancia deseada
        if e_x <= X_TOLERANCIA and NORM_BANDA_OBJETIVO[0] <= dist <= NORM_BANDA_OBJETIVO[1]:
            r_posicion += 0.75

        r_posicion -= abs(accion_prev[1]-accion[1])/10

        if NORM_BANDA_OBJETIVO[0] <= dist <= NORM_BANDA_OBJETIVO[1]:
            r_posicion -= abs(accion_prev[0]-accion[0])**2

        return float(r_posicion)

    # -----------------------------------------------------------------
    # Interfaz de Gymnasium
    # -----------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.stop_robot()

        n_pose0, n_obj0 = self._n_pose, self._n_pose_obj
        if self.cli_reset is not None:
            # Reinicia la escena completa
            self._reiniciar_escena()
            time.sleep(0.5)
            # que las poses sean las del nuevo episodio y no las del final del anterior
            self._esperar_poses(n_pose0, n_obj0)

        self.pasos = 0
        self.en_banda = 0
        self.pasos_perdido = 0
        self._phi_prev = None
        self.ultima_accion = np.zeros((3,), dtype=np.float32)
        self._last_seen_obj_x = 0.0      # no arrastrar la última lectura del episodio anterior
        self._last_seen_dist = 0.0
        self.last_carril_x = 0.0
        self.latest_img = None
        self._last_dist = None            # el primer paso no tiene velocidad de cierre

        # Se limpia la última detección para no arrastrar una lectura de antes del
        # reinicio, y se confía en _objeto_visible() para el resto.
        self._obj_t_ultimo = -1.0
        rclpy.spin_once(self.nodo, timeout_sec=0.1)
        self._t_reset = time.time()       # t = 0 del episodio (info['t'])
        self.move_tilt(110, speed=20.0)  # mirar hacia abajo para ver al otro robot
        return self._observacion(), {}

    def step(self, accion):
        accion_prev = self.ultima_accion
        accion = np.clip(np.asarray(accion, dtype=np.float32), -1.0, 1.0)
        self.ultima_accion = accion

        # 1. Reescalar la acción normalizada a unidades del SI y enviarla.
        #    El puente traduce el Twist a velocidades de rueda.
        v = V_MIN + (accion[0] + 1.0) * 0.5 * (V_MAX - V_MIN)
        w = W_SIGN * float(accion[1]) * W_MAX
        self._publicar_velocidad(v, w)
        
        # self.move_pan_async(accion[2] * PAN_MAX, speed=20.0)

        # Como el topic de objetos detectados es por eventos hace falta seguir
        # haciendo spin durante toda la ventana del paso, o se puede perder la
        # única detección que llegue en ese intervalo.
        time.sleep(PASO_S)

        self._vaciar_cola()
        # Si no llega ninguna detección en ESPERA_MAX_S no es un error: el topic
        # sólo publica cuando hay algo detectado, así que equivale a "objetivo no
        # visto". _leer_objeto() lo tratará como no visible por antigüedad y
        # pasos_perdido terminará el episodio si se prolonga.
        self._esperar_lectura_nueva()

        self.pasos += 1

        self._actualizar_poses()          # poses y detección del mismo instante
        visible, obj_x, dist = self._leer_objeto()
        x_carril = self._detectar_carril()

        if visible:
            self.pasos_perdido = 0
        else:
            self.pasos_perdido += 1

        d_m = self._dist
        if visible and self._last_dist is not None:
            cierre = (self._last_dist - d_m) / max(PASO_S, 1e-6)
        else:
            cierre = 0.0
        self._last_dist = d_m if visible else None
        choque = visible and d_m <= DIST_CHOQUE_M
        en_banda = visible and BANDA_OBJETIVO_M[0] <= d_m <= BANDA_OBJETIVO_M[1]

        self.en_banda = self.en_banda + 1 if en_banda else 0
        perdido = self.pasos_perdido >= PASOS_PERDIDO_MAX

        recompensa = self._recompensa(
            obj_x, dist, visible, accion, accion_prev,
            perdido, choque)

        terminated = bool(choque or perdido)
        truncated = bool(self.pasos >= self.pasos_max)

        if terminated or truncated:
            self.stop_robot()

        info = {
            'cierre': cierre,
            'obj_x': obj_x,
            'dist': dist,
            'visible': visible,
            'choque': choque,
            'perdido': perdido,
            'en_banda_consecutivos': self.en_banda,
            'pose_sim': self._pose,                       # (x_mm, z_mm, yaw_grados) del seguidor
            'pose_objetivo': self._pose_robot_objetivo,   # (x_mm, z_mm, yaw_grados) del guía; None sin simulador
            'distancia_pose_mm': self._distancia_poses_mm(),  # distancia REAL entre robots (de las poses); None sin simulador
            't': time.time() - self._t_reset,             # segundos desde el reset del episodio
            # OJO: a pesar del nombre, esto es la distancia ESTIMADA con el bounding box y en METROS (d_m)
            'distancia_real_mm': d_m,
            'distancia_carril': x_carril,                 # posición horizontal del centro del carril en [-1, 1]; None si no se detecta
        }
        if self.verbose:
            print('paso {:3d}  vis={}  x={:+.3f}  dist={:.3f}  '
                  'v={:+.3f}  w={:+.3f}  r={:+.3f}{}'
                  .format(self.pasos, int(visible), obj_x,
                          d_m if d_m is not None else float('nan'),
                          v, w, recompensa,
                          '  CHOQUE' if choque else
                          ('  PERDIDO' if perdido else '')))

        return self._observacion(), recompensa, terminated, truncated, info

    def close(self):
        try:
            self.stop_robot()
        except Exception:
            pass
        try:
            self.nodo.destroy_node()
        except Exception:
            pass


# =====================================================================
# Utilidad de calibración
# =====================================================================

def calibrar(avanzar=True):
    """Mide posición, tamaño y alto del objeto detectado a distintas distancias del robot líder."""
    if not HAY_INTERFACES_ROBOT:
        raise RuntimeError(AVISO_SIN_ROBOT)

    if not rclpy.ok():
        rclpy.init()
    nodo = Node('calibracion_seguir')

    estado = {
        'obj_x': None,
        'obj_tam': None,
        'obj_alto': None,
        'obj_t': -1.0,
        'pose': None,
        'pose_robot_objetivo': None
    }

    def cb_objetos(m):
        objetivo = _extraer_objetivo(m)
        if objetivo is not None:
            estado['obj_x'] = _centro_x_0_100(objetivo)
            estado['obj_tam'] = _tam_objeto(objetivo)
            estado['obj_alto'] = float(objetivo.height)
            estado['obj_t'] = time.time()

    nodo.create_subscription(MsgObjetos, NS_SMARTPHONE + '/detected_object', cb_objetos, 10)

    nodo.create_subscription(
        RobotLocation, NS_SIM + '/robot_location',
        lambda m: estado.__setitem__('pose', (m.position.x, m.position.z)), 1)
    nodo.create_subscription(
        RobotLocation, NS_SIM_ROBOT_OBJETIVO + '/robot_location',
        lambda m: estado.__setitem__('pose_robot_objetivo', (m.position.x, m.position.z)), 1)

    cli_move_wheels = nodo.create_client(MoveWheels, NS_BASE + '/move_wheels')
    cli_stop_wheels = nodo.create_client(StopWheels, NS_BASE + '/stop_wheels')
    if not cli_move_wheels.wait_for_service(timeout_sec=5.0):
        raise RuntimeError(
            'No responde el servicio {}/move_wheels. ¿Está en marcha '
            'robobo_container?'.format(NS_BASE))

    def objeto_visible_ahora():
        return (estado['obj_t'] >= 0
                and (time.time() - estado['obj_t']) <= OBJ_VIGENCIA_S)

    def spin_for_duration(duration_s):
        """Procesa callbacks de ROS activamente durante una ventana de tiempo."""
        t0 = time.time()
        while time.time() - t0 < duration_s:
            rclpy.spin_once(nodo, timeout_sec=0.02)

    def mover(v, segundos):
        peticion = MoveWheels.Request()
        peticion.right_speed = float(v)
        peticion.left_speed = float(v)
        futuro = cli_move_wheels.call_async(peticion)
        rclpy.spin_until_future_complete(nodo, futuro, timeout_sec=1.0)

        # Procesa ROS mientras se mueve
        spin_for_duration(segundos)

        futuro = cli_stop_wheels.call_async(StopWheels.Request())
        rclpy.spin_until_future_complete(nodo, futuro, timeout_sec=1.0)

    def distancia_real():
        print(estado['pose'], estado['pose_robot_objetivo'])
        if estado['pose'] and estado['pose_robot_objetivo']:
            return ((estado['pose'][0] - estado['pose_robot_objetivo'][0]) ** 2 +
                    (estado['pose'][1] - estado['pose_robot_objetivo'][1]) ** 2) ** 0.5
        return None

    cabecera = '{:>4s}  {:>7s}  {:>8s}  {:>6s}  {:>4s}  {:>8s}'.format(
        'paso', 'obj_x', 'area', 'alto', 'vis', 'distmm')

    try:
        # Esperar 0.5s girando callbacks para recibir la detección inicial de la cámara
        spin_for_duration(0.5)

        if not avanzar:
            print(cabecera)
            while rclpy.ok():
                spin_for_duration(0.2)
                vis = objeto_visible_ahora()
                d = distancia_real()
                print('{:4s}  {:7s}  {:8s}  {:6s}  {:4d}  {:>8s}'.format(
                    '--',
                    '{:.1f}'.format(estado['obj_x']) if vis else '--',
                    '{:.0f}'.format(estado['obj_tam']) if vis else '--',
                    '{:.0f}'.format(estado['obj_alto']) if vis else '--',
                    int(vis),
                    '{:.0f}'.format(d) if d is not None else '--'))
            return

        print(cabecera)
        maximo, estancado, paso = 0.0, 0, 0

        while paso < 200 and estancado < 15:
            mover(15, PASO_S)

            # Un pequeño spin extra para dar tiempo a capturar el frame justo tras parar
            spin_for_duration(0.1)

            paso += 1
            vis = objeto_visible_ahora()
            tam_actual = estado['obj_tam'] if vis else 0.0
            alto_actual = estado['obj_alto'] if vis else 0.0
            d = distancia_real()

            print('{:4d}  {:7.1f}  {:8.0f}  {:6.0f}  {:4d}  {:>8s}'.format(
                paso, estado['obj_x'] if vis else -1.0, tam_actual, alto_actual, int(vis),
                '{:.0f}'.format(d) if d is not None else '--'))

            if vis and tam_actual >= 0.9 * OBJ_TAM_SATURACION:
                print('\n-> tamaño del objeto ya muy cercano al límite de '
                      'saturación, deteniendo la calibración.')
                break

            if tam_actual > maximo:
                maximo, estancado = tam_actual, 0
            else:
                estancado += 1

        mover(-20, 1.0)

        print('\nárea máxima vista  {:8.0f}   <- candidato a '
              'OBJ_TAM_SATURACION'.format(maximo))

    except KeyboardInterrupt:
        pass
    finally:
        try:
            futuro = cli_stop_wheels.call_async(StopWheels.Request())
            rclpy.spin_until_future_complete(nodo, futuro, timeout_sec=1.0)
        except Exception:
            pass
        nodo.destroy_node()