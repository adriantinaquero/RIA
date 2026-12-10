#!/usr/bin/env python3
"""Muestra en tiempo real la cámara del Robobo con el anillo detectado.
 
Uso:  python3 visor.py        (pulsar 'q' en la ventana para salir)
"""
import time
 
import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
 
from detectar_robot import detectar_anillo, dibujar
 
TOPIC = '/robobo/robot_0/smartphone/camera/image_raw'
VENTANA = 'Camara Robobo'
 
 
class Visor(Node):
    def __init__(self):
        super().__init__('visor_camara')
        self.msg = None
        self.create_subscription(Image, TOPIC, self._cb, 10)
 
    def _cb(self, msg):
        self.msg = msg
 
 
def main():
    rclpy.init()
    nodo = Visor()
    bridge = CvBridge()
    cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(VENTANA, 640, 640)
    t_ultima = time.time()
    nodo.get_logger().info(f'Esperando imagenes en {TOPIC}...')
 
    try:
        while rclpy.ok():
            rclpy.spin_once(nodo, timeout_sec=0.02)
 
            if nodo.msg is not None:
                msg, nodo.msg = nodo.msg, None
                t_ultima = time.time()
                img = bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough').copy()
 
                elipse = detectar_anillo(img)
                if elipse is not None:
                    img = dibujar(img, elipse)
 
                # imshow espera BGR
                if msg.encoding == 'rgb8':
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                cv2.imshow(VENTANA, img)
 
            elif time.time() - t_ultima > 3.0:
                nodo.get_logger().warn(f'No llegan imagenes por {TOPIC}')
                t_ultima = time.time()
 
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        nodo.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
 
 
if __name__ == '__main__':
    main()
 