from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np

Deteccion = namedtuple("Deteccion", "x y width height confidence")

MODELO = Path(__file__).resolve().parent / "runs/detect/train-5/weights/best.onnx"
net = cv2.dnn.readNetFromONNX(str(MODELO))


def detectar_robot(img, conf_min=0.4, nms_iou=0.5):
    """Recibe una imagen BGR. Devuelve la mejor Deteccion o None."""
    h, w = img.shape[:2]
    lado = max(h, w)
    cuadrada = np.zeros((lado, lado, 3), dtype=np.uint8)
    cuadrada[:h, :w] = img
    escala = lado / 640

    blob = cv2.dnn.blobFromImage(cuadrada, 1/255.0, (640, 640), swapRB=True)
    net.setInput(blob)
    salida = net.forward()[0].T  # [cx, cy, w, h, puntuación]

    cajas, confs = [], []
    for fila in salida[salida[:, 4] > conf_min]:
        cx, cy, bw, bh = fila[:4] * escala
        x1, y1 = max(0, int(cx - bw/2)), max(0, int(cy - bh/2))
        x2, y2 = min(w, int(cx + bw/2)), min(h, int(cy + bh/2))
        if x2 > x1 and y2 > y1:
            cajas.append([x1, y1, x2 - x1, y2 - y1])
            confs.append(float(fila[4]))

    if not cajas:
        return None
    indices = np.array(cv2.dnn.NMSBoxes(cajas, confs, conf_min, nms_iou)).flatten()
    i = max(indices, key=lambda k: confs[k])
    return Deteccion(*cajas[i], confs[i])


if __name__ == "__main__":
    img = cv2.imread("prueba.jpg")
    if img is None:
        raise SystemExit("No se pudo leer prueba.jpg")
    d = detectar_robot(img)
    print(d)
    if d:
        cv2.rectangle(img, (d.x, d.y), (d.x + d.width, d.y + d.height), (0, 255, 0), 2)
    cv2.imshow("Resultado", img)
    cv2.waitKey(0)