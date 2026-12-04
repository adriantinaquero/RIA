import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.util import random_noise
from skimage import feature

from skimage.transform import hough_line, hough_line_peaks


def imagen_a_numpy(imagen):
    """
    Convierte una imagen de tipo PIL a un array de numpy.
    """
    return np.asarray(imagen)

def detectar_carril(imagen):
    # Convertir la imagen a escala de grises
    img = imagen_a_numpy(imagen)
    imagen_gris = np.mean(img, axis=2)
    imagen_gris = imagen_gris > 200
    # Aplicar el filtro Canny para detectar bordes
    bordes = feature.canny(imagen_gris, sigma=1.0)
    lineas = _detectar_carril_en_imagen(bordes)
    x = _calcular_distancia_al_centro(imagen_gris, lineas)
    return x

def _detectar_carril_en_imagen(imagen):
    """
    Detecta el carril en una imagen binaria (blanco y negro) utilizando la transformada de Hough.
    Devuelve las coordenadas del carril detectado.
    """
    # Aplicar la transformada de Hough para detectar líneas
    h, theta, d = hough_line(imagen)
    # Encontrar los picos en la transformada de Hough
    acumulador, angulos, distancias = hough_line_peaks(h, theta, d)
    
    # Si no se detectan líneas, devolver None
    if len(acumulador) == 0:
        return None
    
    # Tomar la línea con mayor acumulador (la más prominente)
    indice_max = np.argmax(acumulador)
    angulo_max = angulos[indice_max]
    distancia_max = distancias[indice_max]
    
    # Calcular los puntos de la línea detectada
    x0 = distancia_max * np.cos(angulo_max)
    y0 = distancia_max * np.sin(angulo_max)
    
    # Definir dos puntos para dibujar la línea
    x1 = int(x0 + 1000 * (-np.sin(angulo_max)))
    y1 = int(y0 + 1000 * (np.cos(angulo_max)))
    x2 = int(x0 - 1000 * (-np.sin(angulo_max)))
    y2 = int(y0 - 1000 * (np.cos(angulo_max)))
    
    return (x1, y1), (x2, y2)

def _calcular_distancia_al_centro(imagen, linea):
    """
    Calcula la distancia del centro de la imagen a la línea detectada.
    """
    (x1, y1), (x2, y2) = linea
    # Calcular el centro de la imagen
    centro_x = imagen.shape[1] / 2
    centro_y = imagen.shape[0] / 2
    
    # Calcular la distancia desde el centro a la línea
    distancia = np.abs((y2 - y1) * centro_x - (x2 - x1) * centro_y + x2 * y1 - y2 * x1) / np.sqrt((y2 - y1)**2 + (x2 - x1)**2)
    
    return distancia

if __name__ == "__main__":
    import sys
    from skimage.io import imread
    import matplotlib.pyplot as plt

    imagen = imread("img.png")
    img = imagen_a_numpy(imagen)
    imagen_gris = np.mean(img, axis=2)
    imagen_gris = imagen_gris > 200
    plt.imsave("imagen_gris.png", imagen_gris)