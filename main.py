import os

os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np
import math
from mp_palmdet import MPPalmDet
from mp_handpose import MPHandPose

cv2.setNumThreads(2)

detector = MPPalmDet(
    "palm_detection_mediapipe_2023feb.onnx"
)

manos = MPHandPose(
    "handpose_estimation_mediapipe_2023feb.onnx"
)

camara = cv2.VideoCapture(0, cv2.CAP_V4L2)

camara.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
camara.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

CONEXIONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Pulgar
    (0, 5), (5, 6), (6, 7), (7, 8),       # Índice
    (5, 9), (9, 10), (10, 11), (11, 12),  # Medio
    (9, 13), (13, 14), (14, 15), (15, 16), # Anular
    (13, 17), (17, 18), (18, 19), (19, 20), # Meñique
    (0, 17)                                # Palma
]

figura_preparada = False
figura_activa = False

while True:
    ret, frame = camara.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    palmas = detector.infer(frame)

    pinches = []
    dedos = []
    
    for palma in palmas[:2]:
        
        resultado = manos.infer(frame, palma)

        if resultado is None:
            continue

        puntos = resultado[4:67].reshape(21, 3)

        for x, y, z in puntos:
            cv2.circle(
                frame,
                (int(x), int(y)),
                4,
                (255, 0, 0),
                -1
            )

        for i, j in CONEXIONES:
            cv2.line(
                frame,
                (int(puntos[i][0]), int(puntos[i][1])),
                (int(puntos[j][0]), int(puntos[j][1])),
                (15, 82, 186),
                2
            )
                # Puntas del pulgar y del índice
        x1, y1, z1 = puntos[4]
        x2, y2, z2 = puntos[8]

        dedos.append([
            (int(x1), int(y1)),
            (int(x2), int(y2))
            ])

        # Distancia entre ambos dedos
        distancia = math.hypot(x2 - x1, y2 - y1)

        # Centro entre ambos dedos
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        # Detectar pinch
        if distancia < 25:
            cv2.circle(frame, (cx, cy), 25, (0, 255, 0), 2)

            cv2.putText(
                frame,
                "PINCH",
                (cx + 30, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            tamano_mano = math.dist(puntos[0][:2], puntos[9][:2])
            
            if distancia < tamano_mano * 0.25:

                pinches.append([
                    (int(x1), int(y1)),  # Pulgar
                    (int(x2), int(y2))   # Índice
                ])

                cv2.circle(frame, (cx, cy), 25, (0, 255, 0), 2)

    # 1. Detectar si los dos pinches se juntan
    if len(pinches) == 2:
        centro1 = np.mean(pinches[0], axis=0)
        centro2 = np.mean(pinches[1], axis=0)

        distancia_pinches = math.dist(centro1, centro2)

        if distancia_pinches < 20:
            figura_preparada = True


# 2. Detectar si las manos se separan
    if figura_preparada and len(dedos) == 2:
        centro1 = np.mean(dedos[0], axis=0)
        centro2 = np.mean(dedos[1], axis=0)

        distancia_manos = math.dist(centro1, centro2)

        if distancia_manos > 40:
            figura_activa = True
            figura_preparada = False

# 3. Dibujar la figura
    if figura_activa and len(dedos) == 2:
        vertices = np.array(
            dedos[0] + dedos[1],
            dtype=np.int32
        )

        centro = vertices.mean(axis=0)

        angulos = np.arctan2(
            vertices[:, 1] - centro[1],
            vertices[:, 0] - centro[0]
        )

        vertices = vertices[np.argsort(angulos)]

        cv2.polylines(frame, [vertices], True, (0, 255, 0), 2)

        # Crear una máscara negra
        mascara = np.zeros(frame.shape[:2], dtype=np.uint8)

        # Marcar el interior de la figura en blanco
        cv2.fillPoly(mascara, [vertices], 255)

        # Invertir únicamente los píxeles del interior
        frame[mascara == 255] = 255 - frame[mascara == 255]
        
        # Dibujar la figura cerrada
        cv2.polylines(
            frame,
            [vertices],
            True,
            (0, 255, 0),
            2
        )
    
    cv2.imshow("Deteccion de manos", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camara.release()
cv2.destroyAllWindows()