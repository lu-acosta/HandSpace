"""HandSpace — versión web para Streamlit Community Cloud."""
import math
import os
import threading
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
from mp_palmdet import MPPalmDet
from mp_handpose import MPHandPose

BASE = Path(__file__).resolve().parent
cv2.setNumThreads(2)

CONEXIONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Pulgar
    (0, 5), (5, 6), (6, 7), (7, 8),          # Índice
    (5, 9), (9, 10), (10, 11), (11, 12),      # Medio
    (9, 13), (13, 14), (14, 15), (15, 16),    # Anular
    (13, 17), (17, 18), (18, 19), (19, 20),  # Meñique
    (0, 17),                                 # Palma
]


class HandSpaceProcessor(VideoProcessorBase):
    """Cada conexión tiene sus propios modelos y estado del gesto."""

    def __init__(self):
        self.detector = MPPalmDet(str(BASE / "palm_detection_mediapipe_2023feb.onnx"))
        self.manos = MPHandPose(str(BASE / "handpose_estimation_mediapipe_2023feb.onnx"))
        self.figura_preparada = False
        self.figura_activa = False
        self.lock = threading.Lock()

    def reset(self):
        with self.lock:
            self.figura_preparada = False
            self.figura_activa = False

    def process(self, frame):
        with self.lock:
            return self._process(frame)

    def _process(self, frame):
        # Normalizar el ancho para conservar los umbrales de la versión original.
        alto, ancho = frame.shape[:2]
        if ancho != 640:
            frame = cv2.resize(frame, (640, max(1, round(alto * 640 / ancho))))
        frame = cv2.flip(frame, 1)

        # Usar una imagen limpia para ambas manos, sin dibujos encima.
        palmas = self.detector.infer(frame)
        resultados = []
        for palma in palmas[:2]:
            resultado = self.manos.infer(frame, palma)
            if resultado is not None:
                resultados.append(resultado[4:67].reshape(21, 3))

        pinches = []
        dedos = []

        for puntos in resultados:
            for x, y, z in puntos:
                cv2.circle(frame, (int(x), int(y)), 4, (255, 0, 0), -1)

            for i, j in CONEXIONES:
                cv2.line(
                    frame,
                    (int(puntos[i][0]), int(puntos[i][1])),
                    (int(puntos[j][0]), int(puntos[j][1])),
                    (15, 82, 186),
                    2,
                )

            x1, y1, z1 = puntos[4]
            x2, y2, z2 = puntos[8]
            puntas = [(int(x1), int(y1)), (int(x2), int(y2))]
            dedos.append(puntas)

            distancia = math.hypot(x2 - x1, y2 - y1)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # Mantiene las dos condiciones de pinch del código de escritorio.
            if distancia < 25:
                cv2.circle(frame, (cx, cy), 25, (0, 255, 0), 2)
                cv2.putText(
                    frame, "PINCH", (cx + 30, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )
                tamano_mano = math.dist(puntos[0][:2], puntos[9][:2])
                if distancia < tamano_mano * 0.25:
                    pinches.append(puntas)

        # Juntar los dos pinches prepara la figura.
        if len(pinches) == 2:
            centro1 = np.mean(pinches[0], axis=0)
            centro2 = np.mean(pinches[1], axis=0)
            if math.dist(centro1, centro2) < 20:
                self.figura_preparada = True

        # Separarlos activa la figura, incluso si los dedos ya están sueltos.
        if self.figura_preparada and len(dedos) == 2:
            centro1 = np.mean(dedos[0], axis=0)
            centro2 = np.mean(dedos[1], axis=0)
            if math.dist(centro1, centro2) > 40:
                self.figura_activa = True
                self.figura_preparada = False

        # La figura sigue los cuatro dedos cuando está activa.
        if self.figura_activa and len(dedos) == 2:
            vertices = np.array(dedos[0] + dedos[1], dtype=np.int32)
            centro = vertices.mean(axis=0)
            angulos = np.arctan2(
                vertices[:, 1] - centro[1], vertices[:, 0] - centro[0]
            )
            vertices = vertices[np.argsort(angulos)]

            mascara = np.zeros(frame.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mascara, [vertices], 255)
            frame[mascara == 255] = 255 - frame[mascara == 255]
            cv2.polylines(frame, [vertices], True, (0, 255, 0), 2)

        return frame

    def recv(self, frame):
        imagen = frame.to_ndarray(format="bgr24")
        salida = self.process(imagen)
        return av.VideoFrame.from_ndarray(salida, format="bgr24")


def main():
    st.set_page_config(page_title="HandSpace", page_icon="✋", layout="centered")
    st.title("HandSpace")
    st.caption("Manipulá una figura con tus manos: juntá dos pinches, separalos y mové los dedos.")
    st.info(
        "La cámara se activa solo con tu permiso. El video se procesa en el servidor "
        "de la aplicación; este código no guarda las imágenes."
    )

    # STUN gratuito. Si la red exige TURN, se puede configurar con las
    # variables de entorno de Cloudflare indicadas en el README de streamlit-webrtc.
    # Con esas credenciales, versiones recientes de la biblioteca obtienen
    # automáticamente credenciales temporales de TURN.
    tiene_turn = bool(
        os.getenv("CLOUDFLARE_TURN_KEY_ID")
        and os.getenv("CLOUDFLARE_TURN_KEY_API_TOKEN")
    )
    rtc_kwargs = {} if tiene_turn else {
        "rtc_configuration": {
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        }
    }

    ctx = webrtc_streamer(
        key="handspace-camera",
        mode=WebRtcMode.SENDRECV,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 15, "max": 20},
            },
            "audio": False,
        },
        video_processor_factory=HandSpaceProcessor,
        async_processing=False,
        **rtc_kwargs,
    )
    if st.button("Reiniciar figura", disabled=ctx.video_processor is None):
        processor = ctx.video_processor
        if processor is not None:
            processor.reset()
    st.caption("Start: activar cámara · Stop: detener cámara")


if __name__ == "__main__":
    main()
