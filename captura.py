"""Captura de video en un hilo propio: 720p a 30 FPS estables y siempre el fotograma mas reciente.

Leer la camara en el mismo hilo que la IA hace que cada milisegundo de inferencia se sume al
tiempo de espera de la camara y que los fotogramas se acumulen en su buffer (lag). Con un hilo
dedicado la camara nunca espera a la IA y la IA siempre procesa lo ultimo que se vio.
"""
import sys
import threading
import time

import cv2


class Captura:
    def __init__(self, source="0", ancho=1280, alto=720, fps=30):
        src = int(source) if str(source).isdigit() else source
        self.es_camara = isinstance(src, int)
        if self.es_camara:
            # DirectShow abre rapido en Windows; MJPG es necesario para 720p a 30 FPS por USB en casi todas las webcams.
            self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self.cap = cv2.VideoCapture(src)
        self.ok = self.cap.isOpened()
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or fps
        self.resolucion = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self._cond = threading.Condition()
        self._frame, self._t, self._n, self._fin = None, 0.0, 0, False
        # El hilo arranca en el primer leer(): asi el calentamiento de la IA no se come el inicio de un video.
        self._hilo = threading.Thread(target=self._bucle, daemon=True)

    def _bucle(self):
        periodo, siguiente = 1 / self.fps, time.perf_counter()
        while not self._fin:
            ok, frame = self.cap.read()
            if ok and not self.es_camara:  # un video se reproduce a su velocidad real, no tan rapido como se pueda
                siguiente += periodo
                time.sleep(max(0.0, siguiente - time.perf_counter()))
            with self._cond:
                if ok:
                    self._frame, self._t, self._n = frame, time.perf_counter(), self._n + 1
                else:
                    self._fin = True
                self._cond.notify_all()

    def leer(self, ultimo_n):
        """Espera un fotograma mas nuevo que ultimo_n. Devuelve (n, t_captura, frame) o None si se acabo."""
        if self.ok and not self._hilo.is_alive() and not self._fin:
            self._hilo.start()
        with self._cond:
            # El primer fotograma puede tardar varios segundos (webcam o decodificador arrancando).
            self._cond.wait_for(lambda: self._n > ultimo_n or self._fin, timeout=2.0 if ultimo_n else 10.0)
            if self._n <= ultimo_n:
                return None
            return self._n, self._t, self._frame

    def cerrar(self):
        self._fin = True
        if self._hilo.is_alive():
            self._hilo.join(timeout=1)
        self.cap.release()
