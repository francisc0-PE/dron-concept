"""Deteccion de voz en tiempo real con YAMNet (Google, via Kaggle Models) sobre el microfono.

YAMNet clasifica audio en 521 clases (AudioSet). Aqui se usa para saber si alguien habla.
Corre en un hilo aparte (en CPU: es un modelo muy ligero) para no frenar el video.
"""
import csv
import threading

import numpy as np

SR = 16000  # YAMNet espera audio mono a 16 kHz
VENTANA_S = 0.975  # duracion de cada bloque que analiza YAMNet
# tfhub.dev ya no sirve modelos: YAMNet se publica ahora en Kaggle Models.
YAMNET_KAGGLE = "google/yamnet/tensorFlow2/yamnet"
CLASES_VOZ = {"Speech", "Child speech, kid speaking", "Conversation",
              "Narration, monologue", "Babbling", "Whispering"}


def es_voz(scores, nombres, umbral=0.3):
    """scores: probabilidad media por clase (521,). Devuelve (hablando, clase_top, prob_voz)."""
    idx = [i for i, n in enumerate(nombres) if n in CLASES_VOZ]
    p = float(scores[idx].max())
    return p >= umbral, nombres[int(scores.argmax())], p


class DetectorVoz:
    def __init__(self, mic=None, umbral=0.3):
        self.mic = mic  # indice del microfono (None = el predeterminado de Windows)
        self.umbral = umbral
        self._lock = threading.Lock()
        self._estado = (False, "cargando YAMNet...", 0.0)
        self._stop = threading.Event()
        self._hilo = threading.Thread(target=self._bucle, daemon=True)

    def start(self):
        self._hilo.start()
        return self

    def stop(self):
        self._stop.set()
        self._hilo.join(timeout=2)

    def estado(self):
        with self._lock:
            return self._estado

    def _set(self, estado):
        with self._lock:
            self._estado = estado

    def _bucle(self):
        try:
            import kagglehub
            import sounddevice as sd
            import tensorflow as tf

            modelo = tf.saved_model.load(kagglehub.model_download(YAMNET_KAGGLE))  # se cachea la 1a vez
            with tf.io.gfile.GFile(modelo.class_map_path().numpy().decode()) as f:
                nombres = [r["display_name"] for r in csv.DictReader(f)]
            n = int(SR * VENTANA_S)
            with sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=self.mic) as stream:
                self._set((False, "escuchando...", 0.0))
                while not self._stop.is_set():
                    audio, _ = stream.read(n)
                    scores, _, _ = modelo(audio[:, 0])
                    self._set(es_voz(scores.numpy().mean(axis=0), nombres, self.umbral))
        except Exception as e:  # sin microfono o sin red: el video sigue funcionando
            from demo_violencia import aviso_permisos

            ayuda = "\n" + aviso_permisos("Microfono") if "InputStream" in str(e) else ""
            print(f"[voz] desactivada: {e}{ayuda}")
            self._set((False, "error de microfono", 0.0))
