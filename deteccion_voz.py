"""Deteccion de voz en tiempo real con YAMNet (Google, via Kaggle Models) sobre el microfono.

YAMNet clasifica audio en 521 clases (AudioSet). Aqui se usa para saber si alguien habla.
Ademas mide el volumen (dBFS) para la barra de sonido del HUD.
Corre en un hilo aparte (en CPU: es un modelo muy ligero) para no frenar el video.
"""
import csv
import threading

import numpy as np

SR = 16000  # YAMNet espera audio mono a 16 kHz
N_YAMNET = 15600  # 0.975 s: lo que analiza YAMNet de una vez
BLOQUE = 800  # 50 ms: la barra de sonido se actualiza 20 veces por segundo
BLOQUES_POR_YAMNET = 10  # YAMNet cada 0.5 s sobre el ultimo ~1 s de audio
DB_MIN = -60.0  # silencio en la barra
CAIDA = 0.85  # la barra sube al instante y baja suave (por bloque)
# tfhub.dev ya no sirve modelos: YAMNet se publica ahora en Kaggle Models.
YAMNET_KAGGLE = "google/yamnet/tensorFlow2/yamnet"
CLASES_VOZ = {"Speech", "Child speech, kid speaking", "Conversation",
              "Narration, monologue", "Babbling", "Whispering"}


def es_voz(scores, nombres, umbral=0.3):
    """scores: probabilidad media por clase (521,). Devuelve (hablando, clase_top, prob_voz)."""
    idx = [i for i, n in enumerate(nombres) if n in CLASES_VOZ]
    p = float(scores[idx].max())
    return p >= umbral, nombres[int(scores.argmax())], p


def nivel_audio(audio):
    """Volumen del bloque en 0..1 para la barra: -60 dBFS -> 0, 0 dBFS -> 1."""
    db = 20 * np.log10(np.sqrt(np.mean(np.square(audio))) + 1e-10)
    return float(np.clip((db - DB_MIN) / -DB_MIN, 0.0, 1.0))


class DetectorVoz:
    def __init__(self, mic=None, umbral=0.3):
        self.mic = mic  # indice del microfono (None = el predeterminado de Windows)
        self.umbral = umbral
        self._lock = threading.Lock()
        self._voz = (False, "cargando YAMNet...", 0.0)
        self._nivel = 0.0
        self._stop = threading.Event()
        self._hilo = threading.Thread(target=self._bucle, daemon=True)

    def start(self):
        self._hilo.start()
        return self

    def stop(self):
        self._stop.set()
        self._hilo.join(timeout=2)

    def estado(self):
        """(hablando, clase_top, prob_voz, nivel 0..1)"""
        with self._lock:
            return (*self._voz, self._nivel)

    def _bucle(self):
        try:
            import kagglehub
            import sounddevice as sd
            import tensorflow as tf

            # YAMNet es diminuto: 2 hilos bastan y asi no le roba CPU al bucle de video (30 FPS estables).
            tf.config.threading.set_intra_op_parallelism_threads(2)
            tf.config.threading.set_inter_op_parallelism_threads(1)
            modelo = tf.saved_model.load(kagglehub.model_download(YAMNET_KAGGLE))  # se cachea la 1a vez
            with tf.io.gfile.GFile(modelo.class_map_path().numpy().decode()) as f:
                nombres = [r["display_name"] for r in csv.DictReader(f)]
            buf = np.zeros(N_YAMNET, np.float32)  # ultimo ~1 s de audio
            with sd.InputStream(samplerate=SR, channels=1, dtype="float32", device=self.mic) as stream:
                with self._lock:
                    self._voz = (False, "escuchando...", 0.0)
                i = 0
                while not self._stop.is_set():
                    audio = stream.read(BLOQUE)[0][:, 0]
                    buf = np.concatenate((buf[BLOQUE:], audio))
                    with self._lock:
                        self._nivel = max(nivel_audio(audio), self._nivel * CAIDA)
                    i += 1
                    if i % BLOQUES_POR_YAMNET == 0:
                        voz = es_voz(modelo(buf)[0].numpy().mean(axis=0), nombres, self.umbral)
                        with self._lock:
                            self._voz = voz
        except Exception as e:  # sin microfono o sin red: el video sigue funcionando
            from demo_violencia import aviso_permisos

            ayuda = "\n" + aviso_permisos("Microfono") if "InputStream" in str(e) else ""
            print(f"[voz] desactivada: {e}{ayuda}")
            with self._lock:
                self._voz, self._nivel = (False, "sin microfono", 0.0), 0.0
