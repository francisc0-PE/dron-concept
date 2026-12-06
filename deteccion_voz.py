"""Deteccion de voz en tiempo real con YAMNet (Google) sobre el microfono.

YAMNet clasifica audio en 521 clases (AudioSet). Aqui se usa para saber si alguien habla.
Ademas mide el volumen (dBFS) para la barra de sonido del HUD.
Corre en la GPU desde un hilo aparte para no frenar el video (~1 ms cada 0.25 s).

YAMNet esta portado a PyTorch (clase Yamnet) con los pesos oficiales exportados a yamnet.npz: da los
mismos resultados que el original de TensorFlow sin instalar TensorFlow (~1.5 GB menos).
"""
import threading
import time
from pathlib import Path

import numpy as np

from config import ajuste

SR = 16000  # YAMNet espera audio mono a 16 kHz
N_YAMNET = 15600  # 0.975 s: lo que analiza YAMNet de una vez
BLOQUE = 800  # 50 ms: la barra de sonido se actualiza 20 veces por segundo
BLOQUES_POR_YAMNET = ajuste("yamnet", "bloques_por_analisis", 5)  # YAMNet cada 0.25 s sobre el ultimo ~1 s de audio (Mano de Hierro: reaccion 2x mas rapida)
DB_MIN = -60.0  # silencio en la barra
CAIDA = 0.85  # la barra sube al instante y baja suave (por bloque)
RUTA_YAMNET = Path(__file__).with_name("yamnet.npz")  # pesos de YAMNet (Apache 2.0), van en el repo
ESTRIDES = (1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1)  # las 13 capas separables de YAMNet (MobileNet v1)
CLASES_VOZ = {"Speech", "Child speech, kid speaking", "Conversation",
              "Narration, monologue", "Babbling", "Whispering"}
# Sonidos de peligro: categoria -> (clases de YAMNet, probabilidad minima). "Glass" no se usa: es el
# tintineo de copas, normal en un local con gente; la rotura es "Shatter" / "Smash, crash" / "Breaking".
SONIDOS = {
    "disparo": ({"Gunshot, gunfire", "Machine gun", "Fusillade", "Artillery fire", "Cap gun", "Explosion"}, ajuste("sonidos", "disparo", 0.35, 1.0)),
    "grito": ({"Screaming", "Shout", "Yell"}, ajuste("sonidos", "grito", 0.4, 1.0)),
    "alarma": ({"Alarm", "Siren", "Civil defense siren", "Fire alarm", "Smoke detector, smoke alarm", "Car alarm",
                "Police car (siren)", "Ambulance (siren)", "Fire engine, fire truck (siren)"}, ajuste("sonidos", "alarma", 0.4, 1.0)),
    "rotura": ({"Shatter", "Smash, crash", "Breaking"}, ajuste("sonidos", "rotura", 0.3, 1.0)),
    "golpe": ({"Slap, smack", "Whack, thwack", "Thump, thud"}, ajuste("sonidos", "golpe", 0.3, 1.0)),
}
UMBRAL_VOZ = ajuste("yamnet", "umbral_voz", 0.3, 1.0)  # probabilidad minima para decir que alguien habla
VIGENCIA_S = ajuste("yamnet", "vigencia_s", 1.5)  # un sonido detectado sigue "activo" este tiempo (YAMNet mira cada 0.25 s)


def es_voz(scores, nombres, umbral=0.3):
    """scores: probabilidad media por clase (521,). Devuelve (hablando, clase_top, prob_voz)."""
    idx = [i for i, n in enumerate(nombres) if n in CLASES_VOZ]
    p = float(scores[idx].max())
    return p >= umbral, nombres[int(scores.argmax())], p


def sonidos_peligro(scores, nombres):
    """{categoria: probabilidad} de los sonidos de peligro que superan su umbral."""
    fuera = {}
    for cat, (clases, umbral) in SONIDOS.items():
        p = max((float(scores[i]) for i, n in enumerate(nombres) if n in clases), default=0.0)
        if p >= umbral:
            fuera[cat] = p
    return fuera


def nivel_audio(audio):
    """Volumen del bloque en 0..1 para la barra: -60 dBFS -> 0, 0 dBFS -> 1."""
    db = 20 * np.log10(np.sqrt(np.mean(np.square(audio))) + 1e-10)
    return float(np.clip((db - DB_MIN) / -DB_MIN, 0.0, 1.0))


def _same(x, k, s):
    """Relleno 'SAME' de TensorFlow: con stride 2 es asimetrico (sobra 1 abajo/derecha), PyTorch no lo hace solo."""
    pads = []
    for n in (x.shape[3], x.shape[2]):  # F.pad: (izq, der, arriba, abajo)
        total = max((-(-n // s) - 1) * s + k - n, 0)
        pads += [total // 2, total - total // 2]
    return pads


class Yamnet:
    """YAMNet en PyTorch: log-mel 64 bandas (STFT 25 ms / 10 ms) + MobileNet v1 + 521 salidas sigmoide."""

    def __init__(self, dispositivo="cuda"):
        import torch

        self.torch, self.dispositivo = torch, dispositivo
        d = np.load(RUTA_YAMNET)
        a_torch = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dispositivo)

        def bn(i):  # BatchNorm de YAMNet: sin gamma, eps 1e-4. Se aplica como x * escala + desplazamiento.
            esc = 1 / np.sqrt(d[f"{i}/moving_variance"] + 1e-4)
            desp = d[f"{i}/beta"] - d[f"{i}/moving_mean"] * esc
            return a_torch(esc.reshape(1, -1, 1, 1)), a_torch(desp.reshape(1, -1, 1, 1))

        # Kernels de TF [alto, ancho, entrada, salida] -> PyTorch [salida, entrada, alto, ancho]
        self.capas = [(a_torch(d["0/kernel"].transpose(3, 2, 0, 1)), 2, 1, *bn(1))]
        i = 2
        for s in ESTRIDES:
            dw = d[f"{i}/depthwise_kernel"].transpose(2, 3, 0, 1)
            self.capas.append((a_torch(dw), s, dw.shape[0], *bn(i + 1)))  # depthwise: un grupo por canal
            self.capas.append((a_torch(d[f"{i + 2}/kernel"].transpose(3, 2, 0, 1)), 1, 1, *bn(i + 3)))
            i += 4
        self.w_fc, self.b_fc = a_torch(d[f"{i}/kernel"]), a_torch(d[f"{i}/bias"])
        self.mel = a_torch(d["mel"])
        self.ventana = torch.hann_window(400, periodic=True, device=dispositivo)
        self.nombres = [str(n) for n in d["nombres"]]

    def __call__(self, audio):
        """audio: N_YAMNET muestras float32 a 16 kHz. Devuelve la probabilidad de cada clase (521,)."""
        torch = self.torch
        F = torch.nn.functional
        from acelerador import CERROJO_GPU

        with CERROJO_GPU, torch.inference_mode():
            x = torch.from_numpy(np.asarray(audio, np.float32)).to(self.dispositivo)
            espectro = torch.fft.rfft(x.unfold(0, 400, 160) * self.ventana, n=512).abs()
            x = torch.log(espectro @ self.mel + 0.001)[None, None]  # log-mel [1, 1, 96, 64]
            for w, s, grupos, esc, desp in self.capas:
                if w.shape[-1] > 1:
                    x = F.pad(x, _same(x, w.shape[-1], s))
                x = F.relu(F.conv2d(x, w, stride=s, groups=grupos) * esc + desp)
            return torch.sigmoid(x.mean((2, 3)) @ self.w_fc + self.b_fc)[0].cpu().numpy()


class DetectorVoz:
    def __init__(self, mic=None, umbral=UMBRAL_VOZ):
        self.mic = mic  # indice del microfono (None = el predeterminado de Windows)
        self.umbral = umbral
        self._lock = threading.Lock()
        self._voz = (False, "cargando YAMNet...", 0.0)
        self._nivel = 0.0
        self._sonidos = {}  # categoria -> (probabilidad, instante perf_counter en que se oyo)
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

    def sonidos(self):
        """{categoria: probabilidad} de los sonidos de peligro oidos en los ultimos VIGENCIA_S segundos."""
        ahora = time.perf_counter()
        with self._lock:
            return {c: p for c, (p, t) in self._sonidos.items() if ahora - t <= VIGENCIA_S}

    def _bucle(self):
        try:
            import sounddevice as sd

            from acelerador import CERROJO_GPU

            with CERROJO_GPU:  # la subida de pesos a la GPU tampoco puede coincidir con una grabacion
                modelo = Yamnet("cuda")
            nombres = modelo.nombres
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
                        scores = modelo(buf)
                        voz = es_voz(scores, nombres, self.umbral)
                        ahora = time.perf_counter()
                        with self._lock:
                            self._voz = voz
                            for cat, p in sonidos_peligro(scores, nombres).items():
                                self._sonidos[cat] = (p, ahora)
        except Exception as e:  # sin microfono: el video sigue funcionando
            from demo_violencia import aviso_permisos

            ayuda = "\n" + aviso_permisos("Microfono") if "InputStream" in str(e) else ""
            print(f"[voz] desactivada: {e}{ayuda}")
            with self._lock:
                self._voz, self._nivel = (False, "sin microfono", 0.0), 0.0
