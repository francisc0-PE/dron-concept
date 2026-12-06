"""Deteccion de video con RF-DETR (Roboflow, Apache 2.0) y seguimiento ByteTrack (paquete trackers, Apache 2.0).

- Personas: RF-DETR Keypoint (17 puntos COCO) + ByteTrack. Devuelve [(id, caja xyxy, kpts[17, 3])].
- Armas: RF-DETR Small. Con COCO preentrenado solo reconoce cuchillos; las armas de fuego necesitan un modelo
  propio entrenado: si existe armas.pth junto a este archivo se usa ese (ver "Armas de fuego" en el README).

Los pesos se descargan solos la primera vez (main.py --preparar) a ~/.cache/roboflow. La red corre en FP16 dentro
de un CUDA Graph: la GPU repite una secuencia de kernels ya grabada en vez de que Python lance cientos de kernels
pequenos por fotograma (~29 ms -> ~20 ms). Grabarlo propio cuesta ~1 s; el modo cudagraph de RF-DETR tarda ~30 s.
"""
import logging
import threading
import warnings
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from torch.utils._pytree import tree_map

logging.getLogger("rf-detr").setLevel(logging.ERROR)  # su aviso de "no optimizado" es falso: lo optimizamos aqui

# Mientras se graba un CUDA Graph ningun otro hilo puede usar la GPU (la grabacion fallaria).
# YAMNet, que corre en la GPU desde su propio hilo, toma este mismo cerrojo en cada inferencia.
CERROJO_GPU = threading.Lock()
MULTIPLO = 24  # RF-DETR: la resolucion de entrada debe ser multiplo de 24 (parche 12 x 2 ventanas)
RUTA_ARMAS = Path(__file__).with_name("armas.pth")


class GrafoCUDA(torch.nn.Module):
    """Graba la red una vez y la reproduce con una sola llamada. Tamano de entrada fijo; otro tamano usa la red normal."""

    def __init__(self, red):
        super().__init__()
        self.red = red
        self.grafo = None

    def forward(self, x, *args, **kwargs):
        if self.grafo is not None and x.shape != self.entrada.shape:
            return self.red(x, *args, **kwargs)
        if self.grafo is None:
            self._grabar(x)
        self.entrada.copy_(x)
        self.grafo.replay()
        # Copia la salida: el grafo reutiliza sus buffers en la siguiente reproduccion.
        return tree_map(lambda t: t.clone() if isinstance(t, torch.Tensor) else t, self.salida)

    def _grabar(self, x):
        self.entrada = x.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):  # calentamiento obligatorio antes de grabar
            for _ in range(3):
                self.red(self.entrada)
        torch.cuda.current_stream().wait_stream(s)
        self.grafo = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.grafo):
            self.salida = self.red(self.entrada)


def _predictor(modelo):
    """Predictor en FP16 con la red dentro de un CUDA Graph, y tres pasadas de calentamiento. Con CERROJO_GPU tomado."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # el trazado de la red avisa de cosas que no afectan
        p = modelo.inference(dtype=torch.float16, compile_backend="torchscript")
        contexto = getattr(getattr(p, "_native_model", None), "model", None)
        red = getattr(contexto, "inference_model", None)
        if isinstance(red, torch.nn.Module):  # atributo interno de rfdetr 1.13 (version fijada en requirements.txt)
            contexto.inference_model = GrafoCUDA(red)
        else:  # shortcut: si rfdetr cambia ese atributo, su propio CUDA Graph funciona igual pero tarda ~30 s en crearse
            p = modelo.inference(dtype=torch.float16, compile_backend="cudagraph")
        for _ in range(3):
            p.predict(np.zeros((64, 64, 3), np.uint8), threshold=0.5, include_source_image=False)
    return p


def seguir(tracker, cajas, conf, kpts):
    """Pasa las detecciones por ByteTrack. cajas (N,4), conf (N,), kpts (N,17,3).
    Devuelve [(id, caja, kpts)] de las personas con track confirmado. ByteTrack puede reordenar y descartar
    detecciones: los puntos del esqueleto viajan dentro de data para seguir pegados a su caja."""
    det = sv.Detections(xyxy=np.asarray(cajas, np.float32).reshape(-1, 4), confidence=np.asarray(conf, np.float32),
                        class_id=np.zeros(len(cajas), int), data={"kpts": np.asarray(kpts, np.float32).reshape(-1, 17, 3)})
    salida = tracker.update(det)  # se llama tambien sin detecciones: asi los tracks envejecen
    if len(salida) == 0 or salida.tracker_id is None:
        return []
    return [(int(i), c, k) for i, c, k in zip(salida.tracker_id, salida.xyxy, salida.data["kpts"]) if i >= 0]


class Personas:
    def __init__(self, conf, resolucion, buffer_perdida, iou_minimo):
        from rfdetr import RFDETRKeypointPreview
        from trackers import ByteTrackTracker

        if resolucion % MULTIPLO:
            raise SystemExit(f"config.toml [rendimiento]: la resolucion {resolucion} debe ser multiplo de {MULTIPLO} "
                             f"(por ejemplo {resolucion // MULTIPLO * MULTIPLO or MULTIPLO}).")
        with CERROJO_GPU:
            self.red = _predictor(RFDETRKeypointPreview(resolution=resolucion))
        self.conf = conf
        # Una persona nueva solo se emite tras 2 fotogramas seguidos (minimum_consecutive_frames por defecto):
        # un parpadeo del detector no consume un numero de "Persona N".
        self.tracker = ByteTrackTracker(lost_track_buffer=buffer_perdida, track_activation_threshold=conf,
                                        high_conf_det_threshold=conf, minimum_iou_threshold=iou_minimo)

    def __call__(self, bgr):
        r = self.red.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), threshold=self.conf, include_source_image=False)
        if len(r) == 0:
            return seguir(self.tracker, [], [], [])
        kpts = np.concatenate([r.xy, r.keypoint_confidence[..., None]], axis=2)
        return seguir(self.tracker, r.data["xyxy"], r.detection_confidence, kpts)


class Armas:
    def __init__(self, conf, nombres):
        """nombres: clases que cuentan como arma; el resto de lo que vea el modelo se ignora."""
        from rfdetr import RFDETRSmall

        with CERROJO_GPU:
            self.red = _predictor(RFDETRSmall(pretrain_weights=str(RUTA_ARMAS)) if RUTA_ARMAS.exists() else RFDETRSmall())
        self.conf, self.nombres = conf, set(nombres)

    def __call__(self, bgr):
        """[(x1, y1, x2, y2, nombre)] de las armas vistas en este fotograma."""
        r = self.red.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), threshold=self.conf, include_source_image=False)
        return [(*map(int, b), n) for b, n in zip(r.xyxy, r.data["class_name"]) if n in self.nombres]
