"""Acelerador CUDA Graph para YOLOv8 (sin dependencias extra).

Con una sola imagen por fotograma, YOLOv8s en PyTorch esta limitado por la CPU: Python lanza
cientos de kernels pequenos y la GPU pasa la mayor parte del tiempo esperando (~14 ms por
fotograma frente a ~2.5 ms de computo real). Un CUDA Graph graba esa secuencia de kernels una
vez y luego la reproduce con una sola llamada, asi la inferencia cuesta casi solo el computo.

Requisito: tamano de entrada fijo (720p -> 384x640 tras el letterbox de Ultralytics). Si llega
otro tamano, se usa la red normal.
"""
import threading

import torch
from torch.utils._pytree import tree_map

# Mientras se graba un CUDA Graph ningun otro hilo puede usar la GPU (la grabacion fallaria).
# YAMNet, que corre en la GPU desde su propio hilo, toma este mismo cerrojo en cada inferencia.
CERROJO_GPU = threading.Lock()


class GrafoCUDA(torch.nn.Module):
    def __init__(self, red):
        super().__init__()
        self.red = red
        self.grafo = None

    def forward(self, x, *args, **kwargs):
        if self.grafo is not None and x.shape != self.entrada.shape:
            return self.red(x, *args, **kwargs)  # otro tamano: camino normal
        if self.grafo is None:
            self._grabar(x)
        self.entrada.copy_(x)
        self.grafo.replay()
        # Copia la salida: el grafo reutiliza sus buffers en la siguiente reproduccion.
        return tree_map(lambda t: t.clone() if isinstance(t, torch.Tensor) else t, self.salida)

    def _grabar(self, x):
        with CERROJO_GPU:
            self._grabar_sin_cerrojo(x)

    def _grabar_sin_cerrojo(self, x):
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


def acelerar(modelo_yolo):
    """Envuelve la red de un YOLO de Ultralytics ya usado al menos una vez (predictor creado).
    Devuelve True si se aplico."""
    backend = getattr(getattr(modelo_yolo, "predictor", None), "model", None)
    backend = getattr(backend, "backend", backend)  # Ultralytics >= 8.4 guarda la red en AutoBackend.backend
    red = getattr(backend, "model", None)
    if not isinstance(red, torch.nn.Module) or isinstance(red, GrafoCUDA):
        return False
    if isinstance(getattr(red, "txt_feats", None), torch.Tensor):
        # YOLO-World guarda sus clases de texto fuera de los buffers: se quedan en CPU y el grafo no admite copias CPU->GPU.
        red.txt_feats = red.txt_feats.to(next(red.parameters()).device)
    backend.model = GrafoCUDA(red)
    return True
