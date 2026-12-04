"""Acelerador CUDA Graph para YOLOv8 (sin dependencias extra).

Con una sola imagen por fotograma, YOLOv8s en PyTorch esta limitado por la CPU: Python lanza
cientos de kernels pequenos y la GPU pasa la mayor parte del tiempo esperando (~14 ms por
fotograma frente a ~2.5 ms de computo real). Un CUDA Graph graba esa secuencia de kernels una
vez y luego la reproduce con una sola llamada, asi la inferencia cuesta casi solo el computo.

Requisito: tamano de entrada fijo (720p -> 384x640 tras el letterbox de Ultralytics). Si llega
otro tamano, se usa la red normal.
"""
import torch
from torch.utils._pytree import tree_map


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
    backend.model = GrafoCUDA(red)
    return True
