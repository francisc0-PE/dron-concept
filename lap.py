"""Sustituto de la libreria `lap` en NumPy puro (solo `lapjv`, lo unico que usa el tracker ByteTrack).

Windows 11 con "Control inteligente de aplicaciones" (Smart App Control) bloquea la DLL compilada de
`lap` por ser poco conocida ("An Application Control policy has blocked this file") y el tracking
fallaria. Este archivo esta junto a main.py, asi que Python lo importa antes que el paquete instalado.
Usa el mismo algoritmo (Jonker-Volgenant) que Ultralytics trae en NumPy; con pocas personas es instantaneo.
"""
import numpy as np

__version__ = "0.5.12-numpy"  # Ultralytics comprueba que exista


def lapjv(cost, extend_cost=True, cost_limit=np.inf, return_cost=True):
    """Asignacion de coste minimo. Devuelve (x, y): x[fila] = columna asignada o -1; y[columna] = fila o -1."""
    from ultralytics.utils.ops import linear_sum_assignment

    cost = np.asarray(cost, float)
    x, y = np.full(cost.shape[0], -1), np.full(cost.shape[1], -1)
    if cost.size:
        for i, j in zip(*linear_sum_assignment(np.minimum(cost, cost_limit))):
            if cost[i, j] <= cost_limit:  # por encima del limite: mejor dejarlos sin pareja
                x[i], y[j] = j, i
    if return_cost:
        return cost[x >= 0, x[x >= 0]].sum(), x, y
    return x, y
