"""Perfiles de hardware: la misma demo ajustada a cada maquina, con red de seguridad automatica.

- ryzen: PC de escritorio (Ryzen 5 5600 + RTX 3060 12 GB, 170 W).
- intel: laptop (i7-12700H + RTX 3060 Laptop 6 GB, 80-130 W segun el fabricante).

Ambas usan YOLOv8s si les da el tiempo; al arrancar se mide la inferencia real y, si no cabe en el
presupuesto de un fotograma a 30 FPS, se pasa sola a YOLOv8n (mas ligero). Sin cargador se usa
YOLOv8n directamente (modo ahorro). La VRAM no limita: la demo usa ~0.3 GB.
"""
import ctypes
import sys

from config import ajuste

PERFILES = {
    "ryzen": {"nombre": "ESCRITORIO", "equipo": "Ryzen 5 5600 + RTX 3060 12 GB",
              "det_cada": ajuste("rendimiento", "det_cada_escritorio", 2)},
    # Mano de Hierro: tambien la laptop busca armas 1 de cada 2 fotogramas (15 veces por segundo); con
    # cargador le sobra margen (pose + armas ~9 ms de 33). Sin cargador baja a DET_CADA_BATERIA.
    "intel": {"nombre": "LAPTOP", "equipo": "i7-12700H + RTX 3060 Laptop 6 GB",
              "det_cada": ajuste("rendimiento", "det_cada_laptop", 2)},
}
NORMAL, LIGERO = "yolov8s-pose.pt", "yolov8n-pose.pt"  # pesos de pose (se descargan con --preparar)
# Inferencia maxima por fotograma (medida al arrancar). De los 33 ms de un fotograma a 30 FPS,
# el resto queda para HUD (~1 ms), pantalla y margen ante picos.
PRESUPUESTO_MS = ajuste("rendimiento", "presupuesto_ms", 16.0)
# En bateria: YOLOv8n y armas 1 de cada 4 fotogramas. La GPU de laptop baja mucho su potencia sin
# cargador y el modelo ligero gasta ~1/3 del computo: 30 FPS estables, menos calor y mas autonomia.
DET_CADA_BATERIA = ajuste("rendimiento", "det_cada_bateria", 4)


def det_cada(perfil, nivel_bateria):
    """Cada cuantos fotogramas se buscan armas: el del perfil, y al menos DET_CADA_BATERIA sin cargador."""
    return perfil["det_cada"] if nivel_bateria is None else max(perfil["det_cada"], DET_CADA_BATERIA)


def detectar(nombre_gpu):
    """Elige el perfil por el nombre de la GPU: las de portatil se llaman '... Laptop GPU'."""
    return "intel" if "laptop" in nombre_gpu.lower() else "ryzen"


def modo_rendimiento():
    """Windows: prioridad alta y sin 'EcoQoS'. En Intel 12a gen evita que Windows mande el proceso
    a los nucleos de eficiencia (E-cores) cuando la ventana pierde el foco. Devuelve True si se aplico."""
    if sys.platform != "win32":
        return False
    try:
        from ctypes import wintypes

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        # Tipos explicitos: un HANDLE es de 64 bits y ctypes lo truncaria a int de 32 (la llamada fallaria).
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        proceso = k.GetCurrentProcess()
        prioridad = k.SetPriorityClass(proceso, 0x80)  # HIGH_PRIORITY_CLASS

        class _Throttling(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

        # ProcessPowerThrottling = 4; ControlMask EXECUTION_SPEED = 1; StateMask 0 = desactivar el ahorro.
        estado = _Throttling(1, 1, 0)
        sin_ecoqos = k.SetProcessInformation(proceso, 4, ctypes.byref(estado), ctypes.sizeof(estado))
        return bool(prioridad and sin_ecoqos)
    except (AttributeError, OSError):
        return False


class _EstadoEnergia(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


def bateria():
    """Porcentaje de bateria si el portatil esta desenchufado; None si esta enchufado o es un PC de escritorio."""
    if sys.platform != "win32":
        return None
    e = _EstadoEnergia()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(e)) or e.ACLineStatus != 0:
        return None
    return min(e.BatteryLifePercent, 100)  # 255 = desconocido
