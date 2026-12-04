"""Analisis de video en tiempo real con YOLOv8s + OpenCV, inferencia solo en GPU NVIDIA (CUDA, FP16).

- yolov8s-pose.pt: detecta y sigue personas con su esqueleto (17 puntos clave COCO).
- ViolenceAnalyzer: heuristica que combina golpes rapidos, golpes en la cara y contacto entre personas.

Se ejecuta desde main.py (orquestador).
"""
import sys
import time
from collections import deque

import cv2
import numpy as np

# Puntos clave COCO:
# 0 nariz, 1-2 ojos, 3-4 orejas, 5-6 hombros, 7-8 codos, 9-10 munecas,
# 11-12 caderas, 13-14 rodillas, 15-16 tobillos
NARIZ = 0
MUNECAS = (9, 10)
ESQUELETO = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

KP_CONF = 0.5  # confianza minima de un punto clave para usarlo
MAX_GAP_S = 0.5  # si una persona desaparece mas que esto, no se mide velocidad
RADIO_CARA = 0.6  # muneca a menos de 0.6 anchos de hombros (~25 cm) de la nariz = mano en la cara


def _escala(kpts, height):
    """Ancho de hombros (~40 cm en un adulto); si no se ven los hombros, 0.4 de la altura de la caja.
    El ancho de hombros no cambia si la camara encuadra el cuerpo entero o solo de la cintura arriba."""
    h = kpts[[5, 6]]
    if (h[:, 2] > KP_CONF).all():
        return max(np.linalg.norm(h[0, :2] - h[1, :2]), 1.0)
    return 0.4 * height


def _cerca(munecas, narices, radio):
    """bool por muneca: punto fiable y a menos de `radio` de alguna nariz."""
    if not narices:
        return np.zeros(len(munecas), bool)
    d = np.linalg.norm(munecas[:, None, :2] - np.array(narices)[None], axis=2).min(axis=1)
    return (d < radio) & (munecas[:, 2] > KP_CONF)


def _touch(a, b):
    """True si dos cajas (x1, y1, x2, y2) se solapan."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class ViolenceAnalyzer:
    """Heuristica de violencia sobre la pose.

    shortcut: no es un clasificador de acciones entrenado; para produccion entrenar un modelo
    temporal (p. ej. sobre el dataset RWF-2000) y usar esto solo como pre-filtro.
    """

    def __init__(self, speed_thr=2.5, window=10, min_hits=3, hold_s=2.0):
        self.speed_thr = speed_thr  # velocidad de muneca en "alturas de cuerpo por segundo"
        self.events = deque(maxlen=window)
        self.min_hits = min_hits
        self.hold_s = hold_s
        self.prev = {}  # track_id -> (t, munecas[2, 3])
        self.fast = set()  # ids que golpearon en el ultimo frame (se dibujan en rojo)
        self.candidatos = set()  # ids cuya mano acaba de entrar rapido en una cara (falta confirmar)
        self.t = 0.0
        self.alert_until = -1.0
        self.reasons = []

    def update(self, t, persons):
        """persons: [(id, caja xyxy, kpts[17, 3])]. Devuelve (alerta, motivos)."""
        fast, candidatos, cara = set(), set(), False
        current = {}
        narices = [k[NARIZ, :2] for _, _, k in persons if k[NARIZ, 2] > KP_CONF]
        for pid, box, kpts in persons:
            wr = kpts[list(MUNECAS)]  # list(): una tupla indexaria otra dimension
            current[pid] = (t, wr)
            height = max(box[3] - box[1], 1.0)  # normaliza: da igual lo cerca que estes de la camara
            radio = RADIO_CARA * _escala(kpts, height)
            # Golpe en la cara, paso 2: un fotograma despues la mano SIGUE en la cara (hubo impacto).
            # Si ya no esta, era un salto del punto clave o la mano paso de largo: se descarta.
            if pid in self.candidatos and _cerca(wr, narices, 1.5 * radio).any():
                cara = True
            if pid not in self.prev:
                continue
            pt, pwr = self.prev[pid]
            dt = t - pt
            ok = (wr[:, 2] > KP_CONF) & (pwr[:, 2] > KP_CONF)
            if not (0 < dt <= MAX_GAP_S) or not ok.any():
                continue
            rapidas = ok & (np.linalg.norm(wr[:, :2] - pwr[:, :2], axis=1) / height / dt > self.speed_thr)
            if rapidas.any():
                fast.add(pid)
                # Golpe en la cara, paso 1: la muneca rapida ENTRA en la zona de una nariz (propia o ajena)
                # viniendo de fuera. Retirar rapido la mano de la cara no cuenta.
                if (rapidas & _cerca(wr, narices, radio) & ~_cerca(pwr, narices, radio)).any():
                    candidatos.add(pid)
        self.prev = current
        self.fast = fast
        self.candidatos = candidatos
        self.t = t

        reasons = []
        if cara:
            reasons.append("golpe en la cara")
        elif fast:
            reasons.append("golpe rapido")
        if fast:
            if any(_touch(a[1], b[1]) for i, a in enumerate(persons) for b in persons[i + 1:]
                   if a[0] in fast or b[0] in fast):
                reasons.append("contacto entre personas")
        # Exigir varios eventos en una ventana corta evita falsas alarmas de un solo frame. Un golpe en la
        # cara es inequivoco (dura 1-2 fotogramas): cuenta como min_hits eventos y la alerta salta al momento.
        self.events.extend([bool(reasons)] * (self.min_hits if cara else 1))
        if reasons and sum(self.events) >= self.min_hits:
            self.alert_until = t + self.hold_s
            self.reasons = reasons
            # Contador a cero tras cada alerta: los eventos que ya la dispararon no se reutilizan, asi
            # retirar la mano o moverse despues no la vuelve a disparar. Otra alerta exige pruebas nuevas.
            self.events.clear()
        return t < self.alert_until, self.reasons

    def amenaza(self):
        """Nivel de amenaza 0..1: maximo durante una alerta; si no, segun la densidad de eventos recientes."""
        if self.t < self.alert_until:
            return 1.0
        return min(1.0, sum(self.events) / (2 * self.min_hits))


def aviso_permisos(dispositivo):
    """Explica por que Windows no deja abrir la camara/microfono. dispositivo: 'Camara' o 'Microfono'."""
    pagina = "webcam" if dispositivo == "Camara" else "microphone"
    if "PythonSoftwareFoundation" in sys.base_prefix:
        # El Python de la Microsoft Store es una app empaquetada: Windows le aplica sus propios permisos.
        return (f"Tu Python es el de la Microsoft Store y Windows le tiene denegado el acceso a: {dispositivo}.\n"
                f"Solucion: Configuracion > Privacidad y seguridad > {dispositivo} > activa 'Python 3.x'.\n"
                f"Atajo:    start ms-settings:privacy-{pagina}")
    return (f"Revisa Configuracion > Privacidad y seguridad > {dispositivo} (acceso de apps de escritorio)\n"
            "y cierra otras apps que lo esten usando.")


def exigir_gpu():
    """Solo GPU: la demo no corre en CPU. Devuelve el nombre de la GPU NVIDIA."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("No se detecta GPU NVIDIA con CUDA. Revisa el driver y que torch sea la version +cu126 (ver README).")
    return torch.cuda.get_device_name(0)


def run(source="0", conf=0.45, speed=2.5, voz=None, perfil=None, ligero=False, ancho=1280, alto=720):
    """Bucle principal. voz: objeto con .estado() -> (hablando, etiqueta, prob, nivel) o None.
    perfil: "ryzen" | "intel" | None (auto por el nombre de la GPU). ligero: forzar YOLOv8n."""
    import threading
    from datetime import datetime
    from pathlib import Path

    import torch
    from ultralytics import YOLO  # import tardio: los tests no necesitan cargar torch

    import hud  # import tardio: hud importa constantes de este modulo
    import perfiles
    from acelerador import acelerar
    from captura import Captura

    gpu = exigir_gpu()
    clave = perfil or perfiles.detectar(gpu)
    pf = perfiles.PERFILES[clave]
    prioridad = perfiles.modo_rendimiento()
    # GPU 0 en FP16: ~2x mas rapido y la mitad de VRAM (cabe de sobra en 6 GB).
    # ByteTrack en vez de BoT-SORT: la camara esta fija, la compensacion de movimiento solo costaria ~4 ms.
    opts = {"device": 0, "quantize": 16, "conf": conf, "verbose": False}
    opts_pose = {**opts, "persist": True, "tracker": "bytetrack.yaml"}
    torch.backends.cudnn.benchmark = True  # elige los kernels mas rapidos para el tamano fijo de 720p
    vram_total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU {gpu} | perfil {pf['nombre']} ({pf['equipo']}) | prioridad alta: {'si' if prioridad else 'no'}")
    # Sin cargador (p. ej. en un restaurante): modo ahorro automatico para mantener 30 FPS y alargar la bateria.
    nivel = perfiles.bateria()
    if nivel is not None:
        ligero = True
        print(f"Bateria {nivel}%: modo ahorro (YOLOv8n). Con cargador se usa YOLOv8s.")

    cam = Captura(source, ancho, alto)
    if not cam.ok:
        extra = aviso_permisos("Camara") + "\nSi tienes varias camaras, prueba --source 1." if cam.es_camara else ""
        raise SystemExit(f"No se pudo abrir la fuente de video: {source}\n{extra}")
    print(f"Fuente: {cam.resolucion[0]}x{cam.resolucion[1]} @ {cam.fps:.0f} FPS")

    # Cargar TensorFlow compite por la CPU: se espera a YAMNet ANTES de calibrar (si no, la medicion sale
    # inflada y se elegiria el modelo ligero sin necesidad) y para que el video vaya fluido desde el inicio.
    limite = time.perf_counter() + 20
    while voz is not None and voz.estado()[1] == "cargando YAMNet..." and time.perf_counter() < limite:
        time.sleep(0.1)
    dummy = np.zeros((cam.resolucion[1], cam.resolucion[0], 3), np.uint8)

    def preparar(pesos):
        """Carga el modelo, lo calienta, graba el CUDA Graph y mide la inferencia real por fotograma.
        Todo antes de abrir la ventana: la 1a inferencia compila kernels (~1 s) y el grafo necesita
        el tamano real de entrada."""
        pose = YOLO(pesos[0])  # se descarga solo la primera vez
        for _ in range(3):
            pose.track(dummy, **opts_pose)
        acelerado = acelerar(pose)
        for _ in range(3):
            pose.track(dummy, **opts_pose)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            pose.track(dummy, **opts_pose)
        torch.cuda.synchronize()
        return pose, acelerado, (time.perf_counter() - t0) / 30 * 1000

    # Red de seguridad: si YOLOv8s no cabe en el presupuesto de 30 FPS en esta maquina, YOLOv8n.
    pesos = perfiles.LIGEROS if ligero else perfiles.NORMALES
    pose, acelerado, ms = preparar(pesos)
    if ms > perfiles.PRESUPUESTO_MS and not ligero:
        print(f"Inferencia {ms:.1f} ms > {perfiles.PRESUPUESTO_MS:.0f} ms: cambio a YOLOv8n para mantener 30 FPS")
        del pose
        torch.cuda.empty_cache()
        pesos = perfiles.LIGEROS
        pose, acelerado, ms = preparar(pesos)
    modelo = "YOLOv8n" if pesos == perfiles.LIGEROS else "YOLOv8s"
    print(f"Modelo {modelo} | CUDA Graph: {'activo' if acelerado else 'no disponible'} | "
          f"inferencia medida {ms:.1f} ms (presupuesto {perfiles.PRESUPUESTO_MS:.0f} ms)")

    analyzer = ViolenceAnalyzer(speed_thr=speed)
    eventos = deque(maxlen=5)  # registro de incidentes que se ve en el HUD
    carpeta_alertas = Path("alertas")
    vistos, alerta_previa = set(), False
    tel = {"gpu": gpu, "fps": 0.0, "inf_ms": 0.0, "vram": f"-- / {vram_total:.0f} GB",
           "res": f"{cam.resolucion[0]}x{cam.resolucion[1]}", "personas": 0, "amenaza": 0.0,
           "perfil": pf["nombre"], "modelo": modelo, "bateria": nivel}
    cuenta, t_fps, n = 0, time.perf_counter(), 0
    win = "VIGIA AI - Vigilancia autonoma con IA local"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, cam.resolucion[0], cam.resolucion[1])

    try:
        while True:
            r = cam.leer(n)
            if r is None:
                break
            n, t, frame = r
            if cam.es_camara:
                frame = cv2.flip(frame, 1)  # efecto espejo para verte a ti mismo

            t0 = time.perf_counter()
            pr = pose.track(frame, **opts_pose)[0]
            persons = []
            if pr.boxes.id is not None and pr.keypoints is not None:
                persons = list(zip(pr.boxes.id.int().tolist(),
                                   pr.boxes.xyxy.cpu().numpy(),
                                   pr.keypoints.data.cpu().numpy()))
            tel["inf_ms"] = 0.9 * tel["inf_ms"] + 0.1 * (time.perf_counter() - t0) * 1000

            alert, reasons = analyzer.update(t, persons)
            hora = datetime.now().strftime("%H:%M:%S")
            for pid, _, _ in persons:
                if pid not in vistos:
                    vistos.add(pid)
                    eventos.appendleft((hora, f"Persona detectada  ID {pid}", False))

            hud.dibujar_personas(frame, persons, analyzer.fast)
            tel["personas"] = len(persons)
            tel["amenaza"] = 0.8 * tel["amenaza"] + 0.2 * analyzer.amenaza()
            hud.dibujar_hud(frame, alert, reasons, tel, voz, eventos)

            if alert and not alerta_previa:  # inicio de un incidente: registrar y guardar evidencia
                eventos.appendleft((hora, "ALERTA  " + " | ".join(reasons), True))
                carpeta_alertas.mkdir(exist_ok=True)
                ruta = str(carpeta_alertas / f"alerta_{datetime.now():%Y%m%d_%H%M%S}.jpg")
                threading.Thread(target=cv2.imwrite, args=(ruta, frame.copy()), daemon=True).start()
            alerta_previa = alert

            cuenta += 1
            ahora = time.perf_counter()
            if ahora - t_fps >= 1.0:  # FPS medidos por segundo completo: numero estable, no salta
                tel["fps"] = cuenta / (ahora - t_fps)
                cuenta, t_fps = 0, ahora
                tel["vram"] = f"{torch.cuda.memory_reserved(0) / 2**30:.1f} / {vram_total:.0f} GB"
                tel["bateria"] = perfiles.bateria()

            cv2.imshow(win, frame)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tecla == ord("f"):  # pantalla completa
                full = cv2.getWindowProperty(win, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)
    finally:
        cam.cerrar()
        cv2.destroyAllWindows()
