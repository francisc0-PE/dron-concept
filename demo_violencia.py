"""Analisis de video en tiempo real con YOLOv8s + OpenCV, inferencia solo en GPU NVIDIA (CUDA, FP16).

- yolov8s-pose.pt: detecta y sigue personas con su esqueleto (17 puntos clave COCO).
- yolov8s.pt: detecta objetos peligrosos (cuchillo, bate, tijeras).
- ViolenceAnalyzer: heuristica que combina golpes rapidos, contacto entre personas y armas.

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

WEAPONS = {"knife", "baseball bat", "scissors"}
KP_CONF = 0.5  # confianza minima de un punto clave para usarlo
MAX_GAP_S = 0.5  # si una persona desaparece mas que esto, no se mide velocidad


def _touch(a, b):
    """True si dos cajas (x1, y1, x2, y2) se solapan."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class ViolenceAnalyzer:
    """Heuristica de violencia sobre pose + objetos.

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
        self.alert_until = -1.0
        self.reasons = []

    def update(self, t, persons, weapons):
        """persons: [(id, caja xyxy, kpts[17, 3])], weapons: [nombres]. Devuelve (alerta, motivos)."""
        fast = set()
        current = {}
        for pid, box, kpts in persons:
            wr = kpts[list(MUNECAS)]  # list(): una tupla indexaria otra dimension
            current[pid] = (t, wr)
            if pid not in self.prev:
                continue
            pt, pwr = self.prev[pid]
            dt = t - pt
            ok = (wr[:, 2] > KP_CONF) & (pwr[:, 2] > KP_CONF)
            if not (0 < dt <= MAX_GAP_S) or not ok.any():
                continue
            height = max(box[3] - box[1], 1.0)  # normaliza: da igual lo cerca que estes de la camara
            speed = np.linalg.norm(wr[ok, :2] - pwr[ok, :2], axis=1).max() / height / dt
            if speed > self.speed_thr:
                fast.add(pid)
        self.prev = current
        self.fast = fast

        reasons = []
        if fast:
            reasons.append("golpe rapido")
            if any(_touch(a[1], b[1]) for i, a in enumerate(persons) for b in persons[i + 1:]
                   if a[0] in fast or b[0] in fast):
                reasons.append("contacto entre personas")
        if weapons:
            reasons.append("arma: " + ", ".join(sorted(set(weapons))))

        # Exigir varios eventos en una ventana corta evita falsas alarmas de un solo frame.
        self.events.append(bool(reasons))
        if reasons and sum(self.events) >= self.min_hits:
            self.alert_until = t + self.hold_s
            self.reasons = reasons
        return t < self.alert_until, self.reasons

    def amenaza(self):
        """Nivel de amenaza 0..1 segun la densidad de eventos recientes (la alerta salta hacia 0.5)."""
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
    det_cada = pf["det_cada"]  # el detector de armas corre 1 de cada N fotogramas: libera GPU para la pose
    prioridad = perfiles.modo_rendimiento()
    # GPU 0 en FP16: ~2x mas rapido y la mitad de VRAM (cabe de sobra en 6 GB).
    # ByteTrack en vez de BoT-SORT: la camara esta fija, la compensacion de movimiento solo costaria ~4 ms.
    opts = {"device": 0, "quantize": 16, "conf": conf, "verbose": False}
    opts_pose = {**opts, "persist": True, "tracker": "bytetrack.yaml"}
    opts_det = {**opts, "classes": None}
    torch.backends.cudnn.benchmark = True  # elige los kernels mas rapidos para el tamano fijo de 720p
    vram_total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU {gpu} | perfil {pf['nombre']} ({pf['equipo']}) | prioridad alta: {'si' if prioridad else 'no'}")
    # Sin cargador (p. ej. en un restaurante): modo ahorro automatico para mantener 30 FPS y alargar la bateria.
    nivel = perfiles.bateria()
    if nivel is not None:
        ligero, det_cada = True, max(det_cada, perfiles.DET_CADA_BATERIA)
        print(f"Bateria {nivel}%: modo ahorro (YOLOv8n, armas 1 de cada {det_cada} fotogramas). "
              "Con cargador se usa YOLOv8s.")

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
        """Carga los modelos, los calienta, graba el CUDA Graph y mide la inferencia real por fotograma.
        Todo antes de abrir la ventana: la 1a inferencia compila kernels (~1 s) y el grafo necesita
        el tamano real de entrada."""
        pose, det = YOLO(pesos[0]), YOLO(pesos[1])  # se descargan solos la primera vez
        opts_det["classes"] = [i for i, nombre in det.names.items() if nombre in WEAPONS]
        for _ in range(3):
            pose.track(dummy, **opts_pose)
            det.predict(dummy, **opts_det)
        acelerado = acelerar(pose) and acelerar(det)
        for _ in range(3):
            pose.track(dummy, **opts_pose)
            det.predict(dummy, **opts_det)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(30):
            pose.track(dummy, **opts_pose)
            if i % det_cada == 0:
                det.predict(dummy, **opts_det)
        torch.cuda.synchronize()
        return pose, det, acelerado, (time.perf_counter() - t0) / 30 * 1000

    # Red de seguridad: si YOLOv8s no cabe en el presupuesto de 30 FPS en esta maquina, YOLOv8n.
    pesos = perfiles.LIGEROS if ligero else perfiles.NORMALES
    pose, det, acelerado, ms = preparar(pesos)
    if ms > perfiles.PRESUPUESTO_MS and not ligero:
        print(f"Inferencia {ms:.1f} ms > {perfiles.PRESUPUESTO_MS:.0f} ms: cambio a YOLOv8n para mantener 30 FPS")
        del pose, det
        torch.cuda.empty_cache()
        pesos = perfiles.LIGEROS
        pose, det, acelerado, ms = preparar(pesos)
    modelo = "YOLOv8n" if pesos == perfiles.LIGEROS else "YOLOv8s"
    print(f"Modelo {modelo} | CUDA Graph: {'activo' if acelerado else 'no disponible'} | "
          f"inferencia medida {ms:.1f} ms (presupuesto {perfiles.PRESUPUESTO_MS:.0f} ms)")

    analyzer = ViolenceAnalyzer(speed_thr=speed)
    eventos = deque(maxlen=5)  # registro de incidentes que se ve en el HUD
    carpeta_alertas = Path("alertas")
    vistos, armas, alerta_previa = set(), [], False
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
            if cuenta % det_cada == 0:
                dr = det.predict(frame, **opts_det)[0]
                armas = [(*b, det.names[int(c)]) for b, c in zip(dr.boxes.xyxy.int().tolist(), dr.boxes.cls)]
            persons = []
            if pr.boxes.id is not None and pr.keypoints is not None:
                persons = list(zip(pr.boxes.id.int().tolist(),
                                   pr.boxes.xyxy.cpu().numpy(),
                                   pr.keypoints.data.cpu().numpy()))
            tel["inf_ms"] = 0.9 * tel["inf_ms"] + 0.1 * (time.perf_counter() - t0) * 1000

            alert, reasons = analyzer.update(t, persons, [a[4] for a in armas])
            hora = datetime.now().strftime("%H:%M:%S")
            for pid, _, _ in persons:
                if pid not in vistos:
                    vistos.add(pid)
                    eventos.appendleft((hora, f"Persona detectada  ID {pid}", False))

            hud.dibujar_personas(frame, persons, analyzer.fast)
            hud.dibujar_armas(frame, armas)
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
                # Si se desenchufa en plena demo: menos busquedas de armas al momento (el modelo se queda,
                # recargarlo congelaria la imagen ~3 s).
                det_cada = pf["det_cada"] if tel["bateria"] is None else max(pf["det_cada"], perfiles.DET_CADA_BATERIA)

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
