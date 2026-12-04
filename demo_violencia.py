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

VERDE, ROJO, BLANCO = (0, 200, 0), (0, 0, 255), (255, 255, 255)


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


def dibujar_personas(img, persons, fast):
    for pid, box, k in persons:
        col = ROJO if pid in fast else VERDE
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        for a, b in ESQUELETO:
            if k[a, 2] > KP_CONF and k[b, 2] > KP_CONF:
                cv2.line(img, (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1])), col, 2)
        for i, (x, y, c) in enumerate(k):
            if c > KP_CONF:
                es_muneca = i in MUNECAS
                cv2.circle(img, (int(x), int(y)), 6 if es_muneca else 3, ROJO if es_muneca else BLANCO, -1)
        # Etiqueta sobre la cabeza si se ve la nariz; si no, en la esquina de la caja.
        lx, ly = (k[NARIZ, 0] - 20, k[NARIZ, 1] - 40) if k[NARIZ, 2] > KP_CONF else (x1, y1 - 8)
        cv2.putText(img, f"ID {pid}", (int(lx), max(int(ly), 75)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)


def draw_banner(img, alert, reasons, fps, n_people, disp, voz):
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 60), (0, 0, 220) if alert else (0, 150, 0), -1)
    title = "ALERTA: POSIBLE VIOLENCIA" if alert else "Estado: normal"
    cv2.putText(img, title, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, BLANCO, 2)
    if alert:
        cv2.putText(img, " | ".join(reasons), (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ROJO, 2)
    if voz is not None:
        hablando, etiqueta, p = voz.estado()
        txt = f"MIC: HABLANDO ({p:.0%})" if hablando else f"MIC: {etiqueta[:30]}"
        cv2.putText(img, txt, (12, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255) if hablando else BLANCO, 2)
    cv2.putText(img, f"{disp} | FPS: {fps:.1f} | Personas: {n_people}", (12, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLANCO, 2)


def run(source="0", conf=0.45, speed=2.5, voz=None):
    """Bucle principal de video. voz: objeto con .estado() -> (hablando, etiqueta, prob) o None."""
    from ultralytics import YOLO  # import tardio: los tests no necesitan cargar torch

    disp = "GPU " + exigir_gpu()
    dev, half = 0, True  # GPU 0 en FP16: ~2x mas rapido y la mitad de VRAM (cabe de sobra en 6 GB)
    print(f"Usando {disp}")

    pose = YOLO("yolov8s-pose.pt")  # se descargan solos la primera vez
    det = YOLO("yolov8s.pt")
    weapon_ids = [i for i, n in det.names.items() if n in WEAPONS]

    src = int(source) if str(source).isdigit() else source
    is_cam = isinstance(src, int)
    # CAP_DSHOW abre la webcam mucho mas rapido en Windows
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if is_cam and sys.platform == "win32" else cv2.VideoCapture(src)
    if not cap.isOpened():
        extra = aviso_permisos("Camara") + "\nSi tienes varias camaras, prueba --source 1." if is_cam else ""
        raise SystemExit(f"No se pudo abrir la fuente de video: {source}\n{extra}")

    analyzer = ViolenceAnalyzer(speed_thr=speed)
    fps, last = 0.0, time.perf_counter()
    win = "Demo Vision por Computadora - YOLOv8s"
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if is_cam:
            frame = cv2.flip(frame, 1)  # efecto espejo para verte a ti mismo
        # En un video se usa su propio reloj para que la velocidad no dependa de los FPS del PC.
        t = time.perf_counter() if is_cam else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000

        pr = pose.track(frame, persist=True, conf=conf, device=dev, half=half, verbose=False)[0]
        dr = det(frame, conf=conf, classes=weapon_ids, device=dev, half=half, verbose=False)[0]

        persons = []
        if pr.boxes.id is not None and pr.keypoints is not None:
            persons = list(zip(pr.boxes.id.int().tolist(),
                               pr.boxes.xyxy.cpu().numpy(),
                               pr.keypoints.data.cpu().numpy()))
        weapons = [det.names[int(c)] for c in dr.boxes.cls]
        alert, reasons = analyzer.update(t, persons, weapons)

        out = frame.copy()
        dibujar_personas(out, persons, analyzer.fast)
        for (x1, y1, x2, y2), c in zip(dr.boxes.xyxy.int().tolist(), dr.boxes.cls):
            cv2.rectangle(out, (x1, y1), (x2, y2), ROJO, 3)
            cv2.putText(out, det.names[int(c)].upper(), (x1, max(y1 - 8, 75)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, ROJO, 2)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        draw_banner(out, alert, reasons, fps, len(persons), disp, voz)

        cv2.imshow(win, out)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
