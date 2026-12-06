"""Analisis de video en tiempo real con YOLOv8s + OpenCV, inferencia solo en GPU NVIDIA (CUDA, FP16).

- yolov8s-pose.pt: detecta y sigue personas con su esqueleto (17 puntos clave COCO).
- armas.pt: YOLO-World (vocabulario abierto) con clases de armas de fuego y armas blancas.
- ViolenceAnalyzer: patrones sobre la pose, las armas, la zona restringida y los sonidos de YAMNet.
  Alertas: golpes, golpe en la cara, patada, manos arriba, persona en el suelo, arma (en mano), disparo,
  rotura, alarma, intrusion. Avisos: merodeo, persona corriendo, aglomeracion, grito o golpe sin violencia.
- Al salir: informe PDF de incidentes con sus capturas (informe.py).

Se ejecuta desde main.py (orquestador).
"""
import hashlib
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from config import ajuste

# Puntos clave COCO:
# 0 nariz, 1-2 ojos, 3-4 orejas, 5-6 hombros, 7-8 codos, 9-10 munecas,
# 11-12 caderas, 13-14 rodillas, 15-16 tobillos
# Listas (no tuplas): k[MUNECAS] da las filas de las dos munecas; con una tupla NumPy indexaria otra dimension.
EDICION = "Mano de Hierro"  # segunda version: umbrales estrictos (deteccion antes y con menos margen)
NARIZ = 0
MUNECAS = [9, 10]
HOMBROS, CADERAS, RODILLAS, TOBILLOS = [5, 6], [11, 12], [13, 14], [15, 16]
ESQUELETO = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
# Clases del detector de armas (armas.pt). COCO no tiene pistolas: se usa YOLO-World con estas palabras.
FUEGO = ("pistol", "handgun", "rifle", "shotgun", "gun")
BLANCAS = ("knife", "machete", "dagger")
KP_CONF = ajuste("yolo", "kp_conf", 0.5, 1.0)  # confianza minima de un punto clave para usarlo
SOSTENER_S = ajuste("patrones", "sostener_s", 1.0)  # manos arriba / persona en el suelo cuentan si duran al menos esto
MAX_GAP_S = 0.5  # si una persona desaparece mas que esto, no se mide velocidad
RADIO_CARA = ajuste("patrones", "radio_cara", 0.6)  # muneca a menos de 0.6 anchos de hombros (~25 cm) de la nariz = mano en la cara
CORRER = ajuste("patrones", "correr", 1.5)  # el centro del cuerpo a mas de 1.5 alturas de cuerpo por segundo = corriendo (andar ~0.8)
QUIETO = ajuste("patrones", "quieto", 0.75)  # moverse menos de 0.75 alturas de cuerpo desde donde empezo = sigue en el mismo sitio
# Resto de valores ajustables en config.toml (los comentarios de cada uno estan alli)
CONF_PERSONAS = ajuste("yolo", "conf", 0.45, 1.0)
CONF_ARMAS = ajuste("yolo", "conf_armas", 0.30, 1.0)
IOU = ajuste("yolo", "iou", 0.7, 1.0)
VELOCIDAD_GOLPE = ajuste("patrones", "velocidad_golpe", 2.5)
GOLPES_MIN = ajuste("patrones", "golpes_minimos", 3)
VENTANA = ajuste("patrones", "ventana", 10)
DURACION_ALERTA_S = ajuste("patrones", "duracion_alerta_s", 2.0)
MERODEO_S = ajuste("patrones", "merodeo_s", 20.0)
AGLOMERACION = ajuste("patrones", "aglomeracion", 4)


def _escala(kpts, height):
    """Ancho de hombros (~40 cm en un adulto); si no se ven los hombros, 0.4 de la altura de la caja.
    El ancho de hombros no cambia si la camara encuadra el cuerpo entero o solo de la cintura arriba."""
    h = kpts[HOMBROS]
    if (h[:, 2] > KP_CONF).all():
        return max(np.linalg.norm(h[0, :2] - h[1, :2]), 1.0)
    return 0.4 * height


def _cerca(munecas, narices, radio):
    """bool por muneca: punto fiable y a menos de `radio` de alguna nariz."""
    if not narices:
        return np.zeros(len(munecas), bool)
    d = np.linalg.norm(munecas[:, None, :2] - np.array(narices)[None], axis=2).min(axis=1)
    return (d < radio) & (munecas[:, 2] > KP_CONF)


def _visibles(k, idx):
    return (k[idx, 2] > KP_CONF).all()


def _manos_arriba(k):
    """Las dos munecas por encima de la nariz (asalto o rendicion)."""
    return _visibles(k, MUNECAS + [NARIZ]) and (k[MUNECAS, 1] < k[NARIZ, 1]).all()


def _en_el_suelo(k):
    """Torso (centro de hombros -> centro de caderas) a mas de 60 grados de la vertical: tumbado."""
    if not _visibles(k, HOMBROS + CADERAS):
        return False
    dx, dy = k[HOMBROS, :2].mean(0) - k[CADERAS, :2].mean(0)
    return abs(dy) < 0.58 * abs(dx)  # tan(30 grados) = 0.58


def _de_pie(k):
    """Cuerpo entero a la vista y erguido: la pierna (cadera -> tobillo) se ve mucho mas larga que el torso.
    Sentado, el muslo apunta a la camara y la pierna se ve corta: asi los clientes sentados no 'merodean'."""
    if not _visibles(k, HOMBROS + CADERAS + TOBILLOS):
        return False
    torso = k[CADERAS, 1].mean() - k[HOMBROS, 1].mean()
    return torso > 0 and k[TOBILLOS, 1].mean() - k[CADERAS, 1].mean() > 1.3 * torso


def _pies(box, k):
    """Punto de apoyo de la persona: entre los tobillos si se ven; si no, el centro de la caja."""
    if _visibles(k, TOBILLOS):
        return k[TOBILLOS, :2].mean(0)
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def _en_caja(puntos, caja, margen=0.0):
    """bool por punto: fiable y dentro de la caja (x1, y1, x2, y2) ampliada `margen` px por cada lado."""
    x1, y1, x2, y2 = caja
    x, y = puntos[:, 0], puntos[:, 1]
    return (puntos[:, 2] > KP_CONF) & (x > x1 - margen) & (x < x2 + margen) & (y > y1 - margen) & (y < y2 + margen)


def tipo_arma(nombre):
    return "arma de fuego" if nombre in FUEGO else "arma blanca"


def _misma_arma(a, b):
    """Dos detecciones (x1, y1, x2, y2, nombre) son la misma arma: misma familia y en el mismo sitio
    (centros a menos de un ancho de caja en horizontal y un alto en vertical). Dos objetos distintos en
    lados opuestos no se confirman."""
    ancho, alto = max(a[2] - a[0], b[2] - b[0]), max(a[3] - a[1], b[3] - b[1])
    return (tipo_arma(a[4]) == tipo_arma(b[4]) and abs(a[0] + a[2] - b[0] - b[2]) / 2 <= ancho
            and abs(a[1] + a[3] - b[1] - b[3]) / 2 <= alto)


def _se_solapan(a, b):
    """True si dos cajas (x1, y1, x2, y2) se solapan."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def quien(ids):
    """[1] -> 'Persona 1'; [1, 2, 3] -> 'Personas 1, 2 y 3'; [] -> ''."""
    ids = [str(i) for i in ids]
    if len(ids) < 2:
        return f"Persona {ids[0]}" if ids else ""
    return f"Personas {', '.join(ids[:-1])} y {ids[-1]}"


def con_autor(motivo, autores):
    """'golpe en la cara' + {..: [1]} -> 'golpe en la cara (Persona 1)'. Sin autor (solo audio), tal cual."""
    q = quien(autores.get(motivo, ()))
    return f"{motivo} ({q})" if q else motivo


class ViolenceAnalyzer:
    """Patrones de violencia y de riesgo sobre la pose, las armas y el audio.

    Devuelve alertas (rojo: violencia, armas, disparos, intrusion...) y deja en self.avisos los
    avisos (ambar: merodeo, aglomeracion, persona corriendo, grito o golpe sin violencia visible).

    shortcut: no es un clasificador de acciones entrenado; para produccion entrenar un modelo
    temporal (p. ej. sobre el dataset RWF-2000) y usar esto solo como pre-filtro.
    """

    def __init__(self, speed_thr=VELOCIDAD_GOLPE, window=VENTANA, min_hits=GOLPES_MIN, hold_s=DURACION_ALERTA_S,
                 merodeo_s=MERODEO_S, aglomeracion=AGLOMERACION):
        self.speed_thr = speed_thr  # velocidad de muneca en "alturas de cuerpo por segundo"
        self.events = deque(maxlen=window)
        self.min_hits = min_hits
        self.hold_s = hold_s
        self.prev = {}  # id -> (t, kpts[17, 3]) del fotograma anterior
        self.fast = set()  # ids que golpearon en el ultimo frame (se dibujan en rojo)
        self.candidatos = set()  # ids cuya mano acaba de entrar rapido en una cara (falta confirmar)
        self.desde = {}  # (id, patron) -> t en que empezo un patron que debe sostenerse
        self.merodeo_s, self.aglomeracion = merodeo_s, aglomeracion
        self.ancla = {}  # id -> (t, punto) desde que esta de pie sin moverse del sitio (merodeo)
        self.recorrido = {}  # id -> ultimos ~0.5 s de (t, centro) para saber si corre
        self.avisos, self.ids_aviso = [], set()
        # Quien causo cada motivo: {motivo: [ids]} de la alerta en curso y de los avisos (vacio si es solo audio)
        self.autores, self._autores_alerta = {}, {}
        self.t = 0.0
        self.alert_until = -1.0
        self.reasons = []

    def _sostenido(self, pid, patron, t, activo):
        """True si el patron lleva SOSTENER_S seguidos activo para esa persona."""
        if not activo:
            self.desde.pop((pid, patron), None)
            return False
        return t - self.desde.setdefault((pid, patron), t) >= SOSTENER_S

    def update(self, t, persons, armas=(), sonidos=(), zona=None):
        """persons: [(id, caja xyxy, kpts[17, 3])]; armas: [(x1, y1, x2, y2, nombre)] ya confirmadas;
        sonidos: categorias de peligro oidas (disparo, grito, alarma, rotura, golpe);
        zona: (x1, y1, x2, y2) restringida o None. Devuelve (alerta, motivos)."""
        fast, candidatos, cara, patada = set(), set(), False, False
        patrones = []  # motivos inmediatos: ya filtrados en el tiempo o confirmados por dos senales
        avisos, ids_aviso = [], set()
        autores = defaultdict(set)
        current = {}
        ids = {pid for pid, _, _ in persons}
        self.desde = {k: v for k, v in self.desde.items() if k[0] in ids or k[0] is None}
        self.ancla = {k: v for k, v in self.ancla.items() if k in ids}
        self.recorrido = {k: v for k, v in self.recorrido.items() if k in ids}
        if self._sostenido(None, "aglomeracion", t, len(persons) >= self.aglomeracion):
            avisos.append("aglomeracion")
            autores["aglomeracion"] |= ids
        narices = [k[NARIZ, :2] for _, _, k in persons if k[NARIZ, 2] > KP_CONF]
        for pid, box, kpts in persons:
            wr = kpts[MUNECAS]
            current[pid] = (t, kpts)
            if self._sostenido(pid, "manos", t, _manos_arriba(kpts)):
                patrones.append("manos arriba")
                autores["manos arriba"].add(pid)
            if self._sostenido(pid, "suelo", t, _en_el_suelo(kpts)):
                patrones.append("persona en el suelo")
                autores["persona en el suelo"].add(pid)
            height = max(box[3] - box[1], 1.0)  # normaliza: da igual lo cerca que estes de la camara
            centro = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            if zona is not None:
                x, y = _pies(box, kpts)
                if zona[0] <= x <= zona[2] and zona[1] <= y <= zona[3]:
                    patrones.append("intrusion en zona restringida")
                    autores["intrusion en zona restringida"].add(pid)
            # Corriendo: el centro del cuerpo avanza mas de CORRER alturas por segundo durante ~0.5 s.
            rec = self.recorrido.setdefault(pid, deque(maxlen=15))
            rec.append((t, centro))
            if t - rec[0][0] >= 0.3 and np.linalg.norm(centro - rec[0][1]) / height / (t - rec[0][0]) > CORRER:
                avisos.append("persona corriendo")
                autores["persona corriendo"].add(pid)
                ids_aviso.add(pid)
            # Merodeo: de pie y sin salir de un radio pequeno durante merodeo_s segundos.
            t0, ancla = self.ancla.get(pid, (t, centro))
            if not _de_pie(kpts) or np.linalg.norm(centro - ancla) > QUIETO * height:
                t0, ancla = t, centro
            self.ancla[pid] = (t0, ancla)
            if t - t0 >= self.merodeo_s:
                avisos.append("merodeo")
                autores["merodeo"].add(pid)
                ids_aviso.add(pid)
            radio = RADIO_CARA * _escala(kpts, height)
            # Golpe en la cara, paso 2: un fotograma despues la mano SIGUE en la cara (hubo impacto).
            # Si ya no esta, era un salto del punto clave o la mano paso de largo: se descarta.
            if pid in self.candidatos and _cerca(wr, narices, 1.5 * radio).any():
                cara = True
                autores["golpe en la cara"].add(pid)  # el autor es el dueno de la mano
            if pid not in self.prev:
                continue
            pt, pk = self.prev[pid]
            pwr = pk[MUNECAS]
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
            # Patada: un tobillo rapido que sube por encima de la rodilla de la otra pierna (al andar no pasa).
            tb, ptb, rod = kpts[TOBILLOS], pk[TOBILLOS], kpts[RODILLAS[::-1]]
            ok_t = (tb[:, 2] > KP_CONF) & (ptb[:, 2] > KP_CONF) & (rod[:, 2] > KP_CONF)
            rapidos = np.linalg.norm(tb[:, :2] - ptb[:, :2], axis=1) / height / dt > self.speed_thr
            if (ok_t & rapidos & (tb[:, 1] < rod[:, 1])).any():
                patada = True
                fast.add(pid)
                autores["patada"].add(pid)
        self.prev = current
        self.fast = fast
        self.candidatos = candidatos
        self.t = t

        # Armas: confirmadas en dos pasadas seguidas del detector. En la mano = una muneca dentro de la caja.
        armados = set()  # ids con un arma de fuego en la mano
        for *caja, nombre in armas:
            margen = 0.25 * max(caja[2] - caja[0], caja[3] - caja[1])
            en_mano = {pid for pid, _, k in persons if _en_caja(k[MUNECAS], caja, margen).any()}
            motivo = tipo_arma(nombre) + (" en mano" if en_mano else "")
            patrones.insert(0, motivo)
            autores[motivo] |= en_mano  # arma solo visible: sin autor
            if tipo_arma(nombre) == "arma de fuego":
                armados |= en_mano

        # Audio. Disparo, rotura y alarma alertan solos; un disparo con un arma de fuego a la vista es la
        # senal mas fuerte (imagen + sonido). Grito y golpe solos son aviso: confirman la violencia que se ve.
        if "disparo" in sonidos:
            fuego = any(tipo_arma(a[4]) == "arma de fuego" for a in armas)
            patrones.insert(0, "arma de fuego + disparo" if fuego else "disparo")
            autores["arma de fuego + disparo"] |= armados
        if "rotura" in sonidos:
            patrones.append("rotura de cristales")
        if "alarma" in sonidos:
            patrones.append("alarma sonando")
        violencia = cara or patada or bool(fast)
        refuerzo = [txt for cat, txt in (("grito", "grito"), ("golpe", "sonido de golpe")) if cat in sonidos]
        if not violencia:
            avisos += refuerzo
            refuerzo = []

        reasons = list(dict.fromkeys(patrones))  # sin repetidos, en orden
        if cara:
            reasons.insert(0, "golpe en la cara")
        elif patada:
            reasons.append("patada")
        elif fast:
            reasons.append("golpe rapido")
            autores["golpe rapido"] |= fast
        if fast:
            pares = [(a[0], b[0]) for i, a in enumerate(persons) for b in persons[i + 1:]
                     if (a[0] in fast or b[0] in fast) and _se_solapan(a[1], b[1])]
            if pares:
                reasons.append("contacto entre personas")
                autores["contacto entre personas"] |= {p for par in pares for p in par}
        reasons += refuerzo
        self.avisos, self.ids_aviso = list(dict.fromkeys(avisos)), ids_aviso
        self.autores = {a: sorted(autores[a]) for a in self.avisos}
        # Exigir varios eventos en una ventana corta evita falsas alarmas de un solo frame. Los patrones ya
        # confirmados (golpe en la cara, armas, sonidos, manos arriba, suelo, zona, golpe + grito) cuentan
        # como min_hits: alerta al momento.
        self.events.extend([bool(reasons)] * (self.min_hits if cara or patrones or refuerzo else 1))
        if reasons and sum(self.events) >= self.min_hits:
            self.alert_until = t + self.hold_s
            self.reasons = reasons
            self._autores_alerta = {r: sorted(autores[r]) for r in reasons}
            # Contador a cero tras cada alerta: los eventos que ya la dispararon no se reutilizan, asi
            # retirar la mano o moverse despues no la vuelve a disparar. Otra alerta exige pruebas nuevas.
            self.events.clear()
        if t < self.alert_until:
            self.autores.update(self._autores_alerta)
        return t < self.alert_until, self.reasons

    def amenaza(self):
        """Nivel de amenaza 0..1: maximo durante una alerta; si no, segun la densidad de eventos recientes."""
        if self.t < self.alert_until:
            return 1.0
        return min(1.0, sum(self.events) / (2 * self.min_hits))


class Incidentes:
    """Registro de incidentes de la sesion, para el REGISTRO del HUD y el informe PDF.

    Un incidente nace con cada (motivo, persona) nuevo: un motivo de alerta se apunta una vez por alerta y
    un aviso al aparecer o al reaparecer tras REAPARICION_S. Cada uno guarda su captura y su huella SHA-256
    en un hilo, para no frenar el video."""

    REAPARICION_S = 3.0

    def __init__(self, carpeta="alertas", eventos=None):
        self.carpeta = Path(carpeta)
        self.eventos = eventos if eventos is not None else deque(maxlen=5)  # (hora, texto, nivel) del HUD
        self.lista, self._hilos = [], []
        self._en_alerta, self._visto = set(), {}  # (motivo, persona) ya apuntados / aviso -> ultima vez visto

    def actualizar(self, analizador, alerta, frame, n_personas, t, momento):
        """Tras analizador.update(): apunta lo nuevo. t: reloj del video (s); momento: datetime de ahora."""
        def claves(motivos):  # (motivo, persona), o (motivo, None) si no tiene autor (audio)
            return [(m, p) for m in motivos for p in (analizador.autores.get(m) or [None])]

        if alerta:
            nuevas = [c for c in claves(analizador.reasons) if c not in self._en_alerta]
            self._en_alerta.update(nuevas)
            self._apuntar("alerta", nuevas, frame, n_personas, momento)
        else:
            self._en_alerta.clear()
        avisos = claves(analizador.avisos)
        nuevas = [c for c in avisos if t - self._visto.get(c, -1e9) > self.REAPARICION_S]
        self._visto.update((c, t) for c in avisos)
        if not alerta:
            self._apuntar("aviso", nuevas, frame, n_personas, momento)

    def _apuntar(self, nivel, nuevas, frame, n_personas, momento):
        if not nuevas:
            return
        motivos = list(dict.fromkeys(m for m, _ in nuevas))
        autores = {m: sorted({p for mm, p in nuevas if mm == m and p is not None}) for m in motivos}
        inc = {"hora": momento, "nivel": nivel, "motivos": motivos, "autores": autores, "personas": n_personas,
               "sha256": "", "imagen": str(self.carpeta / f"{nivel}_{momento:%Y%m%d_%H%M%S_%f}.jpg")}
        self.lista.append(inc)
        self._hilos.append(threading.Thread(target=self._evidencia, args=(frame.copy(), inc), daemon=True))
        self._hilos[-1].start()
        texto = " | ".join(con_autor(m, autores) for m in motivos)
        self.eventos.appendleft((f"{momento:%H:%M:%S}", f"{nivel.upper()}  {texto}", True if nivel == "alerta" else "aviso"))

    def _evidencia(self, img, inc):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            self.carpeta.mkdir(exist_ok=True)
            Path(inc["imagen"]).write_bytes(buf.tobytes())
            inc["sha256"] = hashlib.sha256(buf.tobytes()).hexdigest()

    def cerrar(self):
        """Espera a que todas las capturas esten escritas. Devuelve la lista de incidentes."""
        for h in self._hilos:
            h.join()
        return self.lista


class EditorZona:
    """Zona restringida dibujada con el raton (callback de cv2.setMouseCallback): arrastrar la crea."""

    def __init__(self):
        self.zona = None  # (x1, y1, x2, y2) activa
        self.arrastre = None  # (x0, y0, x, y) mientras se arrastra

    def __call__(self, evento, x, y, flags=0, param=None):
        if evento == cv2.EVENT_LBUTTONDOWN:
            self.arrastre = (x, y, x, y)
        elif evento == cv2.EVENT_MOUSEMOVE and self.arrastre:
            self.arrastre = (*self.arrastre[:2], x, y)
        elif evento == cv2.EVENT_LBUTTONUP and self.arrastre:
            x0, y0 = self.arrastre[:2]
            if abs(x - x0) > 20 and abs(y - y0) > 20:  # un clic suelto no crea zona
                self.zona = _ordenada(x0, y0, x, y)
            self.arrastre = None

    @property
    def provisional(self):
        """La zona que se esta arrastrando (o None), para dibujarla mientras tanto."""
        return _ordenada(*self.arrastre) if self.arrastre else None


def _ordenada(x0, y0, x1, y1):
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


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


def run(source="0", conf=CONF_PERSONAS, speed=VELOCIDAD_GOLPE, voz=None, perfil=None, ligero=False, ancho=1280,
        alto=720, conf_armas=CONF_ARMAS, merodeo_s=MERODEO_S, aglomeracion=AGLOMERACION, informe=True):
    """Bucle principal. voz: objeto con .estado() -> (hablando, etiqueta, prob, nivel) y .sonidos(), o None.
    perfil: "ryzen" | "intel" | None (auto por el nombre de la GPU). ligero: forzar YOLOv8n.
    informe: al salir genera el PDF de incidentes y evidencias en informes/."""
    import os
    from datetime import datetime

    import torch
    from ultralytics import YOLO  # import tardio: los tests no necesitan cargar torch

    import hud  # import tardio: hud importa constantes de este modulo
    import perfiles
    from acelerador import acelerar
    from captura import Captura

    gpu = exigir_gpu()
    pf = perfiles.PERFILES[perfil or perfiles.detectar(gpu)]
    prioridad = perfiles.modo_rendimiento()
    # GPU 0 en FP16: ~2x mas rapido y la mitad de VRAM (cabe de sobra en 6 GB).
    # ByteTrack en vez de BoT-SORT: la camara esta fija, la compensacion de movimiento solo costaria ~4 ms.
    opts = {"device": 0, "quantize": 16, "conf": conf, "iou": IOU, "verbose": False}
    opts_pose = {**opts, "persist": True, "tracker": "bytetrack.yaml"}
    opts_det = {**opts, "conf": conf_armas}  # YOLO-World puntua mas bajo que un detector cerrado
    torch.backends.cudnn.benchmark = True  # elige los kernels mas rapidos para el tamano fijo de 720p
    vram_total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU {gpu} | perfil {pf['nombre']} ({pf['equipo']}) | prioridad alta: {'si' if prioridad else 'no'}")
    # Sin cargador: modo ahorro automatico para mantener 30 FPS y alargar la bateria.
    nivel = perfiles.bateria()
    det_cada = perfiles.det_cada(pf, nivel)  # armas 1 de cada N fotogramas: libera GPU para la pose
    if nivel is not None:
        ligero = True
        print(f"Bateria {nivel}%: modo ahorro (YOLOv8n, armas 1 de cada {det_cada} fotogramas). "
              "Con cargador se usa YOLOv8s.")

    cam = Captura(source, ancho, alto)
    if not cam.ok:
        extra = aviso_permisos("Camara") + "\nSi tienes varias camaras, prueba --source 1." if cam.es_camara else ""
        raise SystemExit(f"No se pudo abrir la fuente de video: {source}\n{extra}")
    print(f"Fuente: {cam.resolucion[0]}x{cam.resolucion[1]} @ {cam.fps:.0f} FPS")

    # Se espera a que YAMNet cargue (menos de 1 s) ANTES de calibrar: si compitiera por la CPU durante la
    # medicion, saldria inflada y se elegiria el modelo ligero sin necesidad.
    limite = time.perf_counter() + 20
    while voz is not None and voz.estado()[1] == "cargando YAMNet..." and time.perf_counter() < limite:
        time.sleep(0.1)
    dummy = np.zeros((cam.resolucion[1], cam.resolucion[0], 3), np.uint8)

    def preparar(pesos):
        """Carga los modelos, los calienta, graba los CUDA Graphs y mide la inferencia real por fotograma.
        Todo antes de abrir la ventana: la 1a inferencia compila kernels (~1 s) y el grafo necesita
        el tamano real de entrada."""
        pose = YOLO(pesos)  # se descarga solo la primera vez
        det = YOLO(Path(__file__).with_name("armas.pt"))  # va en el repositorio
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
    pose, det, acelerado, ms = preparar(perfiles.LIGERO if ligero else perfiles.NORMAL)
    if ms > perfiles.PRESUPUESTO_MS and not ligero:
        print(f"Inferencia {ms:.1f} ms > {perfiles.PRESUPUESTO_MS:.0f} ms: cambio a YOLOv8n para mantener 30 FPS")
        del pose, det
        torch.cuda.empty_cache()
        ligero = True
        pose, det, acelerado, ms = preparar(perfiles.LIGERO)
    modelo = "YOLOv8n" if ligero else "YOLOv8s"
    print(f"Modelo {modelo} | CUDA Graph: {'activo' if acelerado else 'no disponible'} | "
          f"inferencia medida {ms:.1f} ms (presupuesto {perfiles.PRESUPUESTO_MS:.0f} ms)")

    analyzer = ViolenceAnalyzer(speed_thr=speed, merodeo_s=merodeo_s, aglomeracion=aglomeracion)
    incidentes = Incidentes("alertas")  # su .eventos es el REGISTRO del HUD
    zona = EditorZona()  # se dibuja arrastrando con el raton sobre el video; z la borra
    # Cada persona recibe un numero propio en orden de aparicion (Persona 1, 2, 3...). El tracker da IDs
    # internos con huecos (1, 2, 5...); se traducen aqui para que todo (HUD, registro, informe) diga lo mismo.
    numeros, presencia = {}, {}  # id del tracker -> numero; numero -> [primera vez, ultima vez] vista
    inicio = datetime.now()
    armas, previas, i_frame = [], [], 0
    tel = {"gpu": gpu, "fps": 0.0, "inf_ms": 0.0, "vram": f"-- / {vram_total:.0f} GB",
           "res": f"{cam.resolucion[0]}x{cam.resolucion[1]}", "personas": 0, "amenaza": 0.0,
           "perfil": pf["nombre"], "modelo": modelo, "bateria": nivel}
    cuenta, t_fps, n = 0, time.perf_counter(), 0
    win = f"VIGIA AI {EDICION} - Vigilancia autonoma con IA local"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, cam.resolucion[0], cam.resolucion[1])
    cv2.setMouseCallback(win, zona)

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
            if i_frame % det_cada == 0:
                dr = det.predict(frame, **opts_det)[0]
                nuevas = [(*b, det.names[int(c)]) for b, c in zip(dr.boxes.xyxy.int().tolist(), dr.boxes.cls)]
                # Solo cuenta un arma vista en dos pasadas seguidas EN EL MISMO SITIO: un falso positivo de un
                # fotograma no alerta. Por eso Mano de Hierro puede bajar la confianza minima a 0.30.
                armas = [a for a in nuevas if any(_misma_arma(a, b) for b in previas)]
                previas = nuevas
            i_frame += 1
            persons = []
            if pr.boxes.id is not None and pr.keypoints is not None:
                persons = [(numeros.setdefault(tid, len(numeros) + 1), box, k) for tid, box, k in
                           zip(pr.boxes.id.int().tolist(), pr.boxes.xyxy.cpu().numpy(), pr.keypoints.data.cpu().numpy())]
            tel["inf_ms"] = 0.9 * tel["inf_ms"] + 0.1 * (time.perf_counter() - t0) * 1000

            sonidos = voz.sonidos() if voz is not None else {}
            alert, reasons = analyzer.update(t, persons, armas, sonidos, zona.zona)
            momento = datetime.now()
            for pid, _, _ in persons:
                if pid not in presencia:
                    incidentes.eventos.appendleft((f"{momento:%H:%M:%S}", f"Persona {pid} detectada", False))
                presencia.setdefault(pid, [momento, momento])[1] = momento

            hud.dibujar_zona(frame, zona.zona)
            hud.dibujar_zona(frame, zona.provisional, provisional=True)
            hud.dibujar_personas(frame, persons, analyzer.fast, analyzer.ids_aviso)
            hud.dibujar_armas(frame, armas)
            tel["personas"] = len(persons)
            tel["amenaza"] = 0.8 * tel["amenaza"] + 0.2 * analyzer.amenaza()
            hud.dibujar_hud(frame, alert, [con_autor(m, analyzer.autores) for m in reasons], tel, voz,
                            incidentes.eventos, [con_autor(m, analyzer.autores) for m in analyzer.avisos])
            incidentes.actualizar(analyzer, alert, frame, len(persons), t, momento)  # captura con el HUD

            cuenta += 1
            ahora = time.perf_counter()
            if ahora - t_fps >= 1.0:  # FPS medidos por segundo completo: numero estable, no salta
                tel["fps"] = cuenta / (ahora - t_fps)
                cuenta, t_fps = 0, ahora
                tel["vram"] = f"{torch.cuda.memory_reserved(0) / 2**30:.1f} / {vram_total:.0f} GB"
                tel["bateria"] = perfiles.bateria()
                # Si se desenchufa en plena demo: menos busquedas de armas al momento (el modelo se queda,
                # recargarlo congelaria la imagen ~3 s).
                det_cada = perfiles.det_cada(pf, tel["bateria"])

            cv2.imshow(win, frame)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tecla == ord("f"):  # pantalla completa
                full = cv2.getWindowProperty(win, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)
            if tecla == ord("z"):
                zona.zona = None
    finally:
        cam.cerrar()
        cv2.destroyAllWindows()
        lista = incidentes.cerrar()  # todas las capturas escritas antes de cerrar el informe
        # El informe se genera solo aqui, al terminar: con q, cerrando la ventana, con Ctrl+C o si algo falla.
        if informe:
            from informe import generar_informe

            print(f"Generando el informe con {len(lista)} incidentes...")
            fuente = (f"Cámara {source}" if cam.es_camara else Path(str(source)).name) + \
                f" ({cam.resolucion[0]}x{cam.resolucion[1]} @ {cam.fps:.0f} FPS)"
            ruta = generar_informe(
                f"informes/informe_{inicio:%Y%m%d_%H%M%S}.pdf",
                {"inicio": inicio, "fin": datetime.now(), "gpu": gpu, "perfil": f"{pf['nombre']} ({pf['equipo']})",
                 "modelos": f"{modelo}-pose + YOLO-World" + (" + YAMNet" if voz is not None else ""),
                 "fuente": fuente, "personas": len(presencia), "presencia": presencia},
                lista)
            print(f"Informe de incidentes: {Path(ruta).resolve()}")
            try:
                os.startfile(ruta)  # lo abre en el visor de PDF de Windows
            except (AttributeError, OSError):
                pass
