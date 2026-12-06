"""HUD (interfaz sobre el video) dibujada con OpenCV: paneles translucidos, esqueleto y barra de sonido."""
import time
from datetime import datetime
from functools import lru_cache

import cv2
import numpy as np

from demo_violencia import EDICION, ESQUELETO, KP_CONF, MUNECAS, NARIZ, tipo_arma

# Colores BGR
ACENTO = (255, 200, 40)  # cian: personas
OK = (120, 210, 90)  # verde
ALERTA = (70, 60, 255)  # rojo
AMBAR = (40, 190, 255)  # amarillo: voz
TEXTO = (240, 240, 240)
TENUE = (150, 150, 150)
FONDO = (18, 18, 18)
FUENTE = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA


@lru_cache(maxsize=32)
def _relleno(forma, color):
    """Imagen de un solo color. Los paneles miden casi siempre lo mismo: crearla en cada fotograma
    costaba ~0.35 ms por panel (~2 ms con la zona restringida); reutilizada, la mezcla baja a ~0.02 ms."""
    return np.full(forma, color, np.uint8)


def _panel(img, x1, y1, x2, y2, alpha=0.6, color=FONDO):
    """Rectangulo oscuro translucido (recortado al borde de la imagen)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(int(x1), 0), max(int(y1), 0), min(int(x2), w), min(int(y2), h)
    if x2 > x1 and y2 > y1:
        roi = img[y1:y2, x1:x2]
        cv2.addWeighted(roi, 1 - alpha, _relleno(roi.shape, color), alpha, 0, dst=roi)


def _texto(img, s, x, y, escala, color=TEXTO, grosor=1):
    cv2.putText(img, s, (int(x), int(y)), FUENTE, escala, color, grosor, AA)


def _ancho(s, escala, grosor=1):
    return cv2.getTextSize(s, FUENTE, escala, grosor)[0][0]


def _esquinas(img, x1, y1, x2, y2, color, grosor):
    """Caja solo con las esquinas marcadas: mas limpia que un rectangulo completo."""
    largo = int(0.2 * min(x2 - x1, y2 - y1))
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * largo, cy), color, grosor, AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * largo), color, grosor, AA)


def _etiqueta(img, s, x, y, color, f):
    """Etiqueta pequena con fondo del color dado, anclada abajo-izquierda en (x, y)."""
    esc = 0.45 * f
    tw = _ancho(s, esc)
    th = int(18 * f)
    x, y = int(x), max(int(y), th)
    cv2.rectangle(img, (x, y - th), (x + tw + int(10 * f), y), color, -1)
    _texto(img, s, x + 5 * f, y - 5 * f, esc, FONDO)


def dibujar_personas(img, persons, fast, avisos=()):
    """fast: ids que acaban de golpear (rojo); avisos: ids con un aviso, merodeo o corriendo (ambar)."""
    f = img.shape[1] / 960
    g = max(1, round(2 * f))
    for pid, box, k in persons:
        col = ALERTA if pid in fast else AMBAR if pid in avisos else ACENTO
        x1, y1, x2, y2 = map(int, box)
        _esquinas(img, x1, y1, x2, y2, col, g)
        for a, b in ESQUELETO:
            if k[a, 2] > KP_CONF and k[b, 2] > KP_CONF:
                cv2.line(img, (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1])), col, g, AA)
        for i, (x, y, c) in enumerate(k):
            if c > KP_CONF:
                es_muneca = i in MUNECAS
                cv2.circle(img, (int(x), int(y)), int((6 if es_muneca else 3) * f) + 1,
                           ALERTA if es_muneca else TEXTO, -1, AA)
        # Etiqueta sobre la cabeza si se ve la nariz; si no, sobre la caja.
        lx, ly = (k[NARIZ, 0] - 25 * f, k[NARIZ, 1] - 45 * f) if k[NARIZ, 2] > KP_CONF else (x1, y1 - 4)
        _etiqueta(img, f"PERSONA {pid}", lx, ly, col, f)


def dibujar_armas(img, cajas):
    """cajas: [(x1, y1, x2, y2, nombre)]. Arma de fuego en rojo, arma blanca en ambar."""
    f = img.shape[1] / 960
    for x1, y1, x2, y2, nombre in cajas:
        tipo = tipo_arma(nombre)
        col = ALERTA if tipo == "arma de fuego" else AMBAR
        _esquinas(img, x1, y1, x2, y2, col, max(2, round(3 * f)))
        _etiqueta(img, tipo.upper(), x1, y1 - 4, col, f)


def dibujar_zona(img, zona, provisional=False):
    """Zona restringida: rojo translucido con borde y rotulo. provisional: mientras se arrastra con el raton."""
    if zona is None:
        return
    f = img.shape[1] / 960
    x1, y1, x2, y2 = map(int, zona)
    if not provisional:
        _panel(img, x1, y1, x2, y2, alpha=0.18, color=ALERTA)
    cv2.rectangle(img, (x1, y1), (x2, y2), ALERTA, max(1, round(2 * f)), AA)
    _etiqueta(img, "ZONA RESTRINGIDA", x1, y1 + int(18 * f), ALERTA, f)


def _barra_sonido(img, x, y, ancho, alto, nivel, f):
    """Barra segmentada: verde (normal), amarilla (fuerte), roja (muy fuerte)."""
    n = 28
    gap = max(1, round(2 * f))
    seg = (ancho - gap * (n - 1)) / n
    llenos = round(nivel * n)
    for i in range(n):
        sx = int(x + i * (seg + gap))
        if i < llenos:
            col = OK if i < 0.6 * n else AMBAR if i < 0.85 * n else ALERTA
        else:
            col = (55, 55, 55)
        cv2.rectangle(img, (sx, int(y)), (int(sx + seg), int(y + alto)), col, -1)


def _barra(img, x, y, ancho, alto, valor):
    """Barra continua con color segun el valor: verde -> ambar -> rojo."""
    col = OK if valor < 0.35 else AMBAR if valor < 0.5 else ALERTA
    cv2.rectangle(img, (int(x), int(y)), (int(x + ancho), int(y + alto)), (55, 55, 55), -1)
    cv2.rectangle(img, (int(x), int(y)), (int(x + ancho * valor), int(y + alto)), col, -1)


def _reticula(img, f):
    """Mira central fina, estilo camara de vigilancia."""
    h, w = img.shape[:2]
    cx, cy, r, g = w // 2, h // 2, int(14 * f), int(6 * f)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cv2.line(img, (cx + dx * g, cy + dy * g), (cx + dx * (g + r), cy + dy * (g + r)), TENUE, 1, AA)
    cv2.circle(img, (cx, cy), 1, TENUE, -1, AA)


def dibujar_hud(img, alert, reasons, tel, voz=None, eventos=(), avisos=()):
    """tel: dict con gpu, fps, inf_ms, vram, res, personas, amenaza (0..1).
    eventos: [(hora, texto, nivel)] del mas nuevo al mas viejo; nivel True = alerta, "aviso" o False.
    avisos: motivos de nivel aviso (ambar) cuando no hay alerta."""
    h, w = img.shape[:2]
    f = w / 960
    m = int(16 * f)  # margen
    _reticula(img, f)
    x_cabecera = _cabecera(img, f, m)
    _estado(img, f, m, alert, reasons, avisos, tel.get("amenaza", 0.0), x_cabecera)
    _telemetria(img, f, m, tel)
    if voz is not None:
        _audio(img, f, m, voz)
    if eventos:
        _registro(img, f, m, list(eventos))
    ayuda = "q salir  |  f pantalla completa  |  arrastra con el raton: zona restringida  |  z borrar zona"
    _texto(img, ayuda, (w - _ancho(ayuda, 0.36 * f)) / 2, h - m, 0.36 * f, TENUE)


def _cabecera(img, f, m):
    """Arriba centro: marca, modo local, punto REC parpadeante y reloj. Devuelve su borde izquierdo."""
    marca = "VIGIA AI"
    sub = f"{EDICION.upper()}  |  100% LOCAL  |  " + datetime.now().strftime("%H:%M:%S")
    pw = max(_ancho(marca, 0.62 * f, 2), _ancho(sub, 0.4 * f)) + int(56 * f)
    x0 = (img.shape[1] - pw) // 2
    _panel(img, x0, m, x0 + pw, m + int(50 * f))
    if int(time.time() * 2) % 2:
        cv2.circle(img, (x0 + int(18 * f), m + int(18 * f)), int(5 * f), ALERTA, -1, AA)
    _texto(img, marca, x0 + (pw - _ancho(marca, 0.62 * f, 2)) / 2, m + 24 * f, 0.62 * f, TEXTO, 2)
    _texto(img, sub, x0 + (pw - _ancho(sub, 0.4 * f)) / 2, m + 42 * f, 0.4 * f, ACENTO)
    return x0


def _estado(img, f, m, alert, reasons, avisos, amenaza, x_cabecera):
    """Arriba izquierda: SISTEMA NORMAL (verde), AVISO (ambar) o ALERTA (rojo), motivos y nivel de amenaza."""
    aviso = not alert and bool(avisos)
    violencia = any(r.startswith(("golpe", "patada", "contacto")) for r in reasons)
    titulo = ("ALERTA: VIOLENCIA DETECTADA" if violencia else "ALERTA DE SEGURIDAD") if alert else \
        "AVISO" if aviso else "SISTEMA NORMAL"
    col = ALERTA if alert else AMBAR if aviso else OK
    motivos = list(reasons if alert else avisos)
    detalle = " | ".join(motivos)
    # Sin invadir la cabecera: si no cabe, los primeros motivos y "+N" (el resto va al REGISTRO y al PDF)
    limite = x_cabecera - 2 * m - 50 * f
    for k in range(len(motivos) - 1, 0, -1):
        if _ancho(detalle, 0.44 * f) <= limite:
            break
        detalle = " | ".join(motivos[:k]) + f"  +{len(motivos) - k}"
    esc = 0.56 * f
    pw = max(_ancho("ALERTA: VIOLENCIA DETECTADA", esc, 2), _ancho(detalle, 0.44 * f)) + int(50 * f)
    ph = int((96 if alert or aviso else 78) * f)
    _panel(img, m, m, m + pw, m + ph, color=(30, 20, 90) if alert else (10, 45, 70) if aviso else FONDO)
    cv2.circle(img, (m + int(19 * f), m + int(20 * f)), int(6 * f), col, -1, AA)
    _texto(img, titulo, m + 34 * f, m + 27 * f, esc, TEXTO, 2)
    y = m + 27 * f
    if alert or aviso:
        y += 22 * f
        _texto(img, detalle, m + 34 * f, y, 0.44 * f, (200, 200, 255) if alert else (170, 225, 255))
    _texto(img, "NIVEL DE AMENAZA", m + 14 * f, y + 24 * f, 0.38 * f, TENUE)
    pct = f"{amenaza:.0%}"
    _texto(img, pct, m + pw - 14 * f - _ancho(pct, 0.38 * f), y + 24 * f, 0.38 * f, TEXTO)
    _barra(img, m + 14 * f, y + 32 * f, pw - 28 * f, 7 * f, amenaza)
    if alert:  # toda la imagen enmarcada en rojo
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), ALERTA, max(3, round(5 * f)))


def _telemetria(img, f, m, tel):
    """Arriba derecha: FPS grande y una fila por dato (perfil, GPU, modelo, inferencia...)."""
    w = img.shape[1]
    fps = f"{tel.get('fps', 0):.0f}"
    filas = [("PERFIL", tel.get("perfil", "--")), ("GPU", tel["gpu"].replace("NVIDIA GeForce ", "")),
             ("MODELO", tel.get("modelo", "--")), ("INFERENCIA", f"{tel.get('inf_ms', 0):.0f} ms"),
             ("VRAM", tel.get("vram", "--")), ("VIDEO", tel.get("res", "--")),
             ("PERSONAS", str(tel.get("personas", 0)))]
    bat = tel.get("bateria")  # % si esta en bateria, None con cargador
    if bat is not None:
        filas.append(("ENERGIA", f"BATERIA {bat}% | AHORRO"))
    esc = 0.4 * f
    pw = max(int(220 * f), max(_ancho(k, esc) + _ancho(v, esc) for k, v in filas) + int(48 * f))
    ph = int((54 + 19 * len(filas)) * f)
    x0 = w - m - pw
    _panel(img, x0, m, w - m, m + ph)
    _texto(img, fps, x0 + 14 * f, m + 38 * f, 1.0 * f, TEXTO, 2)
    _texto(img, "FPS", x0 + 20 * f + _ancho(fps, 1.0 * f, 2), m + 38 * f, 0.45 * f, TENUE)
    for i, (k, v) in enumerate(filas):
        yy = m + (64 + 19 * i) * f
        _texto(img, k, x0 + 14 * f, yy, esc, TENUE)
        col = (ALERTA if bat < 20 else AMBAR) if k == "ENERGIA" else TEXTO
        _texto(img, v, w - m - 14 * f - _ancho(v, esc), yy, esc, col)


def _audio(img, f, m, voz):
    """Abajo izquierda: barra de sonido, dB y lo que se oye (sonido de peligro, voz o la clase que domina)."""
    hablando, etiqueta, p, nivel = voz.estado()
    pw, ph = int(300 * f), int(78 * f)
    x0, y0 = m, img.shape[0] - m - ph
    _panel(img, x0, y0, x0 + pw, y0 + ph)
    _texto(img, "AUDIO  YAMNet", x0 + 14 * f, y0 + 22 * f, 0.4 * f, TENUE)
    db = f"{-60 + 60 * nivel:5.0f} dB"
    _texto(img, db, x0 + pw - 14 * f - _ancho(db, 0.4 * f), y0 + 22 * f, 0.4 * f, TENUE)
    _barra_sonido(img, x0 + 14 * f, y0 + 32 * f, pw - 28 * f, 12 * f, nivel, f)
    peligro = getattr(voz, "sonidos", dict)()  # {categoria: prob} de disparos, gritos, alarmas...
    if peligro:
        cat, pp = max(peligro.items(), key=lambda kv: kv[1])
        _texto(img, f"{cat.upper()}  {pp:.0%}", x0 + 14 * f, y0 + 66 * f, 0.52 * f,
               AMBAR if cat in ("grito", "golpe") else ALERTA, 2)
    elif hablando:
        _texto(img, f"HABLANDO  {p:.0%}", x0 + 14 * f, y0 + 66 * f, 0.52 * f, AMBAR, 2)
    else:
        _texto(img, etiqueta[:32], x0 + 14 * f, y0 + 66 * f, 0.48 * f, TEXTO)


def _registro(img, f, m, eventos):
    """Abajo derecha: ultimos eventos con hora. Alertas en rojo, avisos en ambar."""
    h, w = img.shape[:2]
    esc = 0.38 * f
    pw = int(300 * f)
    ph = int((34 + 18 * len(eventos)) * f)
    x0, y0 = w - m - pw, h - m - ph
    _panel(img, x0, y0, w - m, h - m)
    _texto(img, "REGISTRO", x0 + 14 * f, y0 + 22 * f, 0.4 * f, TENUE)
    for i, (hora, texto, nivel) in enumerate(eventos):
        yy = y0 + (42 + 18 * i) * f
        _texto(img, hora, x0 + 14 * f, yy, esc, TENUE)
        _texto(img, texto[:34], x0 + 82 * f, yy, esc, AMBAR if nivel == "aviso" else ALERTA if nivel else TEXTO)
