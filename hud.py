"""HUD (interfaz sobre el video) dibujada con OpenCV: paneles translucidos, esqueleto y barra de sonido."""
import cv2
import numpy as np

from demo_violencia import ESQUELETO, KP_CONF, MUNECAS, NARIZ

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


def _panel(img, x1, y1, x2, y2, alpha=0.6, color=FONDO):
    """Rectangulo oscuro translucido (recortado al borde de la imagen)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(int(x1), 0), max(int(y1), 0), min(int(x2), w), min(int(y2), h)
    if x2 > x1 and y2 > y1:
        roi = img[y1:y2, x1:x2]
        roi[:] = (roi * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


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


def dibujar_personas(img, persons, fast):
    f = img.shape[1] / 960
    g = max(1, round(2 * f))
    for pid, box, k in persons:
        col = ALERTA if pid in fast else ACENTO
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
        _etiqueta(img, f"ID {pid}", lx, ly, col, f)


def dibujar_armas(img, cajas):
    """cajas: [(x1, y1, x2, y2, nombre)]"""
    f = img.shape[1] / 960
    for x1, y1, x2, y2, nombre in cajas:
        _esquinas(img, x1, y1, x2, y2, ALERTA, max(2, round(3 * f)))
        _etiqueta(img, nombre.upper(), x1, y1 - 4, ALERTA, f)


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


def dibujar_hud(img, alert, reasons, fps, n_people, disp, voz):
    h, w = img.shape[:2]
    f = w / 960
    m = int(16 * f)  # margen

    # Estado (arriba izquierda)
    titulo = "ALERTA: POSIBLE VIOLENCIA" if alert else "SISTEMA NORMAL"
    col = ALERTA if alert else OK
    esc = 0.62 * f
    pw = max(_ancho(titulo, esc, 2), _ancho(" | ".join(reasons), 0.48 * f) if alert else 0) + int(52 * f)
    ph = int((70 if alert else 44) * f)
    _panel(img, m, m, m + pw, m + ph, color=(30, 20, 90) if alert else FONDO)
    cv2.circle(img, (m + int(20 * f), m + int(22 * f)), int(7 * f), col, -1, AA)
    _texto(img, titulo, m + 36 * f, m + 29 * f, esc, TEXTO, 2)
    if alert:
        _texto(img, " | ".join(reasons), m + 36 * f, m + 56 * f, 0.48 * f, (200, 200, 255))
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), ALERTA, max(3, round(5 * f)))

    # Sistema (arriba derecha)
    filas = [disp.replace("NVIDIA GeForce ", ""), f"{fps:4.1f} FPS", f"{n_people} persona" + ("" if n_people == 1 else "s")]
    esc = 0.48 * f
    pw = max(_ancho(s, esc) for s in filas) + int(28 * f)
    _panel(img, w - m - pw, m, w - m, m + int((14 + 22 * len(filas)) * f))
    for i, s in enumerate(filas):
        _texto(img, s, w - m - pw + 14 * f, m + (30 + 22 * i) * f, esc, TEXTO if i == 0 else TENUE)

    # Audio (abajo izquierda)
    if voz is not None:
        hablando, etiqueta, p, nivel = voz.estado()
        pw, ph = int(340 * f), int(78 * f)
        x0, y0 = m, h - m - ph
        _panel(img, x0, y0, x0 + pw, y0 + ph)
        _texto(img, "AUDIO  YAMNet", x0 + 14 * f, y0 + 22 * f, 0.42 * f, TENUE)
        db = f"{-60 + 60 * nivel:5.0f} dB"
        _texto(img, db, x0 + pw - 14 * f - _ancho(db, 0.42 * f), y0 + 22 * f, 0.42 * f, TENUE)
        _barra_sonido(img, x0 + 14 * f, y0 + 32 * f, pw - 28 * f, 12 * f, nivel, f)
        if hablando:
            _texto(img, f"HABLANDO  {p:.0%}", x0 + 14 * f, y0 + 66 * f, 0.55 * f, AMBAR, 2)
        else:
            _texto(img, etiqueta[:32], x0 + 14 * f, y0 + 66 * f, 0.5 * f, TEXTO)

    _texto(img, "q / ESC para salir", w - m - _ancho("q / ESC para salir", 0.4 * f), h - m, 0.4 * f, TENUE)
