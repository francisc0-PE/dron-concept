"""Self-test de la heuristica (no necesita webcam ni modelos). Ejecutar: python test_analizador.py"""
import numpy as np

from demo_violencia import ViolenceAnalyzer
from deteccion_voz import es_voz, nivel_audio
from hud import dibujar_hud, dibujar_personas

FPS = 30


def person(pid, wrist_x, box=(0, 0, 100, 200)):
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[9, :2] = (wrist_x, 50)
    k[10, :2] = (wrist_x, 60)
    return pid, np.array(box, float), k


def run(step_px, frames=6, extra=None):
    a = ViolenceAnalyzer()
    alert = False
    for i in range(frames):
        people = [person(1, 10 + i * step_px)] + ([extra] if extra else [])
        alert, reasons = a.update(i / FPS, people)
    return alert, reasons, a


# Movimiento lento (2 px/frame en cuerpo de 200 px = 0.3 cuerpos/s): sin alerta
assert run(2)[0] is False

# Golpe rapido (30 px/frame = 4.5 cuerpos/s): alerta
alert, reasons, a = run(30)
assert alert and "golpe rapido" in reasons, reasons

# La alerta se apaga tras el tiempo de espera
assert a.update(10.0, [person(1, 0)])[0] is False

# Un solo frame rapido no basta (filtro temporal)
assert run(30, frames=2)[0] is False



def cara(muneca):
    """Persona con nariz en (50, 40), hombros de 60 px y la muneca derecha en `muneca`."""
    pid, box, k = person(1, 0)
    k[0, :2] = (50, 40)
    k[5, :2], k[6, :2] = (20, 80), (80, 80)
    k[9, :2] = k[10, :2] = muneca
    return pid, box, k


def manotazo(desde, hasta, frames=1):
    """La muneca va de `desde` a `hasta` en `frames` fotogramas. Devuelve (alerta, motivos)."""
    a = ViolenceAnalyzer()
    a.update(0.0, [cara(desde)])
    for i in range(1, frames + 1):
        x = desde[0] + (hasta[0] - desde[0]) * i / frames
        y = desde[1] + (hasta[1] - desde[1]) * i / frames
        alert, reasons = a.update(i / FPS, [cara((x, y))])
    return alert, reasons, a


# Golpe en la propia cara: un solo fotograma rapido basta (alerta inmediata) y sube la amenaza
alert, reasons, a = manotazo((50, 190), (55, 50))
assert alert and reasons == ["golpe en la cara"], reasons
assert a.amenaza() >= 0.5
# Llevarse la mano a la cara despacio (rascarse, ajustar las gafas): sin alerta
assert manotazo((50, 190), (55, 50), frames=30)[0] is False
# Movimiento rapido lejos de la cara en un solo fotograma: sin alerta
assert manotazo((50, 190), (200, 190))[0] is False

# Golpe rapido con otra persona solapada: contacto
alert, reasons, _ = run(30, extra=person(2, 50, box=(80, 0, 180, 200)))
assert alert and "contacto entre personas" in reasons, reasons

# El dibujo del esqueleto no falla y pinta algo
img = np.zeros((240, 200, 3), np.uint8)
dibujar_personas(img, [person(1, 40)], fast={1})
assert img.any()

# YAMNet: voz por encima del umbral -> hablando
nombres = ["Speech", "Music", "Dog", "Conversation"]
assert es_voz(np.array([0.8, 0.1, 0.0, 0.2]), nombres) == (True, "Speech", 0.8)
hablando, top, _ = es_voz(np.array([0.05, 0.9, 0.0, 0.1]), nombres)
assert not hablando and top == "Music"

# Barra de sonido: silencio = 0, hablar fuerte > hablar bajo, saturado ~1
t = np.arange(800) / 16000
assert nivel_audio(np.zeros(800)) == 0.0
bajo, fuerte = nivel_audio(0.01 * np.sin(2 * np.pi * 200 * t)), nivel_audio(0.3 * np.sin(2 * np.pi * 200 * t))
assert 0 < bajo < fuerte < 1, (bajo, fuerte)
assert nivel_audio(np.ones(800)) == 1.0


# HUD completo (alerta + voz) no falla y cambia la imagen
class VozFalsa:
    def estado(self):
        return True, "Speech", 0.8, 0.7


img = np.zeros((480, 640, 3), np.uint8)
tel = {"gpu": "NVIDIA GeForce RTX 3060", "fps": 30.0, "inf_ms": 14.0, "vram": "0.4 / 12 GB",
       "res": "1280x720", "personas": 1, "amenaza": 0.6}
eventos = [("22:31:05", "ALERTA  golpe rapido", True), ("22:30:58", "Persona detectada  ID 1", False)]
dibujar_hud(img, True, ["golpe rapido"], tel, VozFalsa(), eventos)
assert img.any()
dibujar_hud(np.zeros((720, 1280, 3), np.uint8), False, [], tel)  # sin voz ni eventos
# Perfil laptop: nombre largo de GPU y aviso de bateria
dibujar_hud(np.zeros((720, 1280, 3), np.uint8), False, [],
            {**tel, "gpu": "NVIDIA GeForce RTX 3060 Laptop GPU", "perfil": "LAPTOP", "modelo": "YOLOv8n", "bateria": 15})

# Perfiles: deteccion por nombre de GPU y llamadas de Windows que no deben romper nada
import perfiles

assert perfiles.detectar("NVIDIA GeForce RTX 3060 Laptop GPU") == "intel"
assert perfiles.detectar("NVIDIA GeForce RTX 3060") == "ryzen"
assert set(perfiles.PERFILES) == {"ryzen", "intel"}
assert perfiles.bateria() is None or 0 <= perfiles.bateria() <= 100

# Nivel de amenaza: 0 sin eventos, sube con eventos y se satura en 1
assert ViolenceAnalyzer().amenaza() == 0.0
assert run(30, frames=8)[2].amenaza() == 1.0  # 7 golpes rapidos seguidos

print("OK: todas las pruebas pasaron")
