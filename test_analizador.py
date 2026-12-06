"""Self-test de la heuristica (no necesita webcam ni modelos). Ejecutar: python test_analizador.py"""
import numpy as np

import config

config.CFG = {}  # las pruebas usan los valores de fabrica, no los que el usuario afine en config.toml

from demo_violencia import ViolenceAnalyzer
from deteccion_voz import es_voz, nivel_audio, sonidos_peligro
from hud import dibujar_armas, dibujar_hud, dibujar_personas, dibujar_zona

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


def manotazo(desde, hasta, frames=1, despues=None):
    """La muneca va de `desde` a `hasta` en `frames` fotogramas y en el siguiente esta en `despues`
    (por defecto se queda en `hasta`: impacto). Devuelve (alerta, motivos, analizador)."""
    a = ViolenceAnalyzer()
    a.update(0.0, [cara(desde)])
    for i in range(1, frames + 1):
        x = desde[0] + (hasta[0] - desde[0]) * i / frames
        y = desde[1] + (hasta[1] - desde[1]) * i / frames
        a.update(i / FPS, [cara((x, y))])
    alert, reasons = a.update((frames + 1) / FPS, [cara(despues or hasta)])
    return alert, reasons, a


# Golpe en la propia cara: entra rapido y la mano se queda (impacto) -> alerta inmediata, amenaza al maximo
alert, reasons, a = manotazo((50, 190), (55, 50))
assert alert and reasons == ["golpe en la cara"], reasons
assert a.amenaza() == 1.0
# Llevarse la mano a la cara despacio (rascarse, ajustar las gafas): sin alerta
assert manotazo((50, 190), (55, 50), frames=30)[0] is False
# Salto del punto clave: la muneca "aparece" en la cara y al fotograma siguiente vuelve a su sitio
assert manotazo((50, 190), (55, 50), despues=(50, 190))[0] is False
# Retirar rapido la mano que ya estaba en la cara: sin alerta
assert manotazo((55, 50), (50, 190))[0] is False
# Tras una alerta el contador vuelve a cero: al expirar, un solo movimiento rapido no la reactiva
_, _, a = manotazo((50, 190), (55, 50))
assert a.update(5.0, [cara((55, 50))])[0] is False and a.amenaza() == 0.0
assert a.update(5.0 + 1 / FPS, [cara((200, 190))])[0] is False
# Movimiento rapido lejos de la cara en un solo fotograma: sin alerta
assert manotazo((50, 190), (200, 190))[0] is False



def cuerpo(**puntos):
    """Persona de pie (caja 200 px): nariz arriba, munecas a la altura de la cadera. puntos: {indice: (x, y)}."""
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    base = {0: (50, 20), 5: (30, 50), 6: (70, 50), 9: (30, 110), 10: (70, 110), 11: (35, 110), 12: (65, 110),
            13: (35, 150), 14: (65, 150), 15: (35, 195), 16: (65, 195)}
    for i, xy in {**base, **{int(i[1:]): v for i, v in puntos.items()}}.items():
        k[i, :2] = xy
    return 1, np.array((0, 0, 100, 200), float), k


def secuencia(frames, armas=(), sonidos=(), zona=None, a=None):
    """frames: lista de personas por fotograma (a 30 FPS). Devuelve (alerta, motivos) del ultimo.
    a: analizador propio, para mirar despues sus avisos."""
    a = a or ViolenceAnalyzer()
    for i, gente in enumerate(frames):
        alert, reasons = a.update(i / FPS, gente, list(armas), sonidos, zona)
    return alert, reasons


def mover(p, dx, pid=None):
    """La misma persona desplazada dx px a la derecha (y con otro id si se da)."""
    _, box, k = p
    k = k.copy()
    k[:, 0] += dx
    return pid or p[0], box + (dx, 0, dx, 0), k


# De pie y quieto 2 s: nada
assert secuencia([[cuerpo()]] * 60)[0] is False
# Manos arriba: salta al pasar 1 s sostenido, no antes
arriba = cuerpo(k9=(30, 5), k10=(70, 5))
assert secuencia([[arriba]] * 20)[0] is False
alert, reasons = secuencia([[arriba]] * 35)
assert alert and reasons == ["manos arriba"], reasons
# Persona en el suelo (torso horizontal) 1 s
tumbado = cuerpo(k5=(20, 180), k6=(20, 160), k11=(90, 185), k12=(90, 165))
alert, reasons = secuencia([[tumbado]] * 35)
assert alert and "persona en el suelo" in reasons, reasons
# Patada: tobillo rapido que sube por encima de la otra rodilla (3 de 5 fotogramas por encima)
patada = [[cuerpo()]] + [[cuerpo(k15=(35 + 25 * i, 195 - 30 * i))] for i in range(1, 6)]
alert, reasons = secuencia(patada)
assert alert and "patada" in reasons, reasons
# Andar: tobillo que se mueve rapido pero bajo (no sube de la rodilla): sin alerta
andar = [[cuerpo(k15=(35 + 25 * (i % 2), 195))] for i in range(6)]
assert secuencia(andar)[0] is False
# Arma confirmada: visible -> alerta inmediata; con una muneca dentro de la caja -> "en mano"
assert secuencia([[cuerpo()]], [(200, 0, 260, 40, "knife")]) == (True, ["arma blanca"])
assert secuencia([[cuerpo()]], [(20, 100, 50, 130, "pistol")]) == (True, ["arma de fuego en mano"])
img = np.zeros((240, 320, 3), np.uint8)
dibujar_armas(img, [(20, 100, 50, 130, "pistol"), (200, 0, 260, 40, "machete")])
assert img.any()
# Confirmacion de armas: misma familia en el mismo sitio (aunque se mueva un poco); no en otro lado ni otra familia
from demo_violencia import _misma_arma

assert _misma_arma((100, 100, 140, 130, "pistol"), (120, 110, 160, 140, "handgun"))
assert not _misma_arma((100, 100, 140, 130, "pistol"), (900, 100, 940, 130, "pistol"))
assert not _misma_arma((100, 100, 140, 130, "pistol"), (100, 100, 140, 130, "knife"))
assert not _misma_arma((0, 0, 100, 10, "knife"), (0, 90, 100, 100, "knife"))  # alargadas: nueve altos de distancia

# Audio: disparo, rotura y alarma alertan solos; disparo + pistola a la vista es la senal mas fuerte
assert secuencia([[cuerpo()]], sonidos={"disparo"}) == (True, ["disparo"])
assert secuencia([[cuerpo()]], [(200, 0, 260, 40, "pistol")], {"disparo"})[1][0] == "arma de fuego + disparo"
assert secuencia([[cuerpo()]], sonidos={"rotura", "alarma"}) == (True, ["rotura de cristales", "alarma sonando"])
# Grito solo: aviso ambar, no alerta. Grito + golpe rapido visible: alerta al momento y el grito la refuerza
a = ViolenceAnalyzer()
assert secuencia([[cuerpo()]] * 2, sonidos={"grito"}, a=a)[0] is False and a.avisos == ["grito"]
assert secuencia([[cuerpo()], [cuerpo(k9=(90, 110))]], sonidos={"grito"}) == (True, ["golpe rapido", "grito"])
# Zona restringida: los pies dentro -> alerta; fuera -> nada
assert secuencia([[cuerpo()]], zona=(0, 150, 100, 220)) == (True, ["intrusion en zona restringida"])
assert secuencia([[cuerpo()]], zona=(300, 0, 400, 100))[0] is False
# Merodeo: de pie en el mismo sitio merodeo_s segundos -> aviso (ambar), nunca alerta
a = ViolenceAnalyzer(merodeo_s=1.0)
assert secuencia([[cuerpo()]] * 20, a=a)[0] is False and a.avisos == []
assert secuencia([[cuerpo()]] * 35, a=a)[0] is False and a.avisos == ["merodeo"] and a.ids_aviso == {1}
assert a.autores == {"merodeo": [1]}
# Corriendo: 15 px por fotograma con una caja de 200 px = 2.25 alturas/s; andando (3 px) no
a = ViolenceAnalyzer()
secuencia([[mover(cuerpo(), 15 * i, pid=4)] for i in range(15)], a=a)
assert a.avisos == ["persona corriendo"] and a.autores == {"persona corriendo": [4]}, (a.avisos, a.autores)
secuencia([[mover(cuerpo(), 3 * i)] for i in range(15)], a=a)
assert a.avisos == []
# Aglomeracion: 3 personas a la vez durante 1 s con umbral 3
a = ViolenceAnalyzer(aglomeracion=3)
assert secuencia([[mover(cuerpo(), 120 * i, pid=i + 1) for i in range(3)]] * 35, a=a)[0] is False
assert a.avisos == ["aglomeracion"] and a.autores == {"aglomeracion": [1, 2, 3]}, a.avisos

# Autores: cada motivo dice QUIEN lo hizo (Persona n); el audio solo no tiene autor
a = ViolenceAnalyzer()
otro = mover(cuerpo(), 300, pid=2)  # Persona 2, lejos y quieta
secuencia([[cuerpo(), otro], [cuerpo(k9=(90, 110)), otro]], sonidos={"alarma"}, a=a)
assert a.autores == {"alarma sonando": [], "golpe rapido": [1]}, a.autores
a = ViolenceAnalyzer()
secuencia([[cuerpo(), mover(cuerpo(), 300, pid=7)]], [(320, 100, 350, 130, "pistol")], {"disparo"}, a=a)
assert a.autores["arma de fuego + disparo"] == [7] and a.autores["arma de fuego en mano"] == [7], a.autores
a = ViolenceAnalyzer()
secuencia([[cuerpo(), mover(cuerpo(), 300, pid=2)]], zona=(250, 150, 450, 220), a=a)
assert a.autores == {"intrusion en zona restringida": [2]}, a.autores
from demo_violencia import con_autor, quien

assert quien([]) == "" and quien([3]) == "Persona 3" and quien([1, 2, 3]) == "Personas 1, 2 y 3"
assert con_autor("patada", {"patada": [2]}) == "patada (Persona 2)" and con_autor("disparo", {}) == "disparo"
img = np.zeros((240, 320, 3), np.uint8)
dibujar_zona(img, (10, 10, 200, 200))
assert img.any()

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
# Sonidos de peligro: solo las categorias por encima de su umbral
nombres = ["Gunshot, gunfire", "Screaming", "Speech", "Shatter"]
assert sonidos_peligro(np.array([0.6, 0.1, 0.9, 0.31]), nombres) == {"disparo": 0.6, "rotura": 0.31}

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
# Nivel aviso (ambar) con un sonido de peligro en el panel de audio
VozFalsa.sonidos = lambda self: {"grito": 0.7}
dibujar_hud(np.zeros((720, 1280, 3), np.uint8), False, [], tel, VozFalsa(),
            [("22:31:09", "AVISO  merodeo ID 2", "aviso")], ["merodeo ID 2"])
dibujar_hud(np.zeros((720, 1280, 3), np.uint8), False, [], tel)  # sin voz ni eventos
# Muchos motivos largos: el detalle se recorta con "+N" y no pasa por debajo del panel central
dibujar_hud(np.zeros((720, 1280, 3), np.uint8), True, ["intrusion en zona restringida (Personas 1 y 2)",
            "golpe rapido (Persona 1)", "contacto entre personas (Personas 1 y 2)", "grito"], tel)
# Perfil laptop: nombre largo de GPU y aviso de bateria
dibujar_hud(np.zeros((720, 1280, 3), np.uint8), False, [],
            {**tel, "gpu": "NVIDIA GeForce RTX 3060 Laptop GPU", "perfil": "LAPTOP", "modelo": "RF-DETR 384", "bateria": 15})

# Perfiles: deteccion por nombre de GPU y llamadas de Windows que no deben romper nada
import perfiles

assert perfiles.detectar("NVIDIA GeForce RTX 3060 Laptop GPU") == "intel"
assert perfiles.detectar("NVIDIA GeForce RTX 3060") == "ryzen"
assert set(perfiles.PERFILES) == {"ryzen", "intel"}
assert perfiles.bateria() is None or 0 <= perfiles.bateria() <= 100

# Nivel de amenaza: 0 sin eventos, sube con eventos y se satura en 1
assert ViolenceAnalyzer().amenaza() == 0.0
assert run(30, frames=8)[2].amenaza() == 1.0  # 7 golpes rapidos seguidos

# YAMNet en PyTorch (GPU) da lo mismo que el original de TensorFlow (referencia guardada en yamnet.npz).
# Tolerancia 1e-3: la GPU usa TF32 en las convoluciones (diferencia real ~3e-4, invisible en la demo).
from pathlib import Path

from deteccion_voz import Yamnet

ref = np.load(Path(__file__).with_name("yamnet.npz"))
assert np.abs(Yamnet("cuda")(ref["ref_audio"]) - ref["ref_scores"]).max() < 1e-3

# Seguimiento (ByteTrack de trackers): cada esqueleto sigue pegado a SU caja y conserva su numero entre
# fotogramas, aunque ByteTrack reordene las detecciones. Un fallo aqui atribuiria un hecho a otra persona.
from trackers import ByteTrackTracker

from detector import seguir

tr = ByteTrackTracker(lost_track_buffer=30, track_activation_threshold=0.45, high_conf_det_threshold=0.45,
                      minimum_iou_threshold=0.2)
ids = {}
for i in range(6):
    cajas = [(100 + 5 * i, 100, 200 + 5 * i, 400), (600, 100 - 3 * i, 700, 400 - 3 * i)]  # dos personas que se mueven
    kp = np.zeros((2, 17, 3))
    kp[0, :, 0], kp[1, :, 0] = cajas[0][0], cajas[1][0]  # la x de cada esqueleto delata de quien es
    kp[:, :, 2] = 0.9
    orden = [1, 0] if i % 2 else [0, 1]  # se entregan en distinto orden cada fotograma
    for tid, caja, k in seguir(tr, np.array(cajas)[orden], np.array([0.9, 0.8])[orden], kp[orden]):
        assert k[0, 0] == caja[0], "el esqueleto no corresponde a su caja"
        assert ids.setdefault(round(float(caja[0]) // 300), tid) == tid, "la persona cambio de numero"
assert len(ids) == 2 and len(set(ids.values())) == 2
assert seguir(ByteTrackTracker(), [], [], []) == []  # sin nadie en escena

# Informe PDF: con una captura de evidencia y tambien sin incidentes
import tempfile
from datetime import datetime, timedelta

import cv2

from informe import generar_informe

with tempfile.TemporaryDirectory() as tmp:
    foto = str(Path(tmp) / "a.jpg")
    cv2.imwrite(foto, np.full((720, 1280, 3), 90, np.uint8))
    ini = datetime.now()
    sesion = {"inicio": ini, "fin": ini + timedelta(minutes=2), "gpu": "RTX", "perfil": "P", "modelos": "M",
              "fuente": "F", "personas": 2, "presencia": {1: [ini, ini + timedelta(seconds=90)], 2: [ini, ini]}}
    incs = [{"hora": ini + timedelta(seconds=30), "nivel": "alerta", "motivos": ["arma de fuego + disparo", "grito"],
             "autores": {"arma de fuego + disparo": [1], "grito": []}, "personas": 1, "imagen": foto, "sha256": "0" * 64},
            {"hora": ini + timedelta(seconds=60), "nivel": "aviso", "motivos": ["merodeo"], "autores": {"merodeo": [1]},
             "personas": 1, "imagen": None, "sha256": ""}]
    # con incidentes y personas; sin incidentes; muchas personas (la tabla pasa de pagina)
    muchas = {**sesion, "presencia": {p: [ini, ini] for p in range(1, 60)}}
    for i, (s, lista) in enumerate(((sesion, incs), (sesion, []), (muchas, incs * 5))):
        ruta = generar_informe(str(Path(tmp) / f"informes/i{i}.pdf"), s, lista)
        assert Path(ruta).read_bytes()[:5] == b"%PDF-"

# Incidentes: un incidente por (motivo, persona) nuevo, aviso que reaparece tras 3 s, captura + SHA-256
import hashlib
from types import SimpleNamespace

from demo_violencia import EditorZona, Incidentes

with tempfile.TemporaryDirectory() as tmp:
    inc, img, ahora = Incidentes(Path(tmp) / "alertas"), np.zeros((48, 64, 3), np.uint8), datetime.now()
    golpe = SimpleNamespace(reasons=["golpe rapido"], avisos=[], autores={"golpe rapido": [1]})
    merodeo = SimpleNamespace(reasons=[], avisos=["merodeo"], autores={"merodeo": [2]})
    def paso(a, alerta, n, t):  # cada fotograma con su propio momento (y su propio JPG)
        inc.actualizar(a, alerta, img, n, t, ahora + timedelta(seconds=t))

    paso(golpe, True, 2, 0.0)
    paso(golpe, True, 2, 0.1)  # la misma alerta sigue: no se repite
    golpe.autores = {"golpe rapido": [1, 3]}
    paso(golpe, True, 3, 0.2)  # otra persona en la misma alerta: nuevo
    for t in (1.0, 2.0, 3.5, 5.0):  # visto seguido (huecos < 3 s): un solo aviso
        paso(merodeo, False, 2, t)
    paso(merodeo, False, 2, 20.0)  # reaparece tras >3 s sin verse: nuevo
    lista = inc.cerrar()
    assert [(i["nivel"], i["autores"]) for i in lista] == [
        ("alerta", {"golpe rapido": [1]}), ("alerta", {"golpe rapido": [3]}),
        ("aviso", {"merodeo": [2]}), ("aviso", {"merodeo": [2]})], lista
    for i in lista:
        assert hashlib.sha256(Path(i["imagen"]).read_bytes()).hexdigest() == i["sha256"]
    assert inc.eventos[0][1:] == ("AVISO  merodeo (Persona 2)", "aviso")

# EditorZona: arrastrar crea la zona (ordenada), un clic suelto no
z = EditorZona()
z(cv2.EVENT_LBUTTONDOWN, 300, 200)
z(cv2.EVENT_MOUSEMOVE, 100, 50)
assert z.provisional == (100, 50, 300, 200) and z.zona is None
z(cv2.EVENT_LBUTTONUP, 100, 50)
assert z.zona == (100, 50, 300, 200) and z.provisional is None
z(cv2.EVENT_LBUTTONDOWN, 10, 10)
z(cv2.EVENT_LBUTTONUP, 15, 12)
assert z.zona == (100, 50, 300, 200)

assert perfiles.RES_NORMAL % 24 == 0 and perfiles.RES_LIGERA % 24 == 0 and perfiles.RES_LIGERA < perfiles.RES_NORMAL
assert perfiles.det_cada(perfiles.PERFILES["ryzen"], None) == 2
assert perfiles.det_cada(perfiles.PERFILES["intel"], 50) == perfiles.DET_CADA_BATERIA

# config.toml: el archivo que viene en el repo trae exactamente los ajustes que pide el codigo
import tempfile
from pathlib import Path

import deteccion_voz  # noqa: F401  (registra sus ajustes)

if config.RUTA.exists():
    archivo = config.cargar()
    assert {(s, k) for s, t in archivo.items() for k in t} == config.USADAS, "config.toml y el codigo no coinciden"
# Un valor del archivo manda sobre el de fabrica; tipos, rangos y erratas se rechazan con un mensaje claro
config.CFG = {"deteccion": {"conf_armas": 0.4}, "patrones": {"aglomeracion": 6, "merodeo_s": 15}}
assert config.ajuste("deteccion", "conf_armas", 0.30, 1.0) == 0.4
assert config.ajuste("patrones", "aglomeracion", 4) == 6
assert config.ajuste("patrones", "merodeo_s", 20.0) == 15.0  # un entero vale donde se espera decimal
assert config.ajuste("deteccion", "iou_seguimiento", 0.2, 1.0) == 0.2  # si falta en el archivo: el de fabrica
for malo, pedido in ((1.5, ("conf_armas", 0.30, 1.0)), ("0.3", ("conf_armas", 0.30, 1.0)), (0, ("conf_armas", 0.30)),
                     (4.5, ("aglomeracion", 4)), (True, ("aglomeracion", 4))):
    config.CFG = {"x": {pedido[0]: malo}}
    try:
        config.ajuste("x", *pedido)
        raise AssertionError(f"debio rechazar {malo!r}")
    except SystemExit as e:
        assert "config.toml" in str(e)
config.CFG = {"deteccion": {"conf_arma": 0.4}}  # errata
try:
    config.revisar()
    raise AssertionError("debio detectar la errata")
except SystemExit as e:
    assert "conf_arma" in str(e)
with tempfile.TemporaryDirectory() as d:
    roto = Path(d) / "config.toml"
    roto.write_text("[deteccion]\nconf = \n", encoding="utf-8")
    try:
        config.cargar(roto)
        raise AssertionError("debio detectar el error de escritura")
    except SystemExit as e:
        assert "error de escritura" in str(e)
    assert config.cargar(Path(d) / "no_existe.toml") == {}
config.CFG = {}

print("OK: todas las pruebas pasaron")
