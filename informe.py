"""Informe de evidencias en PDF (A4): resumen de la sesion, linea de tiempo, incidentes por tipo y una
ficha por incidente con su captura y su huella SHA-256. Se genera al cerrar la demo, en local.

Usa fpdf2 (Python puro: no lo bloquea el Control inteligente de aplicaciones de Windows) y las fuentes
Segoe UI y Consolas de Windows; si no estan, Helvetica y Courier.
"""
import os
import re
from datetime import datetime

from fpdf import FPDF

# Paleta (RGB): sobria, con el cian de la marca y rojo / ambar solo para la gravedad.
TINTA = (14, 23, 38)
GRIS = (112, 120, 132)
LINEA = (222, 227, 234)
SUAVE = (245, 247, 250)
ACENTO = (22, 160, 220)
ROJO = (214, 48, 60)
AMBAR = (222, 150, 18)
BLANCO = (255, 255, 255)
MARGEN, ANCHO_UTIL = 18, 174
MAX_FICHAS = 60  # mas fichas harian un PDF enorme: el resumen si cuenta todos los incidentes
MESES = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
         "octubre", "noviembre", "diciembre")
ACENTOS = {"rapido": "rápido", "intrusion": "intrusión", "aglomeracion": "aglomeración"}
FUENTES = {("Texto", ""): "segoeui.ttf", ("Texto", "B"): "seguisb.ttf", ("Fino", ""): "segoeuil.ttf",
           ("Mono", ""): "consola.ttf"}


def bonito(motivo):
    """'intrusion en zona restringida' -> 'Intrusión en zona restringida'."""
    m = re.sub(r"\b(\w+)\b", lambda w: ACENTOS.get(w.group(1), w.group(1)), motivo)
    return m[:1].upper() + m[1:]


tipo = bonito  # los motivos ya no llevan la persona dentro: el tipo es el propio motivo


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


def duracion(segundos):
    s = int(round(segundos))
    return f"{s // 3600} h {s % 3600 // 60} min" if s >= 3600 else f"{s // 60} min {s % 60} s" if s >= 60 else f"{s} s"


def fecha_larga(d):
    return f"{d.day} de {MESES[d.month - 1]} de {d.year}"


class _Informe(FPDF):
    def __init__(self, ref):
        super().__init__("P", "mm", "A4")
        self.ref = ref
        self.set_auto_page_break(False)
        self.set_title("VIGIA AI - Informe de incidentes")
        self.set_author("VIGIA AI")
        carpeta = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        self.ttf = all(os.path.exists(os.path.join(carpeta, f)) for f in FUENTES.values())
        if self.ttf:
            for (familia, estilo), archivo in FUENTES.items():
                self.add_font(familia, estilo, os.path.join(carpeta, archivo))

    def fuente(self, familia, tam, estilo="", color=TINTA):
        if not self.ttf:  # sin Segoe UI: fuentes PDF estandar
            familia = {"Mono": "Courier"}.get(familia, "Helvetica")
            estilo = "" if familia == "Courier" else estilo
        self.set_font(familia, estilo, tam)
        self.set_text_color(*color)

    def rotulo(self, texto, x, y, color=GRIS, tam=7):
        """Rotulo en mayusculas espaciadas, como las etiquetas del HUD."""
        self.fuente("Texto", tam, "B", color)
        self.set_char_spacing(1.2)
        self.text(x, y, texto.upper())
        self.set_char_spacing(0)

    def seccion(self, titulo, y):
        self.rotulo(titulo, MARGEN, y, TINTA, 7.5)
        self.set_draw_color(*LINEA)
        self.set_line_width(0.3)
        ancho = self.get_string_width(titulo.upper()) + 1.2 * len(titulo) + 4
        self.line(MARGEN + ancho, y - 1.1, MARGEN + ANCHO_UTIL, y - 1.1)

    def header(self):
        if self.page_no() == 1:
            return
        self.fuente("Texto", 9, "B", TINTA)
        self.set_char_spacing(1.5)
        self.text(MARGEN, 13, "VIGIA AI")
        self.set_char_spacing(0)
        self.fuente("Texto", 7.5, "", GRIS)
        derecha = f"Informe de incidentes  ·  {self.ref}"
        self.text(MARGEN + ANCHO_UTIL - self.get_string_width(derecha), 13, derecha)
        self.set_fill_color(*ACENTO)
        self.rect(MARGEN, 15.5, 8, 0.6, "F")
        self.set_draw_color(*LINEA)
        self.set_line_width(0.2)
        self.line(MARGEN + 9, 15.8, MARGEN + ANCHO_UTIL, 15.8)

    def footer(self):
        self.set_draw_color(*LINEA)
        self.set_line_width(0.2)
        self.line(MARGEN, 284, MARGEN + ANCHO_UTIL, 284)
        self.fuente("Texto", 7, "", GRIS)
        self.set_xy(MARGEN, 286)
        self.cell(ANCHO_UTIL / 2, 4, "VIGIA AI  ·  Generado en el equipo, sin conexión")
        # cell (no text) para que fpdf2 sustituya {nb} por el total de paginas
        self.cell(ANCHO_UTIL / 2, 4, f"CONFIDENCIAL   ·   Página {self.page_no()} de {{nb}}", align="R")


def _portada(pdf, sesion, incidentes):
    pdf.add_page()
    inicio, fin = sesion["inicio"], sesion["fin"]
    # Banda superior oscura con la marca
    pdf.set_fill_color(*TINTA)
    pdf.rect(0, 0, 210, 64, "F")
    pdf.set_fill_color(*ACENTO)
    pdf.rect(MARGEN, 19, 10, 1.1, "F")
    pdf.fuente("Texto", 24, "B", BLANCO)
    pdf.set_char_spacing(3)
    pdf.text(MARGEN, 31, "VIGIA AI")
    pdf.set_char_spacing(0)
    pdf.rotulo("Informe de incidentes y evidencias", MARGEN, 39, ACENTO, 8.5)
    pdf.fuente("Texto", 7.5, "", (165, 176, 192))
    pdf.text(MARGEN, 55, "Procesado 100% en local con IA en GPU  ·  Ninguna imagen ha salido del equipo")
    for i, (txt, tam, col) in enumerate(((pdf.ref, 9, BLANCO), (fecha_larga(inicio), 8, (165, 176, 192)))):
        pdf.fuente("Texto", tam, "B" if i == 0 else "", col)
        pdf.text(MARGEN + ANCHO_UTIL - pdf.get_string_width(txt), 29 + 7 * i, txt)

    # Cifras clave
    alertas = sum(i["nivel"] == "alerta" for i in incidentes)
    avisos = len(incidentes) - alertas
    cifras = (("Duración", duracion((fin - inicio).total_seconds()), TINTA),
              ("Alertas", str(alertas), ROJO if alertas else TINTA),
              ("Avisos", str(avisos), AMBAR if avisos else TINTA),
              ("Personas detectadas", str(sesion.get("personas", 0)), TINTA))
    ancho = (ANCHO_UTIL - 3 * 4) / 4
    for i, (etiqueta, valor, col) in enumerate(cifras):
        x = MARGEN + i * (ancho + 4)
        pdf.set_fill_color(*SUAVE)
        pdf.rect(x, 76, ancho, 30, "F", round_corners=True, corner_radius=2)
        pdf.set_fill_color(*col)
        pdf.rect(x, 76, 1.2, 30, "F")
        pdf.rotulo(etiqueta, x + 5, 84, GRIS, 6.5)
        pdf.fuente("Fino", 21 if len(valor) < 9 else 15, "", col)
        pdf.text(x + 5, 99, valor)

    # Datos de la sesion
    pdf.seccion("Sesión", 122)
    filas = (("Inicio", f"{inicio:%d/%m/%Y  %H:%M:%S}"), ("Fin", f"{fin:%d/%m/%Y  %H:%M:%S}"),
             ("Equipo", sesion.get("gpu", "--")), ("Perfil", sesion.get("perfil", "--")),
             ("Modelos", sesion.get("modelos", "--")), ("Fuente de vídeo", sesion.get("fuente", "--")))
    for i, (k, v) in enumerate(filas):
        x, y = MARGEN + (i % 2) * 89, 131 + (i // 2) * 11
        pdf.rotulo(k, x, y, GRIS, 6.5)
        pdf.fuente("Texto", 9, "", TINTA)
        pdf.text(x, y + 5, v if pdf.get_string_width(v) < 84 else v[:52] + "...")

    # Linea de tiempo: cada incidente es una marca en su momento de la sesion
    pdf.seccion("Línea de tiempo", 175)
    total = max((fin - inicio).total_seconds(), 1)
    pdf.set_fill_color(*LINEA)
    pdf.rect(MARGEN, 184, ANCHO_UTIL, 2.2, "F", round_corners=True, corner_radius=1.1)
    for inc in sorted(incidentes, key=lambda i: i["nivel"] == "alerta"):  # las alertas, encima
        x = MARGEN + ANCHO_UTIL * min(max((inc["hora"] - inicio).total_seconds() / total, 0), 1)
        pdf.set_fill_color(*(ROJO if inc["nivel"] == "alerta" else AMBAR))
        pdf.rect(x - 0.6, 181, 1.2, 8.2, "F")
    pdf.fuente("Texto", 7, "", GRIS)
    pdf.text(MARGEN, 194, f"{inicio:%H:%M:%S}")
    pdf.text(MARGEN + ANCHO_UTIL - pdf.get_string_width(f"{fin:%H:%M:%S}"), 194, f"{fin:%H:%M:%S}")
    for i, (txt, col) in enumerate((("Alerta", ROJO), ("Aviso", AMBAR))):
        x = 95 + i * 22
        pdf.set_fill_color(*col)
        pdf.rect(x, 191.6, 2.6, 2.6, "F", round_corners=True, corner_radius=1.3)
        pdf.text(x + 4, 194, txt)

    # Incidentes por tipo
    pdf.seccion("Incidentes por tipo", 207)
    conteo = {}
    for inc in incidentes:
        for m in inc["motivos"]:
            clave = (tipo(m), inc["nivel"])
            conteo[clave] = conteo.get(clave, 0) + 1
    if not conteo:
        pdf.fuente("Fino", 13, "", GRIS)
        pdf.text(MARGEN, 222, "Sin incidentes durante la sesión.")
    maximo = max(conteo.values(), default=1)
    for i, ((nombre, nivel), n) in enumerate(sorted(conteo.items(), key=lambda kv: -kv[1])[:9]):
        y = 216 + i * 7.2
        pdf.fuente("Texto", 8.5, "", TINTA)
        pdf.text(MARGEN, y + 2.6, nombre)
        pdf.set_fill_color(*SUAVE)
        pdf.rect(84, y, 92, 3.4, "F", round_corners=True, corner_radius=1.7)
        pdf.set_fill_color(*(ROJO if nivel == "alerta" else AMBAR))
        pdf.rect(84, y, max(92 * n / maximo, 3.4), 3.4, "F", round_corners=True, corner_radius=1.7)
        pdf.fuente("Texto", 8.5, "B", TINTA)
        pdf.text(MARGEN + ANCHO_UTIL - pdf.get_string_width(str(n)), y + 2.6, str(n))


def _ficha(pdf, n, inc, y):
    """Ficha de un incidente (56 mm de alto): captura a la izquierda, datos a la derecha."""
    col = ROJO if inc["nivel"] == "alerta" else AMBAR
    pdf.set_fill_color(*SUAVE)
    pdf.rect(MARGEN, y, ANCHO_UTIL, 56, "F", round_corners=True, corner_radius=2)
    pdf.set_fill_color(*col)
    pdf.rect(MARGEN, y, 1.4, 56, "F")
    if inc.get("imagen") and os.path.exists(inc["imagen"]):
        pdf.image(inc["imagen"], MARGEN + 5, y + 3.25, 88, 49.5)
    else:
        pdf.set_fill_color(*LINEA)
        pdf.rect(MARGEN + 5, y + 3.25, 88, 49.5, "F")
    x = MARGEN + 99
    pdf.fuente("Fino", 15, "", GRIS)
    pdf.text(x, y + 10, f"#{n:02d}")
    etiqueta = inc["nivel"].upper()
    pdf.fuente("Texto", 7, "B", BLANCO)
    pdf.set_char_spacing(1.2)
    w = pdf.get_string_width(etiqueta) + 1.2 * len(etiqueta) + 5
    pdf.set_fill_color(*col)
    pdf.rect(x + 16, y + 5.4, w, 5.4, "F", round_corners=True, corner_radius=2.7)
    pdf.text(x + 18.5, y + 9.2, etiqueta)
    pdf.set_char_spacing(0)
    # Fecha (dia/mes/ano) y debajo el momento exacto (hora:minuto:segundo)
    derecha = MARGEN + ANCHO_UTIL - 5
    fecha, hora = f"{inc['hora']:%d/%m/%Y}", f"{inc['hora']:%H:%M:%S}"
    pdf.fuente("Texto", 8, "", GRIS)
    pdf.text(derecha - pdf.get_string_width(fecha), y + 7.6, fecha)
    pdf.fuente("Texto", 11, "B", TINTA)
    pdf.text(derecha - pdf.get_string_width(hora), y + 12.6, hora)

    # Motivos, cada uno con quien lo hizo (en cian); si no cabe en la linea, el autor baja a la siguiente
    autores = inc.get("autores", {})
    yy, fila = y + 19.5, 0
    for motivo, q in ((bonito(m), quien(autores.get(m, ()))) for m in inc["motivos"]):
        if fila >= 4:
            break
        pdf.fuente("Texto", 9.5, "", TINTA)
        ancho = pdf.get_string_width(motivo)
        pdf.text(x, yy, motivo)
        if q:
            pdf.fuente("Texto", 8.5, "B", ACENTO)
            if ancho + 3 + pdf.get_string_width(q) > 74:
                yy, fila = yy + 4.6, fila + 1
                pdf.text(x + 3, yy, q)
            else:
                pdf.text(x + ancho + 3, yy, q)
        yy, fila = yy + 4.8, fila + 1
    implicados = sorted({p for ids in autores.values() for p in ids})
    pdf.rotulo(f"Implicados: {quien(implicados) or 'sin identificar (audio)'}", x, y + 40, GRIS, 6)
    pdf.fuente("Texto", 6, "", GRIS)
    pdf.text(x, y + 43, f"Personas en escena: {inc.get('personas', 0)}")
    pdf.rotulo("Huella SHA-256 de la captura", x, y + 47, GRIS, 6)
    pdf.fuente("Mono", 6, "", GRIS)
    huella = inc.get("sha256") or "no disponible"
    pdf.text(x, y + 50, huella[:32])
    pdf.text(x, y + 53, huella[32:])


def _personas(pdf, presencia, incidentes, y):
    """Tabla 'Personas identificadas': cuando se vio a cada una y en que incidentes participo."""
    alto = 27 + 7 * max(len(presencia), 1)
    if y is None or y > 240 or (y + alto > 272 and alto < 240):  # entera en una pagina si cabe: no partirla
        pdf.add_page()
        y = 22
    pdf.seccion("Personas identificadas", y + 8)
    cols = ((MARGEN, "Persona"), (MARGEN + 26, "Primera vez"), (MARGEN + 66, "Última vez"),
            (MARGEN + 106, "En escena"), (MARGEN + 130, "Incidentes"))
    por_persona = {}
    for n, inc in enumerate(incidentes, 1):
        for p in {p for ids in inc.get("autores", {}).values() for p in ids}:
            por_persona.setdefault(p, []).append(n)

    def cabecera(y):
        for cx, txt in cols:
            pdf.rotulo(txt, cx, y, GRIS, 6)
        return y + 3

    y = cabecera(y + 16)
    for p, (primera, ultima) in sorted(presencia.items()):
        if y > 272:
            pdf.add_page()
            y = cabecera(30)
        nums = por_persona.get(p, [])
        if nums:  # quien participo en incidentes, resaltado
            pdf.set_fill_color(*SUAVE)
            pdf.rect(MARGEN, y, ANCHO_UTIL, 6.4, "F")
            pdf.set_fill_color(*ROJO if any(incidentes[n - 1]["nivel"] == "alerta" for n in nums) else AMBAR)
            pdf.rect(MARGEN, y, 0.9, 6.4, "F")
        pdf.fuente("Texto", 8.5, "B", TINTA)
        pdf.text(MARGEN + 2.5, y + 4.4, f"Persona {p}")
        pdf.fuente("Texto", 8.5, "", TINTA)
        pdf.text(cols[1][0], y + 4.4, f"{primera:%d/%m/%Y  %H:%M:%S}")
        pdf.text(cols[2][0], y + 4.4, f"{ultima:%d/%m/%Y  %H:%M:%S}")
        pdf.text(cols[3][0], y + 4.4, duracion((ultima - primera).total_seconds()))
        txt = ", ".join(f"#{n:02d}" for n in nums) or "-"
        while nums and pdf.get_string_width(txt) > ANCHO_UTIL - 132:
            nums = nums[:-1]
            txt = ", ".join(f"#{n:02d}" for n in nums) + "..."
        pdf.fuente("Texto", 8.5, "B" if nums else "", TINTA if nums else GRIS)
        pdf.text(cols[4][0], y + 4.4, txt)
        y += 7
    if not presencia:
        pdf.fuente("Texto", 8.5, "", GRIS)
        pdf.text(MARGEN, y + 4.4, "No se detectó a ninguna persona.")
        y += 7
    return y + 4


def generar_informe(ruta, sesion, incidentes):
    """sesion: dict(inicio, fin: datetime, gpu, perfil, modelos, fuente, personas: int,
    presencia: {n: [primera, ultima vez vista]} opcional).
    incidentes: [dict(hora: datetime, nivel: 'alerta'|'aviso', motivos: [str], autores: {motivo: [n]},
    personas: int, imagen: ruta jpg, sha256: str)]. Devuelve la ruta del PDF."""
    pdf = _Informe(f"VA-{sesion['inicio']:%Y%m%d-%H%M%S}")
    _portada(pdf, sesion, incidentes)
    y = None
    for n, inc in enumerate(incidentes[:MAX_FICHAS], 1):
        if y is None or y > 222:
            pdf.add_page()
            pdf.fuente("Fino", 18, "", TINTA)
            pdf.text(MARGEN, 30, "Registro de incidentes")
            if len(incidentes) > MAX_FICHAS:
                pdf.fuente("Texto", 7.5, "", GRIS)
                pdf.text(MARGEN, 35.5, f"Se detallan los {MAX_FICHAS} primeros de {len(incidentes)} incidentes.")
            y = 40
        _ficha(pdf, n, inc, y)
        y += 61
    if "presencia" in sesion:
        y = _personas(pdf, sesion["presencia"], incidentes, y)

    # Cierre: integridad de la evidencia y alcance de las detecciones
    if y is None or y > 232:
        pdf.add_page()
        y = 26
    pdf.seccion("Integridad y alcance", y + 8)
    pdf.fuente("Texto", 8.5, "", GRIS)
    pdf.set_xy(MARGEN, y + 12)
    pdf.multi_cell(ANCHO_UTIL, 4.4,
                   "Cada captura se guardó en la carpeta alertas/ en el momento del incidente. Su huella SHA-256 "
                   "permite comprobar que la imagen no se ha modificado: el mismo archivo da siempre la misma "
                   "huella. Las detecciones son automáticas (YOLOv8 pose, YOLO-World y YAMNet ejecutados en la "
                   "GPU del equipo) y deben ser verificadas por una persona antes de tomar decisiones.")
    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    pdf.output(ruta)
    return ruta


if __name__ == "__main__":  # informe de ejemplo: python informe.py
    import hashlib
    from datetime import timedelta

    ahora = datetime.now()
    ejemplos = [("alerta", {"golpe en la cara": [1], "grito": []}), ("aviso", {"merodeo": [3]}),
                ("alerta", {"arma de fuego en mano": [2], "arma de fuego + disparo": [2]}),
                ("aviso", {"aglomeracion": [1, 2, 3]}), ("alerta", {"intrusion en zona restringida": [3]})]
    incs = [{"hora": ahora + timedelta(seconds=40 * i), "nivel": nv, "motivos": list(au), "autores": au,
             "personas": 3, "imagen": None, "sha256": hashlib.sha256(str(i).encode()).hexdigest()}
            for i, (nv, au) in enumerate(ejemplos)]
    presencia = {p: [ahora + timedelta(seconds=5 * p), ahora + timedelta(minutes=3, seconds=p)] for p in (1, 2, 3)}
    print(generar_informe("informes/informe_ejemplo.pdf",
                          {"inicio": ahora, "fin": ahora + timedelta(minutes=4), "gpu": "NVIDIA GeForce RTX 3060",
                           "perfil": "ESCRITORIO", "modelos": "YOLOv8s-pose + YOLO-World + YAMNet",
                           "fuente": "Cámara 0 (1280x720 @ 30 FPS)", "personas": 3, "presencia": presencia}, incs))
