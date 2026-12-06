"""Ajustes a mano de RF-DETR y YAMNet: lee config.toml (en esta misma carpeta).

Cada modulo pide sus valores con ajuste(seccion, clave, valor_de_fabrica). Si config.toml no existe o no
trae una clave, se usa el valor de fabrica. Las opciones de main.py (--conf-armas, ...) mandan sobre el archivo.
"""
import tomllib
from pathlib import Path

RUTA = Path(__file__).with_name("config.toml")
USADAS = set()  # (seccion, clave) que pide el codigo: lo que sobre en el archivo es una errata


def cargar(ruta=RUTA):
    if not ruta.exists():
        return {}
    try:
        with open(ruta, "rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise SystemExit(f"{ruta.name} tiene un error de escritura: {e}") from None


CFG = cargar()


def ajuste(seccion, clave, fabrica, maximo=None):
    """Valor de [seccion] clave en config.toml, o el de fabrica. Rechaza tipos y rangos imposibles."""
    USADAS.add((seccion, clave))
    v = CFG.get(seccion, {}).get(clave, fabrica)
    entero = isinstance(fabrica, int)
    if isinstance(v, bool) or not isinstance(v, int if entero else (int, float)) or v <= 0 or (maximo and v > maximo):
        rango = f"entre 0 y {maximo}" if maximo else ("un numero entero mayor que 0" if entero else "mayor que 0")
        raise SystemExit(f"config.toml [{seccion}] {clave} = {v!r}: debe ser {rango} (de fabrica: {fabrica})")
    return v if entero else float(v)


def revisar():
    """Falla si config.toml trae claves que nadie usa: con una errata el valor de fabrica seguiria sin avisar.
    Llamar despues de importar todos los modulos que piden ajustes."""
    sobran = [f"[{s}] {k}" for s, t in CFG.items() for k in (t if isinstance(t, dict) else [""]) if (s, k) not in USADAS]
    if sobran:
        raise SystemExit(f"config.toml: no reconozco {', '.join(sobran)}. Revisa como esta escrito.")
