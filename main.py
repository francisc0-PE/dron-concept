"""VIGIA AI Mano de Hierro. Orquestador: video (RF-DETR, GPU NVIDIA) + audio (YAMNet, microfono).

Mano de Hierro (segunda version): detecta antes y no deja pasar nada, pero solo acusa con pruebas.

Durante la demo: arrastra con el raton sobre el video para marcar una zona restringida (z la borra),
f pantalla completa, q salir. Al salir se abre el informe PDF de incidentes (carpeta informes/).

    python main.py --ryzen          PC de escritorio (R5 5600 + RTX 3060 12 GB)
    python main.py --intel          laptop (i7-12700H + RTX 3060 Laptop 6 GB)
    python main.py                  perfil automatico segun la GPU
    python main.py --intel --ligero forzar la resolucion ligera de RF-DETR
    python main.py --preparar       descargar todos los modelos (hacerlo con internet antes de la demo)
    python main.py --conf-armas 0.4 menos sensible a armas (si confunde objetos con armas; por defecto 0.30)
    Todos los umbrales de RF-DETR y YAMNet se pueden afinar en config.toml; estas opciones mandan sobre el.
    python main.py --merodeo 10     avisar de merodeo a los 10 s (por defecto 20)
    python main.py --aglomeracion 3 avisar con 3 personas a la vez (por defecto 4)
    python main.py --sin-informe    no generar el PDF al salir
    python main.py --sin-voz        solo video (sin disparos, gritos, alarmas ni roturas)
    python main.py --listar-mics    ver indices de microfonos
    python main.py --test           ejecutar las pruebas

Orden en la laptop (i7-12700H + RTX 3060 Laptop 6 GB):
  En casa, con internet (una sola vez):
    0. doble clic en instalar.bat      crea .venv, instala las librerias y hace los pasos 1 y 2
    1. python main.py --preparar       descarga los modelos; despues no hace falta internet
    2. python main.py --test           debe decir "OK: todas las pruebas pasaron"
    3. python main.py --listar-mics    si el micro bueno no es el predeterminado, anade --mic N abajo
    4. python main.py --intel          ensayo enchufada y otro desenchufada (modo ahorro)
  El dia de la demo:
    5. python main.py --intel          pulsa f (pantalla completa); q para salir
  Solo si algo falla:
    python main.py --intel --ligero    si hay tirones
    python main.py --intel --sin-voz   si el microfono da error
"""
import argparse
import runpy
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Demo: deteccion de violencia (RF-DETR) + voz (YAMNet) en tiempo real")
    maquina = ap.add_mutually_exclusive_group()
    maquina.add_argument("--ryzen", action="store_const", const="ryzen", dest="perfil",
                         help="perfil PC de escritorio (Ryzen 5 5600 + RTX 3060 12 GB)")
    maquina.add_argument("--intel", action="store_const", const="intel", dest="perfil",
                         help="perfil laptop (i7-12700H + RTX 3060 Laptop 6 GB)")
    ap.add_argument("--ligero", action="store_true",
                    help="forzar la resolucion ligera (sin flag se usa la normal y solo se baja si no llega a 30 FPS)")
    ap.add_argument("--preparar", action="store_true",
                    help="descargar los modelos de video (RF-DETR Keypoint y Small) y salir; YAMNet ya viene en el repo")
    ap.add_argument("--source", default="0", help="indice de webcam (0, 1, ...) o ruta a un video")
    ap.add_argument("--conf", type=float, help="confianza minima de deteccion de personas (por defecto: config.toml)")
    ap.add_argument("--speed", type=float,
                    help="umbral de velocidad de muneca (alturas de cuerpo/seg); bajalo si no salta (por defecto: config.toml)")
    ap.add_argument("--conf-armas", type=float,
                    help="confianza minima del detector de armas; subela si confunde objetos con armas (por defecto: config.toml)")
    ap.add_argument("--merodeo", type=float,
                    help="segundos de pie en el mismo sitio para avisar de merodeo (por defecto: config.toml)")
    ap.add_argument("--aglomeracion", type=int, help="personas a la vez para avisar de aglomeracion (por defecto: config.toml)")
    ap.add_argument("--sin-informe", action="store_true", help="no generar el informe PDF al salir")
    ap.add_argument("--sin-voz", action="store_true", help="no usar el microfono")
    ap.add_argument("--mic", type=int, default=None, help="indice del microfono (ver --listar-mics)")
    ap.add_argument("--umbral-voz", type=float, help="probabilidad minima para decir que hablas (por defecto: config.toml)")
    ap.add_argument("--listar-mics", action="store_true", help="mostrar los microfonos disponibles y salir")
    ap.add_argument("--test", action="store_true", help="ejecutar las pruebas y salir")
    args = ap.parse_args()

    if args.test:
        runpy.run_path(str(Path(__file__).with_name("test_analizador.py")), run_name="__main__")
        return
    if args.preparar:
        from rfdetr import RFDETRKeypointPreview, RFDETRSmall

        for modelo in (RFDETRKeypointPreview, RFDETRSmall):
            modelo()  # descarga los pesos si faltan
        print("Listo: todos los modelos descargados. La demo ya funciona sin internet.")
        return
    if args.listar_mics:
        import sounddevice as sd
        print(sd.query_devices())
        return

    import config
    import perfiles  # noqa: F401  (importado para que config.revisar() conozca todos los ajustes)
    from demo_violencia import run
    from deteccion_voz import UMBRAL_VOZ, DetectorVoz

    config.revisar()
    # Las opciones escritas en la linea de comandos mandan; las demas salen de config.toml.
    opciones = {"conf": args.conf, "speed": args.speed, "conf_armas": args.conf_armas, "merodeo_s": args.merodeo,
                "aglomeracion": args.aglomeracion}
    voz = None if args.sin_voz else DetectorVoz(args.mic, args.umbral_voz or UMBRAL_VOZ).start()
    try:
        run(args.source, voz=voz, perfil=args.perfil, ligero=args.ligero, informe=not args.sin_informe,
            **{k: v for k, v in opciones.items() if v is not None})
    except KeyboardInterrupt:  # Ctrl+C: run() ya genero el informe al salir; sin traza de error
        print("Demo interrumpida.")
    finally:
        if voz:
            voz.stop()


if __name__ == "__main__":
    main()
