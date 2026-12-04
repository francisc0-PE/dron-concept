"""Orquestador de la demo: video (YOLOv8s, GPU NVIDIA) + voz (YAMNet, microfono).

    python main.py --ryzen          PC de escritorio (R5 5600 + RTX 3060 12 GB)
    python main.py --intel          laptop (i7-12700H + RTX 3060 Laptop 6 GB)
    python main.py                  perfil automatico segun la GPU
    python main.py --intel --ligero forzar el modelo ligero YOLOv8n
    python main.py --preparar       descargar todos los modelos (hacerlo con internet antes de la demo)
    python main.py --sin-voz        solo video
    python main.py --listar-mics    ver indices de microfonos
    python main.py --test           ejecutar las pruebas

Orden en la laptop (i7-12700H + RTX 3060 Laptop 6 GB):
  En casa, con internet (una sola vez):
    1. python main.py --preparar       descarga los modelos; en la reunion no hara falta internet
    2. python main.py --test           debe decir "OK: todas las pruebas pasaron"
    3. python main.py --listar-mics    si el micro bueno no es el predeterminado, anade --mic N abajo
    4. python main.py --intel          ensayo enchufada (YOLOv8s) y otro desenchufada (modo ahorro)
  El dia de la demo:
    5. python main.py --intel          pulsa f (pantalla completa); q para salir
  Solo si algo falla:
    python main.py --intel --ligero    si hay tirones
    python main.py --intel --sin-voz   si el microfono da error
"""
import argparse
import os
import runpy
from pathlib import Path

# Silencia los mensajes informativos de TensorFlow (oneDNN, instrucciones de CPU) en la consola.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


def main():
    ap = argparse.ArgumentParser(description="Demo: deteccion de violencia (YOLOv8s) + voz (YAMNet) en tiempo real")
    maquina = ap.add_mutually_exclusive_group()
    maquina.add_argument("--ryzen", action="store_const", const="ryzen", dest="perfil",
                         help="perfil PC de escritorio (Ryzen 5 5600 + RTX 3060 12 GB)")
    maquina.add_argument("--intel", action="store_const", const="intel", dest="perfil",
                         help="perfil laptop (i7-12700H + RTX 3060 Laptop 6 GB)")
    ap.add_argument("--ligero", action="store_true",
                    help="forzar YOLOv8n (sin flag se usa YOLOv8s y solo se baja a n si no llega a 30 FPS)")
    ap.add_argument("--preparar", action="store_true",
                    help="descargar todos los modelos (YOLOv8s, YOLOv8n, YAMNet) y salir")
    ap.add_argument("--source", default="0", help="indice de webcam (0, 1, ...) o ruta a un video")
    ap.add_argument("--conf", type=float, default=0.45, help="confianza minima de deteccion")
    ap.add_argument("--speed", type=float, default=2.5,
                    help="umbral de velocidad de muneca (alturas de cuerpo/seg); bajalo si no salta")
    ap.add_argument("--sin-voz", action="store_true", help="no usar el microfono")
    ap.add_argument("--mic", type=int, default=None, help="indice del microfono (ver --listar-mics)")
    ap.add_argument("--umbral-voz", type=float, default=0.3, help="probabilidad minima para decir que hablas")
    ap.add_argument("--listar-mics", action="store_true", help="mostrar los microfonos disponibles y salir")
    ap.add_argument("--test", action="store_true", help="ejecutar las pruebas y salir")
    args = ap.parse_args()

    if args.test:
        runpy.run_path(str(Path(__file__).with_name("test_analizador.py")), run_name="__main__")
        return
    if args.preparar:
        import kagglehub
        from ultralytics import YOLO

        import perfiles
        from deteccion_voz import YAMNET_KAGGLE

        for pesos in perfiles.NORMALES + perfiles.LIGEROS:
            YOLO(pesos)  # descarga si falta
        kagglehub.model_download(YAMNET_KAGGLE)
        print("Listo: todos los modelos descargados. La demo ya funciona sin internet.")
        return
    if args.listar_mics:
        import sounddevice as sd
        print(sd.query_devices())
        return

    from demo_violencia import run
    from deteccion_voz import DetectorVoz

    voz = None if args.sin_voz else DetectorVoz(args.mic, args.umbral_voz).start()
    try:
        run(args.source, args.conf, args.speed, voz, perfil=args.perfil, ligero=args.ligero)
    finally:
        if voz:
            voz.stop()


if __name__ == "__main__":
    main()
