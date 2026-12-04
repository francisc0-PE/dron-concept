"""Orquestador de la demo: video (YOLOv8s, GPU NVIDIA) + voz (YAMNet, microfono).

    python main.py                  webcam + microfono
    python main.py --sin-voz        solo video
    python main.py --listar-mics    ver indices de microfonos
    python main.py --test           ejecutar las pruebas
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
    if args.listar_mics:
        import sounddevice as sd
        print(sd.query_devices())
        return

    from demo_violencia import run
    from deteccion_voz import DetectorVoz

    voz = None if args.sin_voz else DetectorVoz(args.mic, args.umbral_voz).start()
    try:
        run(args.source, args.conf, args.speed, voz)
    finally:
        if voz:
            voz.stop()


if __name__ == "__main__":
    main()
