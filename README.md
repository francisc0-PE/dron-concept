# Demo: Visión por Computadora y Análisis de Video/Audio en Tiempo Real

Mini proyecto de demostración: usa la **webcam** y el **micrófono**. Te muestra en pantalla (en modo espejo) y analiza cada fotograma en tiempo real con **YOLOv8s** y **OpenCV** para detectar **posibles situaciones de violencia**, mientras **YAMNet** escucha el micrófono para saber si estás **hablando**.

La inferencia de video corre **solo en GPU NVIDIA (CUDA, FP16)**. Si no hay GPU, el programa se detiene con un aviso en vez de ir lento en CPU.

## Qué hace

| Capa | Modelo / técnica | Dónde corre | Qué aporta |
|------|------------------|-------------|------------|
| Personas + esqueleto | `yolov8s-pose.pt` + tracker ByteTrack | GPU (FP16) | Detecta a cada persona, le asigna un ID y obtiene 17 puntos clave |
| Objetos peligrosos | `yolov8s.pt` (COCO) | GPU (FP16) | Detecta `knife` (cuchillo), `baseball bat` (bate) y `scissors` (tijeras) |
| Detección de violencia | Heurística `ViolenceAnalyzer` | — (reglas ligeras) | Combina las señales de abajo y emite una alerta |
| Detección de voz | **YAMNet** (Google, descargado de Kaggle Models con `kagglehub`) | CPU, en un hilo aparte* | Clasifica el audio del micrófono (521 clases) y dice si hablas |
| HUD | OpenCV (`hud.py`) | — | Interfaz limpia: paneles translúcidos, esqueleto, barra de sonido, GPU y FPS |

\* TensorFlow no tiene soporte de GPU en Windows nativo. YAMNet es diminuto (~3 MB), así que en CPU no se nota y deja la GPU entera para YOLOv8s.

### Esqueleto (puntos clave COCO)

```
0 nariz, 1-2 ojos, 3-4 orejas, 5-6 hombros, 7-8 codos, 9-10 muñecas,
11-12 caderas, 13-14 rodillas, 15-16 tobillos
```

El esqueleto se dibuja con la lista `ESQUELETO` de `demo_violencia.py`. Las **muñecas** (`MUNECAS = (9, 10)`) van resaltadas en rojo porque son las que miden los golpes; el ID de cada persona se coloca sobre la **nariz** (`NARIZ = 0`).

### HUD

| Zona | Qué muestra |
|------|-------------|
| Arriba izquierda | Estado: punto verde **SISTEMA NORMAL** o punto rojo **ALERTA: POSIBLE VIOLENCIA** con los motivos debajo. En alerta, toda la imagen se enmarca en rojo |
| Arriba derecha | GPU, FPS y número de personas |
| Personas | Esquinas de caja (en vez de rectángulo completo), esqueleto fino y etiqueta `ID n`. En cian; en rojo si acaba de golpear |
| Armas | Esquinas rojas con el nombre del objeto |
| Abajo izquierda | Panel **AUDIO YAMNet**: barra de sonido, dB y **HABLANDO xx%** o el sonido que domina |

### Señales de violencia

1. **Golpe rápido**: la muñeca se mueve más rápido que un umbral (por defecto 2.5 alturas de cuerpo por segundo). Se normaliza por el tamaño de la persona, así que da igual lo cerca que estés de la cámara.
2. **Contacto entre personas**: un golpe rápido mientras las cajas de dos personas se solapan.
3. **Arma visible**: cuchillo, bate o tijeras en escena.

La alerta solo salta con **3 o más eventos en los últimos 10 fotogramas** (evita falsas alarmas) y se mantiene 2 segundos.

### Voz (YAMNet)

**Barra de sonido:** el micrófono se lee en bloques de 50 ms, así que la barra reacciona al instante: habla bajo y se llenan pocos segmentos verdes; habla fuerte y llega a los amarillos; grita o sopla al micro y llega a los rojos. Sube al momento y baja suave. Va de −60 dB (silencio) a 0 dB (saturado).

Cada 0,5 s YAMNet analiza el último segundo de audio. Si la probabilidad de las clases de voz (`Speech`, `Conversation`, `Narration, monologue`…) supera `--umbral-voz` (0.3), aparece **"MIC: HABLANDO (xx%)"** en amarillo. Si no, se ve qué sonido domina (`Silence`, `Music`, `Typing`…). Si no hay micrófono o red, la voz se desactiva y el video sigue funcionando.

## Arquitectura

```
main.py              # ORQUESTADOR: lee opciones, arranca la voz en segundo plano y lanza el video
├── demo_violencia.py    # video: YOLOv8s pose + objetos en GPU y heurística de violencia
├── hud.py               # interfaz sobre el video (paneles, esqueleto, barra de sonido)
├── deteccion_voz.py     # audio: micrófono + nivel en dB + YAMNet en un hilo
└── test_analizador.py   # pruebas (heurística, HUD, barra de sonido, voz) sin cámara ni modelos
requirements.txt     # dependencias (PyTorch con CUDA 12.6, TensorFlow, kagglehub, sounddevice)
.gitignore           # excluye .venv, pesos .pt, videos, cachés
```

## Requisitos

- Windows 10/11 con **GPU NVIDIA** (probado con RTX 3060 de 12 GB; la RTX 3060 Laptop de 6 GB va sobrada: la demo usa ~1 GB de VRAM).
- **Driver NVIDIA 560 o superior** (CUDA 12.6). Actualízalo desde la NVIDIA App si hace falta.
- Python 3.10 – 3.13.

## Instalación

```powershell
git clone https://github.com/francisc0-PE/dron-concept.git vigia-ai
```

```powershell
cd vigia-ai
```

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\pip install -r requirements.txt
```

Comprueba que PyTorch ve la GPU (debe imprimir `True` y el nombre de la tarjeta):

```powershell
.\.venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Los pesos de YOLOv8s y YAMNet se descargan solos la primera vez (necesita internet esa vez). **Ejecútalo una vez en casa antes de la demo** para no depender del wifi de la reunión.

## Uso

Ejecútalo desde **Windows Terminal / PowerShell normal** (ver "Problemas comunes"):

```powershell
.\.venv\Scripts\python main.py
```

| Opción | Por defecto | Descripción |
|--------|-------------|-------------|
| `--source` | `0` | Índice de la webcam (`0`, `1`…) o ruta a un video (`--source pelea.mp4`) |
| `--conf` | `0.45` | Confianza mínima de detección |
| `--speed` | `2.5` | Umbral del golpe. Bájalo (ej. `1.8`) si no salta la alerta; súbelo si salta demasiado |
| `--sin-voz` | — | Desactiva el micrófono / YAMNet |
| `--mic` | predeterminado | Índice del micrófono |
| `--listar-mics` | — | Muestra los micrófonos disponibles y sale |
| `--umbral-voz` | `0.3` | Probabilidad mínima para considerar que hablas |
| `--test` | — | Ejecuta las pruebas y sale |

Salir: tecla **q** o **ESC**.

En la laptop: **enchúfala a la corriente** y elige el modo de rendimiento máximo; en batería Windows limita la GPU.

### Cómo hacer la demo delante de los inversores

1. `.\.venv\Scripts\python main.py`: apareces con tu esqueleto y **SISTEMA NORMAL** arriba a la izquierda; arriba a la derecha, la GPU y los FPS.
2. Habla bajo y luego fuerte: la barra de sonido sube de verde a amarillo/rojo y aparece **HABLANDO xx%**. Calla: muestra `Silence`.
3. Lanza unos puñetazos rápidos al aire: tu esqueleto se pone rojo, la imagen se enmarca en rojo y aparece **ALERTA: POSIBLE VIOLENCIA — golpe rapido**.
4. Muestra unas tijeras o un cuchillo de cocina: caja roja y **"arma: scissors" / "arma: knife"**.
5. Para una escena de dos personas, usa un video: `--source pelea.mp4`.

## Problemas comunes

**`No se pudo abrir la fuente de video: 0`** o **`[voz] desactivada ... [MME error 1]`**

Casi siempre es un **permiso de Windows**, no un fallo del código. Si instalaste Python desde la **Microsoft Store**, Windows lo trata como una app más y le aplica sus propios permisos de cámara y micrófono. Si están denegados, falla desde cualquier terminal, VS Code incluido. El programa lo detecta y te lo dice en la consola.

Para comprobar si tu Python es el de la Store (si la ruta contiene `WindowsApps\PythonSoftwareFoundation`, lo es):

```powershell
.\.venv\Scripts\python -c "import sys; print(sys.base_prefix)"
```

Solución (una sola vez):

1. Abre *Configuración → Privacidad y seguridad → **Cámara***, activa "Permitir que las aplicaciones accedan a la cámara" y en la lista activa **Python 3.x**.
2. Repite en *Privacidad y seguridad → **Micrófono***.
3. Vuelve a ejecutar `main.py`.

Atajos para abrir esas páginas:

```powershell
start ms-settings:privacy-webcam
```

```powershell
start ms-settings:privacy-microphone
```

Alternativa: instala Python desde [python.org](https://www.python.org/downloads/) (no de la Store) y recrea el `.venv`; ese Python usa el permiso general de "aplicaciones de escritorio".

Otras causas: otra app usando la cámara (OBS, Teams, Zoom…) o varias cámaras: prueba `--source 1` y `--mic N` (ver `--listar-mics`).

**`No se detecta GPU NVIDIA con CUDA`**: actualiza el driver y comprueba que `pip list` muestra `torch 2.14.1+cu126` (no `+cpu`).

## Pruebas

```powershell
.\.venv\Scripts\python main.py --test
```

## Limitaciones (importante para la presentación)

- **No es un modelo de violencia entrenado.** YOLOv8s no trae una clase "violencia"; aquí se infiere con reglas sobre la pose y los objetos. Sirve como demo y como pre-filtro, no como sistema de seguridad en producción.
- Puede dar falsos positivos (bailar, aplaudir rápido, cocinar con un cuchillo) y falsos negativos (golpes fuera de cámara, oclusiones).
- YAMNet dice *si* hay voz, no *qué* se dice ni *quién* habla.
- **Siguiente paso natural:** entrenar un clasificador temporal de acciones (por ejemplo sobre el dataset RWF-2000 o con secuencias de keypoints) y sumar clases de audio como `Screaming` / `Shout` como señal de violencia.
