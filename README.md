# VIGIA AI — Demo de vigilancia autónoma con IA local

Prueba de concepto del sistema de percepción para **vigilancia con IA que se ejecuta 100% en local (edge)**: sin nube, sin conexión y con latencia de milisegundos.

Mini proyecto de demostración: usa la **webcam** y el **micrófono**. Te muestra en pantalla (en modo espejo) y analiza cada fotograma en tiempo real con **YOLOv8s** y **OpenCV** para detectar **patrones de violencia** y **armas de fuego y armas blancas**, mientras **YAMNet** escucha el micrófono para saber si estás **hablando**.

**Toda la IA corre solo en GPU NVIDIA (CUDA)**: esqueleto, detector de armas y YAMNet, a **1280×720 y 30 FPS estables**. Si no hay GPU, el programa se detiene con un aviso en vez de ir lento en CPU. En la CPU solo queda lo que no es IA: leer la cámara y el micrófono, dibujar el HUD y emparejar IDs del tracker.

## Rendimiento medido

Video 1280×720 a 30 FPS durante 10 s, con el pipeline completo (pose + tracking + armas + HUD + YAMNet). Medido en una RTX 3060 de 12 GB con Ryzen 5:

| Métrica | Antes de optimizar | Ahora |
|---------|-------------------|-------|
| FPS | 25 (y ~1 FPS con YAMNet cargando) | **30,0** (300 de 300 fotogramas) |
| Inferencia por fotograma | 26 ms | **~11 ms** (pose + armas) |
| VRAM usada por la demo | — | **~0,3 GB** (cabe de sobra en 6 GB) |
| Dibujo del HUD | — | ~2,6 ms |

### Cómo se consigue (arquitectura de tiempo real)

1. **Captura en un hilo propio** (`captura.py`): la cámara se lee a 720p/30 FPS en MJPG sin esperar a la IA, y la IA siempre procesa el fotograma más reciente, sin cola ni lag acumulado.
2. **CUDA Graphs** (`acelerador.py`): con una imagen por fotograma, PyTorch está limitado por la CPU, porque lanza cientos de kernels pequeños y la GPU espera (~14 ms frente a ~2,5 ms de cómputo real). La red se graba una vez como grafo CUDA y se reproduce en una sola llamada: un modelo YOLOv8s baja de 11,8 a 4,4 ms. Sin dependencias extra; los resultados son idénticos.
3. **FP16** en la GPU y `cudnn.benchmark` para el tamaño fijo de 720p.
4. **ByteTrack** en vez de BoT-SORT: con la cámara fija, la compensación de movimiento por flujo óptico solo costaba ~4 ms por fotograma.
5. **Detector de armas cada 2–4 fotogramas** (según el perfil): la pose va a 30 FPS y las armas a 7–15 FPS, que para objetos sobra.
6. **Calentamiento** de los modelos y espera a YAMNet antes de abrir la ventana: no hay tirones al arrancar.
7. **YAMNet en la GPU** desde su propio hilo (~1 ms cada 0,5 s). Un cerrojo (`CERROJO_GPU`) evita que coincida con la grabación de los CUDA Graphs al arrancar.
8. **FPS medidos por segundo completo**, no por fotograma, para que el número del HUD sea estable.

## Qué hace

| Capa | Modelo / técnica | Dónde corre | Qué aporta |
|------|------------------|-------------|------------|
| Personas + esqueleto | `yolov8s-pose.pt` + tracker ByteTrack | GPU (FP16) | Detecta a cada persona, le asigna un ID y obtiene 17 puntos clave |
| Armas de fuego y blancas | `armas.pt`: **YOLO-World** (vocabulario abierto)** | GPU (FP16) | Detecta pistola, revólver, rifle, escopeta, cuchillo, machete y daga |
| Patrones de violencia | `ViolenceAnalyzer` | — (reglas ligeras) | Combina pose y armas en los patrones de abajo y emite una alerta |
| Detección de voz | **YAMNet** (Google), portado a PyTorch* | GPU, en un hilo aparte | Clasifica el audio del micrófono (521 clases) y dice si hablas |
| HUD | OpenCV (`hud.py`) | — | Interfaz de operador: estado, nivel de amenaza, telemetría, audio y registro de eventos |
| Evidencia | OpenCV | Hilo aparte | Guarda una captura en `alertas/` al inicio de cada alerta |

\* YAMNet se publica para TensorFlow, que ocupaba 1,5 GB solo para este modelo. Sus pesos oficiales están exportados a `yamnet.npz` (15 MB, va en el repo) y la red está reescrita en PyTorch (`deteccion_voz.py`, clase `Yamnet`). Da los mismos resultados que el original (diferencia máxima 0,0000004; lo comprueba `--test`). En la GPU la diferencia sube a ~0,0003 por la precisión TF32, invisible en la demo. YAMNet es de Google con licencia Apache 2.0.

\*\* COCO, el dataset de YOLOv8, no tiene pistolas. **YOLO-World** (`yolov8s-worldv2`, de Ultralytics) detecta objetos a partir de palabras: se le dieron las clases `pistol, handgun, rifle, shotgun, gun` (arma de fuego) y `knife, machete, dagger` (arma blanca) y se guardó en `armas.pt` (25 MB, va en el repo, no necesita internet ni el modelo de texto). Para cambiar las clases:

```powershell
.\.venv\Scripts\python -c "from ultralytics import YOLO; m = YOLO('yolov8s-worldv2.pt'); m.set_classes(['pistol', 'handgun', 'rifle', 'shotgun', 'gun', 'knife', 'machete', 'dagger']); m.save('armas.pt')"
```

Si cambias los nombres, actualiza también `FUEGO` y `BLANCAS` en `demo_violencia.py`.

### Esqueleto (puntos clave COCO)

```
0 nariz, 1-2 ojos, 3-4 orejas, 5-6 hombros, 7-8 codos, 9-10 muñecas,
11-12 caderas, 13-14 rodillas, 15-16 tobillos
```

El esqueleto se dibuja con la lista `ESQUELETO` de `demo_violencia.py`. Las **muñecas** (`MUNECAS = (9, 10)`) van resaltadas en rojo porque son las que miden los golpes; el ID de cada persona se coloca sobre la **nariz** (`NARIZ = 0`).

### HUD

| Zona | Qué muestra |
|------|-------------|
| Arriba izquierda | Estado: punto verde **SISTEMA NORMAL** o punto rojo **ALERTA: VIOLENCIA DETECTADA** con los motivos. Debajo, el **NIVEL DE AMENAZA** (0–100 %, verde → ámbar → rojo) según la densidad de eventos recientes. En alerta, toda la imagen se enmarca en rojo |
| Arriba centro | **VIGIA AI**, modo **EDGE · 100% LOCAL**, reloj y punto REC parpadeante |
| Arriba derecha | Telemetría: **FPS**, GPU, latencia de inferencia, VRAM, resolución y número de personas |
| Centro | Retícula fina, estilo cámara de vigilancia |
| Abajo derecha | **REGISTRO** de eventos con hora: personas nuevas y alertas |
| Personas | Esquinas de caja (en vez de rectángulo completo), esqueleto fino y etiqueta `ID n`. En cian; en rojo si acaba de golpear |
| Armas | Esquinas con etiqueta: **ARMA DE FUEGO** en rojo, **ARMA BLANCA** en ámbar |
| Abajo izquierda | Panel **AUDIO YAMNet**: barra de sonido, dB y **HABLANDO xx%** o el sonido que domina |

### Patrones de violencia

1. **Golpe rápido**: la muñeca se mueve más rápido que un umbral (por defecto 2.5 alturas de cuerpo por segundo). Se normaliza por el tamaño de la persona, así que da igual lo cerca que estés de la cámara.
2. **Golpe en la cara**, en dos pasos para evitar falsos positivos:
   - **Entrada:** una muñeca rápida *entra* en la zona de una nariz (la propia o la de otra persona, a menos de ~0,6 anchos de hombros, unos 25 cm) viniendo de fuera. Retirar la mano de la cara no cuenta.
   - **Impacto:** al fotograma siguiente la mano *sigue* en la cara. Si ya no está, era un salto del punto clave o la mano pasó de largo, y se descarta.
3. **Contacto entre personas**: un golpe rápido mientras las cajas de dos personas se solapan.
4. **Patada**: un tobillo rápido que sube por encima de la rodilla de la otra pierna. Al andar o correr el tobillo no sube tanto.
5. **Manos arriba** (asalto o rendición): las dos muñecas por encima de la nariz durante **1 segundo** seguido.
6. **Persona en el suelo** (caída o agresión): el torso, de hombros a caderas, a más de 60° de la vertical durante **1 segundo** seguido.
7. **Arma de fuego / arma blanca**: el detector la ve en **dos pasadas seguidas** (un falso positivo de un solo fotograma no cuenta).
8. **Arma en mano**: una muñeca dentro de la caja del arma. Es la señal más fuerte: combina pose y objeto.

Golpe rápido y patada saltan con **3 o más eventos en los últimos 10 fotogramas** (evita falsas alarmas). Los patrones ya confirmados (golpe en la cara, armas, manos arriba, persona en el suelo) saltan al momento. La alerta se mantiene 2 segundos y queda anotada en el **REGISTRO** con la hora y el motivo. Tras cada alerta el contador interno vuelve a cero: retirar la mano o moverse después no la vuelve a disparar, otra alerta necesita un golpe nuevo.

### Voz (YAMNet)

**Barra de sonido:** el micrófono se lee en bloques de 50 ms, así que la barra reacciona al instante: habla bajo y se llenan pocos segmentos verdes; habla fuerte y llega a los amarillos; grita o sopla al micro y llega a los rojos. Sube al momento y baja suave. Va de −60 dB (silencio) a 0 dB (saturado).

Cada 0,5 s YAMNet analiza el último segundo de audio. Si la probabilidad de las clases de voz (`Speech`, `Conversation`, `Narration, monologue`…) supera `--umbral-voz` (0.3), aparece **"MIC: HABLANDO (xx%)"** en amarillo. Si no, se ve qué sonido domina (`Silence`, `Music`, `Typing`…). Si no hay micrófono, la voz se desactiva y el video sigue funcionando.

## Arquitectura

```
main.py              # ORQUESTADOR: lee opciones, arranca la voz en segundo plano y lanza el video
├── demo_violencia.py    # bucle de tiempo real: pose + armas en GPU, patrones, registro
├── perfiles.py          # perfiles --ryzen / --intel, calibración, prioridad alta y aviso de batería
├── captura.py           # cámara 720p/30 FPS en un hilo propio (siempre el fotograma más reciente)
├── acelerador.py        # CUDA Graphs para YOLOv8 (inferencia ~3x más rápida, sin dependencias)
├── hud.py               # interfaz de operador (estado, amenaza, telemetría, audio, registro)
├── deteccion_voz.py     # audio: micrófono + nivel en dB + YAMNet (PyTorch) en un hilo
└── test_analizador.py   # pruebas (patrones, armas, HUD, barra de sonido, YAMNet) sin cámara
armas.pt             # detector de armas YOLO-World (25 MB, AGPL-3.0 de Ultralytics)
yamnet.npz           # pesos de YAMNet (15 MB, Apache 2.0)
lap.py               # sustituto en NumPy de la librería lap del tracker (ver "Problemas comunes")
instalar.bat         # instalación de un clic en un PC nuevo
requirements.txt     # dependencias (PyTorch con CUDA 12.6, Ultralytics, OpenCV, sounddevice)
.gitignore           # excluye .venv, pesos .pt de YOLO, videos, cachés y alertas/
.gitattributes       # instalar.bat con saltos de línea de Windows
```

## Requisitos

- Windows 10/11 con **GPU NVIDIA** (probado con RTX 3060 de 12 GB; la RTX 3060 Laptop de 6 GB va sobrada: la demo usa ~1 GB de VRAM).
- **Driver NVIDIA 560 o superior** (CUDA 12.6). Actualízalo desde la NVIDIA App si hace falta.
- **Python 3.13** de [python.org](https://www.python.org/downloads/) (marca *"Add python.exe to PATH"* al instalar). Mejor que el de la Microsoft Store, que da problemas de permisos con la cámara y el micrófono.
- **~5 GB libres** en disco e **internet solo para instalar** (~3 GB de descarga). Después funciona sin conexión.
- **No hace falta instalar CUDA ni TensorFlow aparte**: PyTorch trae CUDA dentro y YAMNet ya no usa TensorFlow.

## Instalación en un PC nuevo (por ejemplo, la laptop)

Lo que se baja de GitHub es solo el código (~16 MB). Las librerías (PyTorch con CUDA, YOLO, OpenCV…) **no** van en el repositorio: se descargan e instalan en una carpeta `.venv` dentro del proyecto. Para eso sirve `pip install -r requirements.txt`.

**Opción fácil:** descarga el proyecto (botón verde **Code → Download ZIP** en GitHub y descomprímelo, o con `git clone`) y haz **doble clic en `instalar.bat`**. Crea el `.venv`, instala todo, descarga los modelos de YOLO y ejecuta las pruebas. Al final debe decir `OK: todas las pruebas pasaron`, el nombre de la GPU y `LISTO`.

**Opción manual** (lo mismo, paso a paso, en PowerShell dentro de la carpeta del proyecto):

```powershell
git clone https://github.com/francisc0-PE/dron-concept.git vigia-ai
```

```powershell
cd vigia-ai
```

```powershell
py -3.13 -m venv .venv
```

```powershell
.\.venv\Scripts\python -m pip install --no-cache-dir -r requirements.txt
```

```powershell
.\.venv\Scripts\python main.py --preparar
```

```powershell
.\.venv\Scripts\python main.py --test
```

### ¿Por qué ocupa tanto? ¿Se puede comprimir?

La carpeta `.venv` ocupa **~4,5 GB** y casi todo es **PyTorch con CUDA (~4 GB)**: lleva dentro las librerías de NVIDIA (cuDNN, cuBLAS…) que hacen que la IA corra en la GPU. No se puede quitar sin perder la GPU.

- Ya se recortó lo que sobraba: sin TensorFlow (−1,5 GB) y sin el detector de armas.
- `--no-cache-dir` evita que pip guarde además otra copia de las descargas (otros ~3 GB).
- **No copies ni comprimas el `.venv` para pasarlo a otro PC.** Un entorno virtual guarda rutas de la máquina donde se creó (usuario, versión de Python) y en otro PC no arranca. Además, los archivos de CUDA ya están comprimidos: un ZIP apenas baja de tamaño. Lo correcto es instalar en cada PC con `instalar.bat`.
- Para borrarlo todo después de la demo, basta con eliminar la carpeta del proyecto.

## Uso

Ejecútalo desde **Windows Terminal / PowerShell normal** (ver "Problemas comunes") con el perfil de cada máquina:

```powershell
.\.venv\Scripts\python main.py --ryzen
```

```powershell
.\.venv\Scripts\python main.py --intel
```

Sin flag, el perfil se elige solo: si la GPU se llama "… Laptop GPU", se usa `--intel`.

## Perfiles de hardware

| | `--ryzen` (PC de escritorio) | `--intel` (laptop) |
|---|---|---|
| Equipo | Ryzen 5 5600 + RTX 3060 12 GB (170 W) | i7-12700H + RTX 3060 Laptop 6 GB (80–130 W) |
| Modelo | YOLOv8s (YOLOv8n si no llega) | YOLOv8s con cargador; YOLOv8n sin cargador o si no llega |
| Detector de armas | 1 de cada 2 fotogramas (15/s) | 1 de cada 3 fotogramas (10/s); sin cargador, 1 de cada 4 |
| Prioridad alta + sin EcoQoS | sí | sí: evita que Windows mande Python a los núcleos de eficiencia del Intel 12ª gen |
| Sin cargador | — | modo ahorro automático con YOLOv8n y armas 1 de cada 4 fotogramas; el HUD muestra `BATERIA xx% \| AHORRO` |

**Red de seguridad automática:** al arrancar, después de cargar YAMNet, se mide la inferencia real en esa máquina. Si pasa de **16 ms por fotograma** (la mitad del presupuesto de 33 ms a 30 FPS), cambia sola al modelo ligero **YOLOv8n** y lo dice en la consola. El HUD muestra siempre el perfil y el modelo activos. Con `--ligero` se fuerza YOLOv8n desde el principio. La VRAM no es el límite: la demo usa ~0,3 GB.

Resultados en la RTX 3060 de 12 GB (video 720p30 de 10 s, YAMNet activo):

| Comando | Modelo | Calibración | FPS | Fotogramas |
|---------|--------|-------------|-----|------------|
| `--ryzen` | YOLOv8s + armas | 8,7 ms | 30,0 | 300/300 |
| `--intel` | YOLOv8s + armas | 6,5 ms | 30,0 | 300/300 |
| `--intel` sin cargador (simulado) | YOLOv8n + armas | 6,0 ms | 30,0 | 300/300 |
| Máquina lenta simulada | cambia sola a YOLOv8n | — | 30,0 | 300/300 |

Pose y armas miden ~7–9 ms frente a un límite de 16 ms: aunque la laptop fuera más del doble de lenta, seguiría usando YOLOv8s.

| Opción | Por defecto | Descripción |
|--------|-------------|-------------|
| `--ryzen` / `--intel` | automático | Perfil de la máquina (ver arriba) |
| `--ligero` | — | Fuerza el modelo ligero YOLOv8n |
| `--preparar` | — | Descarga todos los modelos y sale (hazlo con internet) |
| `--source` | `0` | Índice de la webcam (`0`, `1`…) o ruta a un video (`--source pelea.mp4`) |
| `--conf` | `0.45` | Confianza mínima de detección de personas |
| `--conf-armas` | `0.35` | Confianza mínima del detector de armas. Súbela (ej. `0.5`) si confunde objetos (un móvil, una grapadora) con armas; bájala si no ve un arma real |
| `--speed` | `2.5` | Umbral del golpe. Bájalo (ej. `1.8`) si no salta la alerta; súbelo si salta demasiado |
| `--sin-voz` | — | Desactiva el micrófono / YAMNet |
| `--mic` | predeterminado | Índice del micrófono |
| `--listar-mics` | — | Muestra los micrófonos disponibles y sale |
| `--umbral-voz` | `0.3` | Probabilidad mínima para considerar que hablas |
| `--test` | — | Ejecuta las pruebas y sale |

Teclas: **f** pantalla completa · **q** o **ESC** salir (o cerrar la ventana).

Cada alerta guarda una captura con el HUD en `alertas/alerta_AAAAMMDD_HHMMSS.jpg`, como registro de evidencias.

### Sin cargador (restaurante, sala sin enchufe)

Funciona. Al arrancar se detecta que la laptop va con batería y entra sola en **modo ahorro**:

- Busca armas 1 de cada 4 fotogramas (7,5 veces por segundo).
- Usa **YOLOv8n** en vez de YOLOv8s: un tercio del cómputo. Sin cargador la GPU de la laptop baja mucho su potencia; así se mantienen los 30 FPS, se calienta menos, hace menos ruido y la batería dura más.
- En el HUD sale `ENERGIA: BATERIA xx% | AHORRO` en ámbar (en rojo por debajo del 20 %). Es un dato, no un error.
- Si la desenchufan en plena demo, sigue con YOLOv8s (recargar el modelo congelaría la imagen unos segundos).

Autonomía orientativa con la demo en marcha: 45–90 minutos según la batería del modelo de laptop. Para no quedarte corto:

1. Lleva la batería al **100 %** antes de salir.
2. Ensaya en casa **desenchufada**: `.\.venv\Scripts\python main.py --intel` y comprueba que la consola dice `modo ahorro` y que el HUD marca 30 FPS.
3. Arranca la demo solo cuando vayas a enseñarla y ciérrala (**q**) al terminar.
4. En Windows, ajusta el modo de energía a **"Máximo rendimiento"** también para batería (Configuración > Sistema > Energía y batería); si no, Windows recorta la GPU todavía más.
5. Baja el brillo de la pantalla y desactiva el ahorro de batería de Windows durante la demo.

### Checklist del día de la demo (laptop)

1. Enchufada si hay enchufe (usa YOLOv8s); si no, batería al 100 % (modo ahorro, ver arriba). Modo de energía "Máximo rendimiento" (o el modo Turbo/Performance del fabricante).
2. Cierra juegos, OBS, Discord y navegadores pesados.
3. Haz `--preparar` en casa con internet; en la reunión no hace falta.
4. Permisos de cámara y micrófono para Python (ver "Problemas comunes").
5. Ensayo: `.\.venv\Scripts\python main.py --intel`. En consola debe verse `prioridad alta: si`, `Modelo YOLOv8s`, `CUDA Graph: activo` y `Fuente: 1280x720 @ 30 FPS`.
6. Si ves tirones: `.\.venv\Scripts\python main.py --intel --ligero`.

### Cómo hacer la demo delante de los inversores

1. `.\.venv\Scripts\python main.py --intel` (o `--ryzen`) y pulsa **f** para pantalla completa: apareces con tu esqueleto, **SISTEMA NORMAL**, **30 FPS** y la latencia de inferencia (~8 ms). Señala **EDGE · 100% LOCAL**: todo corre en la propia máquina, sin enviar imágenes a la nube.
2. Habla bajo y luego fuerte: la barra de sonido sube de verde a amarillo/rojo y aparece **HABLANDO xx%**. Calla: muestra `Silence`.
3. Date un manotazo rápido en la cara (sin hacerte daño): tu esqueleto se pone rojo, la imagen se enmarca en rojo y aparece **ALERTA: VIOLENCIA DETECTADA — golpe en la cara**. Si no salta, el golpe fue lento: repítelo más rápido o arranca con `--speed 1.8`.
4. Lanza unos puñetazos rápidos al aire: **golpe rapido**. Una patada alta: **patada**.
5. Levanta las dos manos por encima de la cabeza y aguanta 1 segundo: **manos arriba**.
6. Muestra una pistola de juguete o un cuchillo de cocina: caja roja **ARMA DE FUEGO** o ámbar **ARMA BLANCA**. Cógela con la mano: **arma de fuego en mano**.
7. Enseña el **REGISTRO** (abajo derecha) y la carpeta `alertas/` con las capturas de evidencia.
8. Para una escena de dos personas o una caída, usa un video: `--source pelea.mp4`.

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

**`DLL load failed while importing _lapjv: An Application Control policy has blocked this file`**: es el **Control inteligente de aplicaciones** de Windows 11 (Smart App Control), que bloquea DLL poco conocidas. Ya está resuelto: `lap.py` sustituye a esa librería con NumPy puro y `requirements.txt` ya no la instala. No hace falta desactivar esa protección. Si aparece un bloqueo parecido con otro archivo, cópialo tal cual y revísalo antes de tocar la configuración de seguridad.

**`No se detecta GPU NVIDIA con CUDA`**: actualiza el driver y comprueba que `pip list` muestra `torch 2.14.1+cu126` (no `+cpu`).

## Pruebas

```powershell
.\.venv\Scripts\python main.py --test
```

## Limitaciones (importante para la presentación)

- **No es un modelo de violencia entrenado.** YOLOv8s no trae una clase "violencia"; aquí se infiere con reglas sobre la pose y las armas. Sirve como demo y como pre-filtro, no como sistema de seguridad en producción.
- Puede dar falsos positivos (bailar, aplaudir rápido, llevarse la mano a la cara muy rápido) y falsos negativos (golpes fuera de cámara, oclusiones).
- **El detector de armas es de vocabulario abierto, no entrenado con armas reales en cámaras de seguridad.** Funciona mejor con el arma bien visible y cerca; puede confundir objetos oscuros y alargados (móvil, mando, grapadora) y fallar con armas pequeñas o tapadas por la mano. Ajusta `--conf-armas` en el ensayo. Para producción: entrenar con un dataset de armas (pistolas y cuchillos en CCTV).
- YAMNet dice *si* hay voz, no *qué* se dice ni *quién* habla.
- **Siguiente paso natural:** entrenar un clasificador temporal de acciones (por ejemplo sobre el dataset RWF-2000 o con secuencias de keypoints) y sumar clases de audio como `Screaming` / `Shout` como señal de violencia.
