# VIGIA AI Mano de Hierro — Vigilancia autónoma con IA local

Prueba de concepto del sistema de percepción para **vigilancia con IA que se ejecuta 100% en local (edge)**: sin nube, sin conexión y con latencia de milisegundos.

Mini proyecto de demostración: usa la **webcam** y el **micrófono**. Te muestra en pantalla (en modo espejo) y analiza cada fotograma en tiempo real con **RF-DETR** y **OpenCV** para detectar **patrones de violencia**, **armas blancas** (y **armas de fuego** con un modelo propio entrenado), **intrusión en una zona restringida**, **merodeo**, **aglomeración** y **personas corriendo**, mientras **YAMNet** escucha el micrófono: **disparos, gritos, alarmas, rotura de cristales, golpes** y voz. Al cerrar genera un **informe PDF de incidentes con las capturas de evidencia**.

**Toda la IA corre solo en GPU NVIDIA (CUDA)**: esqueleto, detector de armas y YAMNet, a **1280×720 y 30 FPS estables**. Si no hay GPU, el programa se detiene con un aviso en vez de ir lento en CPU. En la CPU solo queda lo que no es IA: leer la cámara y el micrófono, dibujar el HUD y emparejar IDs del tracker.

**Licencia Apache 2.0** (uso comercial libre): todos los modelos y librerías son Apache 2.0, MIT o BSD. Ver la sección "Licencia" y el archivo `NOTICE`.

## Mano de Hierro (versión 2)

Segunda versión, con umbrales más estrictos: **detecta antes y no deja pasar nada, pero solo acusa con pruebas.** Bajar sin más todos los umbrales llenaría el informe de falsas alarmas y podría señalar a la persona equivocada (*Persona 3 hizo X*); por eso lo que se adelanta son los avisos y la búsqueda, y las alertas siguen exigiendo confirmación.

| Parámetro | Versión 1 | Mano de Hierro | Efecto |
|-----------|-----------|----------------|--------|
| Confianza mínima de armas (`--conf-armas`) | 0.35 | **0.30** | Ve armas más pequeñas, lejanas o tapadas |
| Confirmación de un arma | 2 pasadas seguidas, en cualquier sitio | **2 pasadas seguidas en el mismo sitio** | Compensa la confianza más baja: dos objetos distintos en lados opuestos de la imagen ya no se confirman entre sí |
| Búsqueda de armas en la laptop (con cargador) | 1 de cada 3 fotogramas (10/s) | **1 de cada 2 (15/s)** | Un arma se confirma entre 0,07 y 0,13 s después de aparecer (antes entre 0,1 y 0,2 s) |
| Escucha de YAMNet | cada 0,5 s | **cada 0,25 s** | Disparos, gritos, alarmas y roturas se detectan hasta 0,25 s antes (cada análisis sigue mirando el último segundo de audio) |
| Aviso de merodeo (`--merodeo`) | 30 s | **20 s** | Avisa antes de quien se queda vigilando |
| Aviso de aglomeración (`--aglomeracion`) | 5 personas | **4 personas** | Avisa antes de un grupo |

Lo que **no** se ha relajado, porque protege la fiabilidad del informe: el golpe sigue necesitando 3 eventos en 10 fotogramas, el impacto confirmado en la cara o un movimiento rápido acompañado de un grito o un sonido de golpe; los puntos del esqueleto siguen necesitando confianza 0,5; el tracker no cambia (un cambio de número atribuiría un hecho a otra persona); y los umbrales de los sonidos que disparan alertas solos (disparo, alarma, rotura) siguen igual. Una revisión independiente con Codex llegó a la misma conclusión.

Si en un lugar concreto salta demasiado, cada valor se puede afinar en `config.toml` (ver "Ajustes a mano") o, para una sola sesión, con su opción: `--conf-armas 0.35 --merodeo 30 --aglomeracion 5` vuelve a los valores de la versión 1. La confirmación del arma en el mismo sitio es parte de esta versión y no se desactiva.

## Rendimiento medido

Video 1280×720 a 30 FPS durante 10 s, con el pipeline completo (pose + tracking + armas + HUD + YAMNet). Medido en una RTX 3060 de 12 GB con Ryzen 5:

| Métrica | Valor medido |
|---------|--------------|
| FPS | **29,8 – 30,0** (299 de 300 fotogramas) |
| Inferencia por fotograma | **~22 ms**: pose 18 ms (528 px) + armas 7,6 ms cada 2 fotogramas |
| VRAM usada por la demo | **~0,4 GB** (cabe de sobra en 6 GB) |
| Dibujo del HUD (con personas y zona) | ~1,6 ms |
| Arranque hasta el primer fotograma | ~21 s (carga de RF-DETR y grabación de sus CUDA Graphs) |

RF-DETR tiene licencia Apache 2.0 (YOLOv8 es AGPL) pero es más pesado: pose y armas cuestan ~22 ms frente a ~9 ms. En el PC de escritorio el margen es justo, y la laptop o el modo batería usan una resolución menor (ver "Perfiles de hardware").

### Cómo se consigue (arquitectura de tiempo real)

1. **Captura en un hilo propio** (`captura.py`): la cámara se lee a 720p/30 FPS en MJPG sin esperar a la IA, y la IA siempre procesa el fotograma más reciente, sin cola ni lag acumulado.
2. **CUDA Graphs** (`detector.py`): con una imagen por fotograma, PyTorch está limitado por la CPU, porque lanza cientos de kernels pequeños y la GPU espera. La red de RF-DETR se graba una vez como grafo CUDA y se reproduce en una sola llamada: la pose baja de ~29 a ~20 ms. Sin dependencias extra; los resultados son idénticos. El modo `cudagraph` de la propia librería da lo mismo pero tarda ~30 s en crearse en cada arranque; el grafo propio, ~1 s.
3. **FP16** en la GPU y `cudnn.benchmark` para el tamaño fijo de 720p.
4. **ByteTrack** (paquete `trackers`, Apache 2.0): con la cámara fija no hace falta compensar el movimiento de la cámara. Cada esqueleto viaja dentro de las detecciones del tracker, así que sigue pegado a su caja aunque el tracker reordene (lo comprueba `--test`).
5. **Detector de armas cada 2–4 fotogramas** (según el perfil): la pose va a 30 FPS y las armas a 7–15 FPS, que para objetos sobra.
6. **Calentamiento** de los modelos y espera a YAMNet antes de abrir la ventana: no hay tirones al arrancar.
7. **YAMNet en la GPU** desde su propio hilo (~1 ms cada 0,25 s). Un cerrojo (`CERROJO_GPU`) evita que coincida con la grabación de los CUDA Graphs al arrancar.
8. **FPS medidos por segundo completo**, no por fotograma, para que el número del HUD sea estable.
9. **Fondos de los paneles reutilizados** (hud.py): la imagen de color de cada panel semitransparente se crea una vez y se guarda; mezclarla cuesta ~0,02 ms. La zona restringida pasó de 2 ms a 0,2 ms.
10. **Capturas y huellas SHA-256 en hilos**: guardar la evidencia no frena el video; el PDF se genera solo al salir.

## Qué hace

| Capa | Modelo / técnica | Dónde corre | Qué aporta |
|------|------------------|-------------|------------|
| Personas + esqueleto | **RF-DETR Keypoint** (17 puntos COCO) + tracker ByteTrack | GPU (FP16) | Detecta a cada persona, le asigna un ID y obtiene 17 puntos clave |
| Armas | **RF-DETR Small** | GPU (FP16) | De fábrica (COCO) detecta **cuchillos**. Las armas de fuego necesitan un modelo entrenado, `armas.pth` (ver "Armas de fuego") |
| Patrones | `ViolenceAnalyzer` | — (reglas ligeras) | Combina pose, armas, zona y audio en los patrones de abajo: **alerta** (rojo) o **aviso** (ámbar) |
| Audio | **YAMNet** (Google), portado a PyTorch* | GPU, en un hilo aparte | Clasifica el audio del micrófono (521 clases): voz, disparos, gritos, alarmas, rotura, golpes |
| HUD | OpenCV (`hud.py`) | — | Interfaz de operador: estado, nivel de amenaza, telemetría, audio, zona y registro de eventos |
| Evidencia | OpenCV + SHA-256 | Hilo aparte | Guarda una captura en `alertas/` por cada incidente, con su huella SHA-256 |
| Informe | **fpdf2** (`informe.py`) | Al salir | PDF con resumen, línea de tiempo, incidentes por tipo y una ficha por incidente con su captura |

\* YAMNet se publica para TensorFlow, que ocupaba 1,5 GB solo para este modelo. Sus pesos oficiales están exportados a `yamnet.npz` (15 MB, va en el repo) y la red está reescrita en PyTorch (`deteccion_voz.py`, clase `Yamnet`). Da los mismos resultados que el original (diferencia máxima 0,0000004; lo comprueba `--test`). En la GPU la diferencia sube a ~0,0003 por la precisión TF32, invisible en la demo. YAMNet es de Google con licencia Apache 2.0.

### Armas de fuego: hace falta entrenar un modelo

COCO, el dataset con el que viene preentrenado RF-DETR, solo tiene la clase `knife`: **con el modelo de fábrica la demo detecta cuchillos, pero no pistolas, rifles ni escopetas.** El detector anterior (YOLO-World) reconocía armas de fuego por su nombre, pero es de Ultralytics (AGPL-3.0) y no se puede usar con una licencia Apache 2.0.

Para detectar armas de fuego hay que entrenar RF-DETR Small con imágenes de pistolas, revólveres, rifles y escopetas (guía de entrenamiento en github.com/roboflow/rf-detr) y guardar el resultado como `armas.pth` junto a `detector.py`: si existe, la demo lo usa en lugar del modelo COCO. Sus nombres de clase deben coincidir con `FUEGO` y `BLANCAS` en `demo_violencia.py`. Antes de usar un conjunto de imágenes, comprueba que su licencia permita uso comercial (CC BY 4.0, CC0 o similar; evita las NC).

### Esqueleto (puntos clave COCO)

```
0 nariz, 1-2 ojos, 3-4 orejas, 5-6 hombros, 7-8 codos, 9-10 muñecas,
11-12 caderas, 13-14 rodillas, 15-16 tobillos
```

El esqueleto se dibuja con la lista `ESQUELETO` de `demo_violencia.py`. Las **muñecas** (`MUNECAS = [9, 10]`) van resaltadas en rojo porque son las que miden los golpes; el ID de cada persona se coloca sobre la **nariz** (`NARIZ = 0`).

### HUD

| Zona | Qué muestra |
|------|-------------|
| Arriba izquierda | Estado: punto verde **SISTEMA NORMAL**, punto ámbar **AVISO** (merodeo, aglomeración, alguien corriendo, grito o golpe sin violencia visible) o punto rojo **ALERTA: VIOLENCIA DETECTADA** / **ALERTA DE SEGURIDAD** (armas, disparo, alarma, rotura, intrusión) con los motivos. Debajo, el **NIVEL DE AMENAZA** (0–100 %, verde → ámbar → rojo) según la densidad de eventos recientes. En alerta, toda la imagen se enmarca en rojo |
| Arriba centro | **VIGIA AI**, **MANO DE HIERRO · 100% LOCAL**, reloj y punto REC parpadeante |
| Arriba derecha | Telemetría: **FPS**, GPU, latencia de inferencia, VRAM, resolución y número de personas |
| Centro | Retícula fina, estilo cámara de vigilancia |
| Abajo derecha | **REGISTRO** de eventos con hora: personas nuevas, alertas (rojo) y avisos (ámbar) |
| Personas | Esquinas de caja (en vez de rectángulo completo), esqueleto fino y etiqueta **PERSONA n** (numeradas 1, 2, 3… en orden de aparición; el mismo número sale en el registro y en el informe). En cian; en ámbar si tiene un aviso (merodeo, corriendo); en rojo si acaba de golpear |
| Armas | Esquinas con etiqueta: **ARMA DE FUEGO** en rojo, **ARMA BLANCA** en ámbar |
| Zona | Rectángulo rojo translúcido **ZONA RESTRINGIDA**, dibujado con el ratón |
| Abajo izquierda | Panel **AUDIO YAMNet**: barra de sonido, dB y **HABLANDO xx%** o el sonido que domina; un sonido de peligro se muestra en grande (**DISPARO 87%**) |

### Patrones de violencia

1. **Golpe rápido**: la muñeca se mueve más rápido que un umbral (por defecto 2.5 alturas de cuerpo por segundo). Se normaliza por el tamaño de la persona, así que da igual lo cerca que estés de la cámara.
2. **Golpe en la cara**, en dos pasos para evitar falsos positivos:
   - **Entrada:** una muñeca rápida *entra* en la zona de una nariz (la propia o la de otra persona, a menos de ~0,6 anchos de hombros, unos 25 cm) viniendo de fuera. Retirar la mano de la cara no cuenta.
   - **Impacto:** al fotograma siguiente la mano *sigue* en la cara. Si ya no está, era un salto del punto clave o la mano pasó de largo, y se descarta.
3. **Contacto entre personas**: un golpe rápido mientras las cajas de dos personas se solapan.
4. **Patada**: un tobillo rápido que sube por encima de la rodilla de la otra pierna. Al andar o correr el tobillo no sube tanto.
5. **Manos arriba** (asalto o rendición): las dos muñecas por encima de la nariz durante **1 segundo** seguido.
6. **Persona en el suelo** (caída o agresión): el torso, de hombros a caderas, a más de 60° de la vertical durante **1 segundo** seguido.
7. **Arma de fuego / arma blanca**: el detector la ve en **dos pasadas seguidas y en el mismo sitio** (un falso positivo de un solo fotograma no cuenta).
8. **Arma en mano**: una muñeca dentro de la caja del arma. Es la señal más fuerte: combina pose y objeto.
9. **Intrusión en zona restringida**: los pies de una persona (tobillos, o el borde de abajo de su caja si no se ven) dentro de la zona dibujada con el ratón.

**Avisos (ámbar):** no son violencia, pero merecen atención. Se anotan en el registro y en el informe; nunca ponen la pantalla en rojo.

- **Merodeo**: una persona de pie sin salir de un radio pequeño (¾ de su altura) durante `--merodeo` segundos (20 por defecto).
- **Persona corriendo**: el centro del cuerpo avanza más de 1,5 alturas por segundo durante ~0,5 s.
- **Aglomeración**: `--aglomeracion` personas o más a la vez (4 por defecto) durante 1 segundo.

**Sonidos de peligro (YAMNet):**

| Sonido | Clases de YAMNet | Efecto |
|--------|------------------|--------|
| Disparo | Gunshot, Machine gun, Fusillade, Explosion… | **Alerta** "disparo"; con un arma de fuego a la vista, **"arma de fuego + disparo"** (imagen + sonido) |
| Rotura | Shatter, Smash/crash, Breaking | **Alerta** "rotura de cristales" |
| Alarma | Alarm, Siren, Fire alarm, Car alarm… | **Alerta** "alarma sonando" |
| Grito | Screaming, Shout, Yell | Con violencia visible, la **refuerza** y la alerta salta al momento; solo, es un **aviso** |
| Golpe | Slap, Whack, Thump | Igual que el grito |

Cada sonido tiene su umbral de probabilidad y cuenta durante 1,5 s después de oírse, para coincidir con lo que se ve.

Golpe rápido y patada saltan con **3 o más eventos en los últimos 10 fotogramas** (evita falsas alarmas). Los patrones ya confirmados (golpe en la cara, armas, sonidos, manos arriba, persona en el suelo, intrusión, golpe + grito) saltan al momento. La alerta se mantiene 2 segundos y queda anotada en el **REGISTRO** con la hora y el motivo. Tras cada alerta el contador interno vuelve a cero: retirar la mano o moverse después no la vuelve a disparar, otra alerta necesita un golpe nuevo.

### Informe PDF de incidentes y evidencias

Durante la demo solo se guardan las capturas; el informe se genera **al terminar**, sea con **q**/**ESC**, cerrando la ventana del video, con **Ctrl+C** en la consola o si el programa falla. Se guarda en `informes/informe_AAAAMMDD_HHMMSS.pdf` y se abre solo. (Cerrar la ventana negra de la consola con la X mata el proceso sin informe: no lo hagas.)

- **Portada**: referencia del informe, duración, número de alertas, avisos y personas, datos de la sesión (GPU, perfil, modelos, fuente), **línea de tiempo** con cada incidente y **incidentes por tipo**.
- **Una ficha por incidente**: captura con el HUD, número, nivel (ALERTA / AVISO), **fecha (dd/mm/aaaa) y hora exacta (hh:mm:ss)**, cada motivo con **quién lo hizo** (p. ej. *Golpe en la cara — Persona 1*, *Contacto entre personas — Personas 1 y 2*), implicados, personas en escena y la **huella SHA-256** de la captura (prueba que la imagen guardada en `alertas/` no se ha modificado). Los sonidos solos (alarma, rotura, disparo sin arma a la vista) no tienen autor.
- **Personas identificadas**: tabla con cada persona, cuándo se la vio por primera y última vez, cuánto tiempo estuvo en escena y en qué incidentes participó.
- Cierre con la nota de integridad y alcance (las detecciones son automáticas y deben revisarse por una persona).

Ejemplo sin cámara: `.\.venv\Scripts\python informe.py`. Para no generarlo: `--sin-informe`.

### Voz (YAMNet)

**Barra de sonido:** el micrófono se lee en bloques de 50 ms, así que la barra reacciona al instante: habla bajo y se llenan pocos segmentos verdes; habla fuerte y llega a los amarillos; grita o sopla al micro y llega a los rojos. Sube al momento y baja suave. Va de −60 dB (silencio) a 0 dB (saturado).

Cada 0,25 s YAMNet analiza el último segundo de audio. Si la probabilidad de las clases de voz (`Speech`, `Conversation`, `Narration, monologue`…) supera `--umbral-voz` (0.3), aparece **"MIC: HABLANDO (xx%)"** en amarillo. Si no, se ve qué sonido domina (`Silence`, `Music`, `Typing`…). Si no hay micrófono, la voz se desactiva y el video sigue funcionando.

## Arquitectura

```
main.py              # ORQUESTADOR: lee opciones, arranca la voz en segundo plano y lanza el video
├── config.py            # lee config.toml (valores de fábrica si falta) y rechaza valores mal escritos
├── demo_violencia.py    # bucle de tiempo real: pose + armas en GPU, patrones, Incidentes (registro + evidencias), EditorZona
├── perfiles.py          # perfiles --ryzen / --intel, calibración, prioridad alta y aviso de batería
├── captura.py           # cámara 720p/30 FPS en un hilo propio (siempre el fotograma más reciente)
├── detector.py          # RF-DETR (personas con pose, armas) en CUDA Graph + seguimiento ByteTrack
├── hud.py               # interfaz de operador (estado, amenaza, telemetría, audio, zona, registro)
├── deteccion_voz.py     # audio: micrófono + nivel en dB + YAMNet (PyTorch): voz y sonidos de peligro
├── informe.py           # informe PDF de incidentes y evidencias (fpdf2)
└── test_analizador.py   # pruebas (patrones, armas, audio, zona, HUD, YAMNet, incidentes, informe) sin cámara
config.toml          # umbrales de RF-DETR y YAMNet para afinar a mano
armas.pth            # (opcional) RF-DETR Small entrenado con armas de fuego; sin él solo se ven cuchillos
yamnet.npz           # pesos de YAMNet (15 MB, Apache 2.0)
LICENSE / NOTICE     # Apache 2.0 y atribución de los componentes de terceros
instalar.bat         # instalación de un clic en un PC nuevo
requirements.txt     # dependencias (PyTorch con CUDA 12.6, RF-DETR, trackers, OpenCV, sounddevice, fpdf2)
.gitignore           # excluye .venv, pesos .pt/.pth (salvo armas.pth), videos, cachés, alertas/ e informes/
.gitattributes       # instalar.bat con saltos de línea de Windows
```

## Requisitos

- Windows 10/11 con **GPU NVIDIA** (probado con RTX 3060 de 12 GB; la RTX 3060 Laptop de 6 GB va sobrada: la demo usa ~0,3 GB de VRAM).
- **Driver NVIDIA 560 o superior** (CUDA 12.6). Actualízalo desde la NVIDIA App si hace falta.
- **Python 3.13** de [python.org](https://www.python.org/downloads/) (marca *"Add python.exe to PATH"* al instalar). Mejor que el de la Microsoft Store, que da problemas de permisos con la cámara y el micrófono.
- **~5 GB libres** en disco e **internet solo para instalar** (~3 GB de descarga). Después funciona sin conexión.
- **No hace falta instalar CUDA ni TensorFlow aparte**: PyTorch trae CUDA dentro y YAMNet ya no usa TensorFlow.

## Instalación en un PC nuevo (por ejemplo, la laptop)

Lo que se baja de GitHub es solo el código (~16 MB). Las librerías (PyTorch con CUDA, RF-DETR, OpenCV…) **no** van en el repositorio: se descargan e instalan en una carpeta `.venv` dentro del proyecto. Para eso sirve `pip install -r requirements.txt`.

**Opción fácil:** descarga el proyecto (botón verde **Code → Download ZIP** en GitHub y descomprímelo, o con `git clone`) y haz **doble clic en `instalar.bat`**. Crea el `.venv`, instala todo, descarga los modelos de RF-DETR y ejecuta las pruebas. Al final debe decir `OK: todas las pruebas pasaron`, el nombre de la GPU y `LISTO`.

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
- Se midió qué más se podía comprimir y **no compensa**: rmas.pt ya está en FP16; pasar YAMNet a FP16 ahorraría ~7 MB (de ~4,6 GB) perdiendo precisión; recortar DLL de PyTorch ahorraría ~400 MB como mucho con riesgo de romper CUDA. Las capturas del PDF van a resolución completa porque son evidencia.
- Para borrarlo todo, basta con eliminar la carpeta del proyecto.

## Cómo actualizar a una versión nueva

No hace falta volver a descargar los ~3 GB: la carpeta `.venv` con las librerías se queda como está, y tampoco se tocan las capturas de `alertas/` ni los PDF de `informes/`.

**Si lo descargaste con `git clone`**, en PowerShell dentro de la carpeta del proyecto:

```powershell
git pull
```

**Si lo descargaste como ZIP**: descarga el ZIP nuevo desde GitHub (**Code → Download ZIP**), descomprímelo y copia todo su contenido **encima** de la carpeta actual, aceptando *Reemplazar los archivos*.

En los dos casos, termina con **doble clic en `instalar.bat`**. Si el `.venv` ya existe no lo vuelve a crear: solo instala las librerías nuevas (si las hay, uno o dos minutos) y pasa las pruebas. Debe terminar con `OK: todas las pruebas pasaron` y `LISTO`. Hace falta internet solo durante la actualización.

**Si afinaste `config.toml`**, guarda una copia antes de actualizar: el ZIP lo sobrescribe con los valores de fábrica, y `git pull` se detiene si la versión nueva también lo cambia (en ese caso ejecuta `git checkout config.toml`, luego `git pull`, y vuelve a poner tus valores).

## Uso

Ejecútalo desde **Windows Terminal / PowerShell normal** (ver "Problemas comunes") con el perfil de cada máquina:

```powershell
.\.venv\Scripts\python main.py --ryzen
```

```powershell
.\.venv\Scripts\python main.py --intel
```

Sin flag, el perfil se elige solo: si la GPU se llama "… Laptop GPU", se usa `--intel`.

## Ajustes a mano (`config.toml`)

Todos los umbrales de RF-DETR (video) y YAMNet (audio) están en **`config.toml`**, en la carpeta del proyecto. Se abre con el Bloc de notas; cada valor lleva al lado qué hace y en qué rango se mueve. Cambia el número, guarda y vuelve a abrir la demo.

| Sección | Qué se ajusta |
|---|---|
| `[deteccion]` | Confianza mínima para personas (`conf`) y armas (`conf_armas`), confianza de los puntos del esqueleto (`kp_conf`) y seguimiento de personas (`buffer_perdida`, `iou_seguimiento`) |
| `[rendimiento]` | Cada cuántos fotogramas se buscan armas en el PC, la laptop y en batería, las dos resoluciones de RF-DETR y el tiempo máximo antes de pasar a la ligera |
| `[patrones]` | Velocidad que cuenta como golpe, golpes necesarios, duración de la alerta, mano en la cara, correr, merodeo y aglomeración |
| `[yamnet]` | Umbral de voz, cada cuánto analiza YAMNet y cuánto dura un sonido detectado |
| `[sonidos]` | Probabilidad mínima de disparo, grito, alarma, rotura y golpe |

La regla general: **si algo salta de más, sube su umbral; si no salta cuando debería, bájalo**. Cambia un valor cada vez y pruébalo, así sabes qué efecto tuvo.

- Las opciones de la línea de comandos mandan sobre el archivo: `--conf-armas 0.35` usa 0,35 aunque `config.toml` diga otra cosa.
- Si un valor está mal escrito (una clave con errata, un texto donde va un número, una probabilidad mayor que 1), la demo no arranca y dice exactamente qué línea revisar. Así un error no deja el valor de fábrica sin avisar.
- Si borras `config.toml`, se usan los valores de fábrica.
- Las pruebas (`--test`) usan siempre los valores de fábrica, así que siguen pasando aunque afines el archivo; solo fallan si `config.toml` tiene un error de escritura o le falta o sobra alguna clave.

## Perfiles de hardware

| | `--ryzen` (PC de escritorio) | `--intel` (laptop) |
|---|---|---|
| Equipo | Ryzen 5 5600 + RTX 3060 12 GB (170 W) | i7-12700H + RTX 3060 Laptop 6 GB (80–130 W) |
| Resolución de RF-DETR | 528 px (384 si no llega) | 528 px con cargador; 384 px sin cargador o si no llega |
| Detector de armas | 1 de cada 2 fotogramas (15/s) | 1 de cada 2 fotogramas (15/s); sin cargador, 1 de cada 4 |
| Prioridad alta + sin EcoQoS | sí | sí: evita que Windows mande Python a los núcleos de eficiencia del Intel 12ª gen |
| Sin cargador | — | modo ahorro automático con 384 px y armas 1 de cada 4 fotogramas; el HUD muestra `BATERIA xx% \| AHORRO` |

**Red de seguridad automática:** al arrancar, después de cargar YAMNet, se mide la inferencia real en esa máquina. Si pasa de **25 ms por fotograma** (`presupuesto_ms` en `config.toml`), baja sola a la resolución ligera (384 px) y lo dice en la consola. El HUD muestra siempre el perfil y el modelo activos. Con `--ligero` se fuerza la resolución ligera desde el principio. La VRAM no es el límite: la demo usa ~0,4 GB.

Resultados en la RTX 3060 de 12 GB (video 720p30 de 10 s, YAMNet activo):

| Comando | Resolución | Calibración | FPS | Fotogramas |
|---------|------------|-------------|-----|------------|
| `--ryzen` | 528 | 22,1 ms | 29,8 | 299/300 |
| `--intel` (con cargador) | 528 | 21,1 ms | 29,7 | 296/300 |
| `--intel` sin cargador (simulado) | 384 | 15,9 ms | 30,0 | 300/300 |

Las pruebas se hicieron en el PC de escritorio: el perfil `--intel` solo cambia los ajustes, la GPU es la misma. **La laptop real (RTX 3060 Laptop, 6 GB) no se ha medido.** Su GPU es más lenta, así que lo esperable es que baje sola a 384 px también con cargador; lo decide la calibración al arrancar.

| Opción | Por defecto | Descripción |
|--------|-------------|-------------|
| `--ryzen` / `--intel` | automático | Perfil de la máquina (ver arriba) |
| `--ligero` | — | Fuerza la resolución ligera de RF-DETR (384 px) |
| `--preparar` | — | Descarga todos los modelos y sale (hazlo con internet) |
| `--source` | `0` | Índice de la webcam (`0`, `1`…) o ruta a un video (`--source pelea.mp4`) |
| `--conf` | `0.45` | Confianza mínima de detección de personas |
| `--conf-armas` | `0.30` | Confianza mínima del detector de armas. Súbela (ej. `0.4`) si confunde objetos (un móvil, una grapadora) con armas; bájala si no ve un arma real |
| `--speed` | `2.5` | Umbral del golpe. Bájalo (ej. `1.8`) si no salta la alerta; súbelo si salta demasiado |
| `--merodeo` | `20` | Segundos de pie en el mismo sitio para el aviso de merodeo (`10` para comprobarlo rápido) |
| `--aglomeracion` | `4` | Personas a la vez para el aviso de aglomeración |
| `--sin-informe` | — | No genera el informe PDF al salir |
| `--sin-voz` | — | Desactiva el micrófono / YAMNet (y con él disparos, gritos, alarmas y roturas) |
| `--mic` | predeterminado | Índice del micrófono |
| `--listar-mics` | — | Muestra los micrófonos disponibles y sale |
| `--umbral-voz` | `0.3` | Probabilidad mínima para considerar que hablas |
| `--test` | — | Ejecuta las pruebas y sale |

Teclas y ratón: **arrastra con el ratón** sobre el video para marcar la **zona restringida** · **z** la borra · **f** pantalla completa · **q** o **ESC** salir (o cerrar la ventana) y generar el informe.

Cada incidente guarda una captura con el HUD en `alertas/` (`alerta_…jpg` o `aviso_…jpg`) y entra en el informe PDF.

### Sin cargador (modo batería)

Funciona. Al arrancar se detecta que la laptop va con batería y entra sola en **modo ahorro**:

- Busca armas 1 de cada 4 fotogramas (7,5 veces por segundo).
- Usa la resolución ligera (384 px) en vez de 528 px. Sin cargador la GPU de la laptop baja mucho su potencia; así se mantienen los 30 FPS, se calienta menos, hace menos ruido y la batería dura más.
- En el HUD sale `ENERGIA: BATERIA xx% | AHORRO` en ámbar (en rojo por debajo del 20 %). Es un dato, no un error.
- Si la desenchufan en plena demo, sigue con la resolución que tenía (recargar el modelo congelaría la imagen unos segundos).

Autonomía orientativa con el sistema en marcha: 45–90 minutos según la batería del modelo de laptop. Para no quedarte corto:

1. Lleva la batería al **100 %** antes de salir.
2. Ensaya en casa **desenchufada**: `.\.venv\Scripts\python main.py --intel` y comprueba que la consola dice `modo ahorro` y que el HUD marca 30 FPS.
3. Arranca el sistema solo cuando se vaya a usar y ciérralo (**q**) al terminar.
4. En Windows, ajusta el modo de energía a **"Máximo rendimiento"** también para batería (Configuración > Sistema > Energía y batería); si no, Windows recorta la GPU todavía más.
5. Baja el brillo de la pantalla y desactiva el ahorro de batería de Windows mientras esté en marcha.

### Lista de comprobación antes de usarlo (laptop)

1. Enchufada si hay enchufe (usa 528 px si le da el tiempo); si no, batería al 100 % (modo ahorro, ver arriba). Modo de energía "Máximo rendimiento" (o el modo Turbo/Performance del fabricante).
2. Cierra juegos, OBS, Discord y navegadores pesados.
3. Haz `--preparar` antes, con internet; después funciona sin conexión.
4. Permisos de cámara y micrófono para Python (ver "Problemas comunes").
5. Ensayo: `.\.venv\Scripts\python main.py --intel`. En consola debe verse `prioridad alta: si`, `Modelo RF-DETR 528` (o 384), `CUDA Graph: activo` y `Fuente: 1280x720 @ 30 FPS`.
6. Si ves tirones: `.\.venv\Scripts\python main.py --intel --ligero`.

### Prueba guiada de funciones

1. `.\.venv\Scripts\python main.py --intel` (o `--ryzen`) y pulsa **f** para pantalla completa: apareces con tu esqueleto, **SISTEMA NORMAL**, **30 FPS** y la latencia de inferencia (~8 ms). **100% LOCAL**: todo corre en la propia máquina, sin enviar imágenes a la nube.
2. Habla bajo y luego fuerte: la barra de sonido sube de verde a amarillo/rojo y aparece **HABLANDO xx%**. Calla: muestra `Silence`.
3. Date un manotazo rápido en la cara (sin hacerte daño): tu esqueleto se pone rojo, la imagen se enmarca en rojo y aparece **ALERTA: VIOLENCIA DETECTADA — golpe en la cara**. Si no salta, el golpe fue lento: repítelo más rápido o arranca con `--speed 1.8`.
4. Lanza unos puñetazos rápidos al aire: **golpe rapido**. Una patada alta: **patada**.
5. Levanta las dos manos por encima de la cabeza y aguanta 1 segundo: **manos arriba**.
6. Muestra un cuchillo de cocina: caja ámbar **ARMA BLANCA**. Cógelo con la mano: **arma blanca en mano**. Una pistola solo se detecta con un `armas.pth` entrenado (ver "Armas de fuego").
7. **Zona restringida**: arrastra con el ratón un rectángulo sobre el suelo a un lado. Camina hasta él: **ALERTA DE SEGURIDAD — intrusión en zona restringida**. Pulsa **z** para borrarla.
8. **Sonidos**: pon en el móvil (cerca del micro) un disparo, una sirena o un cristal rompiéndose: **disparo**, **alarma sonando**, **rotura de cristales**. Con un cuchillo en la mano y el disparo: **arma blanca + disparo**. Un grito solo da un **AVISO** ámbar; un grito con un puñetazo al aire, alerta al momento.
9. **Merodeo**: arranca con `--merodeo 10` y quédate quieto de pie (cuerpo entero en cámara) 10 segundos: aviso ámbar **merodeo (Persona n)**. Cruza la imagen corriendo: **persona corriendo**.
10. Enseña el **REGISTRO** (abajo derecha), pulsa **q** y se abre el **informe PDF** con todos los incidentes, sus capturas y su huella SHA-256.
11. Para una escena de dos personas, una caída o una aglomeración, usa un video: `--source pelea.mp4`.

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

## Limitaciones

- **No es un modelo de violencia entrenado.** RF-DETR no trae una clase "violencia"; aquí se infiere con reglas sobre la pose y las armas. Sirve como demo y como pre-filtro, no como sistema de seguridad en producción.
- Puede dar falsos positivos (bailar, aplaudir rápido, llevarse la mano a la cara muy rápido) y falsos negativos (golpes fuera de cámara, oclusiones).
- **El detector de armas de fuego no está entrenado todavía.** De fábrica solo ve cuchillos (clase `knife` de COCO), con la fiabilidad de un detector general: funciona mejor con el cuchillo bien visible y cerca, y puede fallar con objetos pequeños o tapados por la mano. Ajusta `--conf-armas` en el ensayo. Para producción: entrenar RF-DETR Small con imágenes de pistolas, rifles y cuchillos en cámaras de seguridad (ver "Armas de fuego").
- YAMNet dice *si* hay voz, no *qué* se dice ni *quién* habla.
- **Sonidos:** YAMNet es un clasificador general. Un portazo, una palmada fuerte o un globo pueden sonar a disparo, y una sirena que pasa por la calle cuenta como alarma (cuidado en salas que dan a la calle). Prueba en el lugar de instalación y, si hace falta, sube el umbral de esa categoría en `SONIDOS` (`deteccion_voz.py`).
- **Numeración de personas:** el tracker no reconoce caras. Si alguien sale de la imagen (o queda tapado más de ~1 s) y vuelve, recibe un número nuevo (Persona 1 vuelve como Persona 4). El informe dice qué número hizo qué; quién es esa persona lo confirma un humano con la captura.
- **Merodeo** solo cuenta a personas de pie con las piernas visibles; con la cámara de la laptop a la altura de la mesa, ponte lo bastante lejos para que se vea el cuerpo entero.
- **Siguiente paso natural:** entrenar un clasificador temporal de acciones (por ejemplo sobre el dataset RWF-2000 o con secuencias de keypoints).


## Licencia

Este proyecto se distribuye con la **licencia Apache 2.0** (archivo `LICENSE`): se puede usar, modificar y vender gratis, también en productos comerciales. Los componentes de terceros también permiten uso comercial; la lista completa está en `NOTICE`.

A tener en cuenta:

- **No añadas Ultralytics YOLO ni YOLO-World**: son AGPL-3.0 y obligan a publicar el código o a comprar una licencia empresarial.
- Los modelos RF-DETR **Nano, Small, Medium, Large, Seg y Keypoint** son Apache 2.0. Atto, Femto, Pico, XL y 2XL (`rfdetr[plus]`) tienen otra licencia (PML 1.0): no los uses aquí.
- **fpdf2** (informe PDF) es LGPL-3.0: se puede usar en un producto comercial instalada con pip y sin modificar.
- Los pesos que entrenes (`armas.pth`) heredan las condiciones de las imágenes de entrenamiento: comprueba que permitan uso comercial.
- El historial de Git conserva el `armas.pt` anterior (AGPL-3.0). Si el repositorio se va a distribuir con esta licencia, conviene reescribir el historial o publicar un repositorio nuevo.