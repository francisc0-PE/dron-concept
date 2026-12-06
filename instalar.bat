@echo off
rem Instalacion de VIGIA AI en un PC nuevo: doble clic. Una sola vez, con internet (~3 GB de descarga).
cd /d "%~dp0"
echo === VIGIA AI: instalacion (una sola vez, necesita internet, ~3 GB) ===
echo.

set "PY=python"
py -3.13 --version >nul 2>&1 && set "PY=py -3.13"
%PY% --version >nul 2>&1 || (
    echo No se encontro Python 3.13.
    echo Instalalo desde https://www.python.org/downloads/ marcando "Add python.exe to PATH" y vuelve a ejecutar esto.
    goto fin
)

if not exist .venv\Scripts\python.exe (
    echo [1/4] Creando el entorno .venv ...
    %PY% -m venv .venv || goto error
)
echo [2/4] Instalando librerias: PyTorch con CUDA, RF-DETR, OpenCV, audio. Tarda unos minutos ...
.venv\Scripts\python -m pip install --upgrade pip --quiet || goto error
.venv\Scripts\python -m pip install --no-cache-dir -r requirements.txt || goto error
echo [3/4] Descargando los modelos de video ...
.venv\Scripts\python main.py --preparar || goto error
echo [4/4] Comprobando ...
.venv\Scripts\python main.py --test || goto error
.venv\Scripts\python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO DETECTADA: actualiza el driver NVIDIA')"

echo.
echo LISTO. Para la demo:  .venv\Scripts\python main.py --intel
goto fin

:error
echo.
echo ERROR: algo fallo arriba. Revisa el mensaje y la seccion "Problemas comunes" del README.

:fin
echo.
pause
