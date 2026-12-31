# Speaking App

App local para practicar speaking en inglés con un "profesor" de IA por voz: corrige pronunciación y gramática, y da un reporte al final de cada sesión.

## Setup

> Ejecuta cada línea como un comando independiente (no las pegues todas juntas en una sola línea).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp -n .env.example .env  # crea .env solo si no existe; completar con tus API keys
```

## Ejecutar

Con el entorno virtual ya creado (paso anterior), solo hace falta activarlo y lanzar la app:

```bash
source .venv/bin/activate
python -m app.ui
```

Abre `http://127.0.0.1:7860` en el navegador.

> **Nota:** el componente de audio de Gradio crashea la pestaña en Brave (probado en este proyecto). Usa Chromium/Chrome o Firefox mientras no se investigue más a fondo.

## Guía para un tutor de IA

Al terminar la sesión, debajo del reporte aparece **Descargar guía para tutor de IA (.md)**. Pásale ese archivo a cualquier agente de IA (Claude, ChatGPT, etc.) y hará de tutor sobre los errores de esa sesión: los explica, muestra la forma correcta, practica contigo y termina con una evaluación calificada.

Ver `prompt_maestro_app_speaking_ingles.md` (carpeta padre) para la especificación completa del proyecto.
