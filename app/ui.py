"""Interfaz Gradio: une STT + LLM + TTS + Pronunciation Assessment, y
dispara el reporte final de sesión. Usa gr.State para aislar el historial de
conversación por sesión/pestaña; los puntajes de pronunciación se encolan
aparte por session_id (ver app.pronunciation) y se recogen recién al cerrar
la sesión.
"""

import shutil
import tempfile
import time
from pathlib import Path

import gradio as gr

from app import db
from app.pronunciation import collect_scores, drop_assessment, submit_assessment
from app.session_report import DEFAULT_REPORT_MODEL, REPORT_MODELS, generate_report
from app.stt import transcribe_audio
from app.teacher_llm import DEFAULT_PERSONA, get_teacher_turn
from app.tts import synthesize_speech
from app.tutor_guide import write_tutor_guide
from app.ui_html import HEADER_HTML, PERSONA_META, render_conversation, render_persona_cards

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

# Fondo de la página completa. Va en <head> y no en styles.css porque Gradio
# prefija ese CSS con .gradio-container y nunca alcanza a html/body. El color
# debe coincidir con --bg-app de styles.css. <gradio-app> se incluye porque
# Gradio le pone por JS un fondo inline con el color de su propio tema.
PAGE_HEAD = "<style>html, body, gradio-app { background: #0b1120 !important; margin: 0; }</style>"


def _pause_js(*elem_ids: str, before: str = "") -> str:
    """JS que pausa los reproductores indicados. El <audio> que suena lo crea
    wavesurfer dentro de un shadow DOM, así que un querySelector('#id audio')
    no lo encuentra. `before` es JS que corre antes de pausar.
    """
    selector = ", ".join(f"#{elem_id} *" for elem_id in elem_ids)
    return f"""
    () => {{
        {before}
        document.querySelectorAll('{selector}').forEach((el) => {{
            if (el.shadowRoot) {{ el.shadowRoot.querySelectorAll('audio').forEach((a) => a.pause()); }}
        }});
    }}
    """


PAUSE_USER_AUDIO_JS = _pause_js("user-audio")
# window.micRecording cubre la carrera en la que el audio del profesor ya venía en
# camino al empezar a grabar: arranca después de silenciar todo, y se corta ahí.
RECORDING_STARTED_JS = _pause_js("user-audio", "teacher-audio", before="window.micRecording = true;")
RECORDING_STOPPED_JS = "() => { window.micRecording = false; }"
TEACHER_PLAY_WHILE_RECORDING_JS = _pause_js(
    "teacher-audio", before="if (!window.micRecording) { return; }"
)

SESSION_WARNING_SECONDS = 15 * 60
DURATION_WARNING_TEXT = (
    "⏰ Llevas unos 15-20 minutos en esta sesión. Puedes seguir si quieres, "
    "pero es un buen momento para cerrarla si prefieres."
)


def _keep_user_audio(audio_path: str, previous_path: str | None):
    """Copia la grabación a un archivo propio de la app.

    El path que entrega el micrófono vive en el caché de entradas de Gradio y se
    limpia junto con el componente; con la copia el reproductor de "Tu último
    mensaje" conserva el audio igual que el del profesor.

    `previous_path` es la copia del turno anterior (rastreada en gr.State): la
    borramos acá porque este turno la reemplaza, para no dejar un WAV huérfano
    por turno en el directorio temporal del sistema.

    También abre la espera del turno: user_audio_done=False y botón "Responder
    Ahora" visible (ver _release_teacher_audio), y descarta una respuesta
    anterior que haya llegado durante la grabación.
    """
    if previous_path:
        Path(previous_path).unlink(missing_ok=True)
    with tempfile.NamedTemporaryFile(suffix=Path(audio_path).suffix or ".wav", delete=False) as tmp:
        kept_path = tmp.name
    shutil.copyfile(audio_path, kept_path)
    return kept_path, kept_path, False, gr.update(visible=True), None


def _release_teacher_audio(user_audio_done: bool, pending_path: str | None):
    """Entrega el audio del profesor (que se autorreproduce) solo cuando ya
    está listo Y el del usuario terminó o se saltó con "Responder Ahora".

    Se llama después de cada uno de esos dos sucesos, que pueden llegar en
    cualquier orden: el segundo en ocurrir es el que lo libera.
    Devuelve (teacher_audio, pending_teacher_audio, respond_now_btn).
    """
    if pending_path and not user_audio_done:
        return gr.skip(), gr.skip(), gr.skip()
    if pending_path:
        return pending_path, None, gr.update(visible=False)
    # nada pendiente: la respuesta aún no llega o el turno falló
    return gr.skip(), gr.skip(), gr.update(visible=False)


def _format_report(report: dict) -> str:
    lines = ["## Reporte de la sesión", "", report["transcript_summary"], ""]

    if report["grammar_errors"]:
        lines.append("**Gramática a reforzar:**")
        lines += [f"- {item}" for item in report["grammar_errors"]]
        lines.append("")

    if report["vocab_gaps"]:
        lines.append("**Vocabulario pendiente:**")
        lines += [f"- {item}" for item in report["vocab_gaps"]]
        lines.append("")

    if report["pronunciation_scores"]:
        lines.append("**Pronunciación (promedio / primer turno / último turno):**")
        for metric, values in report["pronunciation_scores"].items():
            lines.append(f"- {metric}: {values['average']} / {values['first']} / {values['last']}")
        lines.append("")

    lines.append("**Recomendaciones:**")
    lines.append(report["recommendations"])

    return "\n".join(lines)


def handle_turn(
    audio_path: str | None,
    history: list[dict],
    session_id: int | None,
    memory_summary: str | None,
    session_start: float | None,
    duration_notice: str,
    persona_key: str,
    teacher_audio_path: str | None,
):
    history = history or []

    def result(reply_audio=None, error=""):
        # user_audio no se toca acá: el handler instantáneo (ver build_app) ya
        # lo dejó listo apenas se soltó el botón de grabar. Si lo volviéramos a
        # escribir con el mismo contenido en un path distinto, autoplay se
        # dispararía de nuevo justo cuando llega la respuesta del profesor.
        # El None de mic_input lo limpia para que quede listo para el siguiente turno.
        #
        # El audio del profesor del turno anterior (teacher_audio_path, rastreado
        # en gr.State) sí se borra acá: este turno lo reemplaza en pantalla
        # (incluso cuando reply_audio queda en None por un error de síntesis), así
        # que no hay motivo para dejarlo huérfano en el directorio temporal.
        if teacher_audio_path:
            Path(teacher_audio_path).unlink(missing_ok=True)
        return (
            history,
            render_conversation(history, persona_key),
            gr.skip(),
            None,  # teacher_audio: lo llena _release_teacher_audio cuando toque
            None,
            session_id,
            memory_summary,
            session_start,
            duration_notice,
            duration_notice,
            error,
            reply_audio,
            reply_audio,
        )

    if audio_path is None:
        return result()

    # la sesión se crea en el primer turno, ya con la persona elegida en el dropdown
    if session_id is None:
        user_id = db.get_or_create_default_user()
        session_id = db.create_session(user_id=user_id, persona=persona_key)
        memory_summary = db.get_memory_summary(user_id)
        session_start = time.time()

    # El pronunciation assessment tarda más que el resto del turno junto
    # (9-15s) y sus puntajes no se usan hasta el reporte final, así que se
    # encola y acá no se espera: el turno sigue con STT -> LLM -> TTS y
    # devuelve. Los puntajes se recogen recién al cerrar la sesión (ver
    # handle_end_session / app.pronunciation.collect_scores).
    pronunciation_future = submit_assessment(session_id, audio_path)

    try:
        user_text = transcribe_audio(audio_path)
    except Exception:
        drop_assessment(session_id, pronunciation_future)
        return result(
            error="⚠️ No pude transcribir el audio (problema de conexión con OpenAI). Intenta grabar de nuevo.",
        )

    history.append({"role": "user", "content": user_text})

    try:
        turn = get_teacher_turn(history, persona_key=persona_key, memory_summary=memory_summary)
    except Exception:
        drop_assessment(session_id, pronunciation_future)
        history.pop()  # el profesor no pudo responder; no dejamos un turno de usuario colgado
        return result(
            error="⚠️ El profesor no pudo responder (problema de conexión con la API). Intenta de nuevo.",
        )

    reply_text = turn["reply"]
    history.append({"role": "assistant", "content": reply_text, "suggestion": turn.get("suggestion")})

    reply_audio_path = None
    error = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            reply_audio_path = tmp.name
        synthesize_speech(reply_text, reply_audio_path)
    except Exception:
        reply_audio_path = None
        error = "⚠️ No se pudo generar el audio de la respuesta (Azure), pero el texto sí quedó arriba."

    if session_start and not duration_notice and (time.time() - session_start) >= SESSION_WARNING_SECONDS:
        duration_notice = DURATION_WARNING_TEXT

    return result(reply_audio=reply_audio_path, error=error)


def handle_end_session(
    session_id: int | None,
    history: list[dict],
    model_key: str,
):
    """Devuelve (report_output, tutor_guide_btn)."""
    no_guide = gr.update(value=None, visible=False)
    if not history:
        return "No hubo conversación que reportar todavía.", no_guide

    pronunciation_scores = collect_scores(session_id)

    try:
        report = generate_report(history, pronunciation_scores, model_key=model_key)
    except Exception:
        return "⚠️ No se pudo generar el reporte (problema de conexión con la API). Intenta de nuevo.", no_guide

    db.end_session(session_id)
    user_id = db.get_or_create_default_user()
    db.save_session_report(session_id, user_id, report)

    return _format_report(report), gr.update(value=write_tutor_guide(report), visible=True)


def build_app() -> gr.Blocks:
    db.init_db()

    with gr.Blocks(title="ConversAItion") as demo:
        gr.HTML(HEADER_HTML)

        session_id_state = gr.State(None)
        history_state = gr.State([])  # historial de conversación, aislado por sesión/pestaña
        memory_summary_state = gr.State(None)  # resumen de sesiones previas (Fase 8)
        session_start_state = gr.State(None)  # timestamp del primer turno (Fase 10)
        duration_notice_state = gr.State("")  # aviso de duración, una vez mostrado se mantiene
        persona_state = gr.State(DEFAULT_PERSONA)  # alimenta lo mismo que antes el dropdown
        # rastrean el WAV temporal vigente de cada reproductor para poder borrar
        # el del turno anterior apenas este turno lo reemplaza (ver _keep_user_audio
        # y handle_turn) — si no, cada turno deja dos archivos huérfanos en /tmp.
        user_audio_path_state = gr.State(None)
        teacher_audio_path_state = gr.State(None)
        # turno de reproducción: el profesor espera a que termine el audio del usuario
        user_audio_done_state = gr.State(True)
        pending_teacher_audio_state = gr.State(None)

        duration_notice_output = gr.Markdown(elem_id="duration-notice")
        error_output = gr.Markdown(elem_id="error-notice")

        with gr.Row():
            with gr.Column(scale=2):
                with gr.Column(elem_classes=["persona-panel"]):
                    persona_cards_html = gr.HTML(render_persona_cards(DEFAULT_PERSONA))
                    persona_triggers = {}
                    with gr.Row(visible=True):
                        for key in PERSONA_META:
                            persona_triggers[key] = gr.Button(
                                key, elem_id=f"trigger-{key}", elem_classes=["persona-trigger"]
                            )

                with gr.Column(elem_classes=["mic-section"]):
                    mic_input = gr.Audio(
                        sources=["microphone"], type="filepath", label="Habla aquí", elem_id="mic-recorder"
                    )
                    gr.HTML('<div class="mic-label">Habla aquí</div>')

                # mismo reproductor compacto que el de la respuesta del profesor,
                # para que el estudiante pueda volver a escuchar lo que dijo;
                # autoplay=True porque se llena apenas se suelta el botón de
                # grabar (handler instantáneo más abajo) y debe sonar enseguida.
                # El audio del profesor espera a que éste termine (_release_teacher_audio).
                user_audio = gr.Audio(
                    label="Tu último mensaje (escúchate)",
                    elem_id="user-audio",
                    buttons=[],
                    editable=False,
                    autoplay=True,
                )

                respond_now_btn = gr.Button(
                    "Responder Ahora", visible=False, elem_id="respond-now-btn"
                )

                report_model_dropdown = gr.Dropdown(
                    choices=list(REPORT_MODELS.keys()),
                    value=DEFAULT_REPORT_MODEL,
                    label="Modelo para la retroalimentación final",
                    elem_classes=["model-select"],
                )

            with gr.Column(scale=3):
                with gr.Column(elem_classes=["chat-panel"]):
                    gr.HTML('<div class="chat-panel-title">Conversación</div>')
                    conversation = gr.HTML(render_conversation([], DEFAULT_PERSONA))
                    # se reproduce solo al llegar la respuesta, y queda disponible
                    # para volver a escucharla
                    teacher_audio = gr.Audio(
                        label="Repetir última respuesta",
                        autoplay=True,
                        elem_id="teacher-audio",
                        buttons=[],
                        editable=False,
                    )
                end_session_btn = gr.Button("Terminar sesión", elem_classes=["end-session-btn"])

        report_output = gr.Markdown(label="Reporte final")
        # aparece junto con el reporte (ver app/tutor_guide.py)
        tutor_guide_btn = gr.DownloadButton(
            "Descargar guía para tutor de IA (.md)", visible=False, elem_id="tutor-guide-btn"
        )

        for key, trigger_btn in persona_triggers.items():
            trigger_btn.click(
                lambda k=key: (k, render_persona_cards(k)),
                outputs=[persona_state, persona_cards_html],
            )

        # Al empezar a grabar se silencia todo. user_audio_done=False retiene
        # además una respuesta que siguiera en camino, y la pendiente de sonar se
        # descarta (su texto ya está en el chat): el turno nuevo la reemplaza.
        mic_input.start_recording(None, None, None, js=RECORDING_STARTED_JS)
        mic_input.stop_recording(None, None, None, js=RECORDING_STOPPED_JS)
        mic_input.start_recording(
            lambda: (False, None, gr.update(visible=False)),
            outputs=[user_audio_done_state, pending_teacher_audio_state, respond_now_btn],
            queue=False,
            show_progress="hidden",
        )

        # Handler instantáneo: muestra (y autorreproduce) el audio recién
        # grabado en "Tu último mensaje" apenas se suelta el botón, sin esperar
        # a que handle_turn termine STT -> LLM -> TTS. queue=False lo saca de
        # la cola para que no quede detrás del procesamiento lento. Usa ya la
        # copia persistida (_keep_user_audio) porque es la única escritura de
        # este output en todo el turno — handle_turn ya no la vuelve a tocar.
        mic_input.stop_recording(
            _keep_user_audio,
            inputs=[mic_input, user_audio_path_state],
            outputs=[
                user_audio,
                user_audio_path_state,
                user_audio_done_state,
                respond_now_btn,
                pending_teacher_audio_state,
            ],
            queue=False,
        )

        release_args = {
            "fn": _release_teacher_audio,
            "inputs": [user_audio_done_state, pending_teacher_audio_state],
            "outputs": [teacher_audio, pending_teacher_audio_state, respond_now_btn],
            "queue": False,
            "show_progress": "hidden",
        }

        mic_input.stop_recording(
            handle_turn,
            inputs=[
                mic_input,
                history_state,
                session_id_state,
                memory_summary_state,
                session_start_state,
                duration_notice_state,
                persona_state,
                teacher_audio_path_state,
            ],
            outputs=[
                history_state,
                conversation,
                user_audio,
                teacher_audio,
                mic_input,
                session_id_state,
                memory_summary_state,
                session_start_state,
                duration_notice_state,
                duration_notice_output,
                error_output,
                teacher_audio_path_state,
                pending_teacher_audio_state,
            ],
            # "full" (el default) pinta una insignia "processing | Xs" completa
            # sobre cada output pendiente a la vez (bubble, audio del usuario,
            # audio del profesor...), demasiado ruido. "minimal" deja una sola
            # barra de carga discreta, suficiente para saber que algo está
            # pasando sin tapar el audio del usuario que ya es reproducible.
            show_progress="minimal",
        ).then(**release_args)

        # `stop` = la reproducción llegó al final (pausar a mano no cuenta: ahí
        # el profesor sigue esperando a que se reanude o se pulse el botón).
        user_audio.stop(
            lambda: True, outputs=[user_audio_done_state], queue=False, show_progress="hidden"
        ).then(**release_args)

        # Si la respuesta aún no está lista, sonará en cuanto llegue.
        respond_now_btn.click(None, None, None, js=PAUSE_USER_AUDIO_JS)
        respond_now_btn.click(
            lambda: True, outputs=[user_audio_done_state], queue=False, show_progress="hidden"
        ).then(**release_args)

        end_session_btn.click(
            handle_end_session,
            inputs=[session_id_state, history_state, report_model_dropdown],
            outputs=[report_output, tutor_guide_btn],
        )

        # Autoscroll del panel de chat: #chat-scroll-anchor (ver app/ui_html.py)
        # es el propio div con overflow-y: auto (ver .chat-scroll en
        # styles.css), así que basta con llevar su scrollTop al final cada vez
        # que se re-renderiza con un turno nuevo. requestAnimationFrame espera
        # a que el HTML ya esté pintado antes de medir scrollHeight.
        conversation.change(
            None,
            None,
            None,
            js="""
            () => {
                requestAnimationFrame(() => {
                    const el = document.getElementById('chat-scroll-anchor');
                    if (el) { el.scrollTop = el.scrollHeight; }
                });
            }
            """,
        )

        # Si el usuario estaba volviendo a escuchar su audio cuando arranca el del
        # profesor (p. ej. al repetir la última respuesta), lo pausamos.
        teacher_audio.play(None, None, None, js=PAUSE_USER_AUDIO_JS)
        teacher_audio.play(None, None, None, js=TEACHER_PLAY_WHILE_RECORDING_JS)

    return demo


if __name__ == "__main__":
    build_app().launch(css_paths=[ASSETS_DIR / "styles.css"], head=PAGE_HEAD)
