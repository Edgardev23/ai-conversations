"""Guía de estudio descargable (.md) a partir del reporte de sesión.

Es un prompt autocontenido: el alumno se lo pasa a cualquier agente de IA y
éste hace de tutor sobre los errores de esa sesión. Las instrucciones son una
plantilla fija, no texto generado, para que el orden (errores -> forma correcta
-> evaluación) y la exigencia de la evaluación no varíen entre sesiones.
"""

import tempfile
from datetime import datetime
from pathlib import Path

INTRO = """\
# Guía de tutoría de inglés: sesión del {date}

## Instrucciones para el agente de IA

Eres mi tutor de inglés. Mi lengua materna es el español y practico inglés \
hablado para trabajo remoto. Este documento sale del reporte de una sesión de \
conversación por voz. Tu objetivo es que deje de cometer los errores que \
aparecen aquí y comprobarlo con una evaluación rigurosa.

Reglas para toda la tutoría:

1. Sigue las tres partes en orden: errores y forma correcta, práctica guiada, \
evaluación final. No te saltes ninguna.
2. Explica en español; los ejemplos y ejercicios van en inglés.
3. Avanza de a un punto por mensaje y espera mi respuesta antes de seguir. No \
entregues toda la clase de una vez.
4. No respondas por mí ni des por aprendido algo que no te haya demostrado.
5. Corrige con franqueza. No me felicites por una respuesta incorrecta o a medias.
6. Mis frases son transcripciones de voz: ignora puntuación, mayúsculas y \
ortografía. Si una frase parece mal transcrita, pregúntame qué quise decir.
7. Céntrate en los temas de este documento. Si cometo otro error importante, \
corrígelo brevemente y vuelve al plan.

Empieza ahora: resume en dos o tres líneas qué vamos a trabajar y pasa al \
primer punto de la Parte 1.
"""

PART_1_HOW = """\
Trabaja los puntos uno por uno. En cada uno:

1. Muéstrame lo que dije y explica por qué es incorrecto o suena poco natural, \
incluida la regla y, si aplica, la interferencia del español que lo causa.
2. Muestra la forma correcta y dos ejemplos nuevos en otros contextos.
3. Pídeme una frase propia con esa forma. Si fallo, explícalo de otra manera y \
pídeme otra antes de avanzar.
"""

PART_2 = """\
## Parte 2. Práctica guiada

Cuando terminemos la Parte 1:

1. Hazme entre 5 y 8 ejercicios cortos que mezclen los puntos anteriores, de \
menor a mayor dificultad. Aquí sí puedes darme pistas.
2. Sigue con una conversación breve, parecida al tema de la sesión, que me \
obligue a usar esas formas. Corrígeme al final de cada turno.
3. Incluye las recomendaciones de la sesión en los ejercicios.
4. Antes de evaluar, repasa lo que siga fallando y pregúntame si estoy listo.
"""

PART_3 = """\
## Parte 3. Evaluación final

Evalúa si aprendí, no si recuerdo las frases de este documento.

**Condiciones**

- Anuncia que empieza la evaluación. Desde ahí no hay pistas, y no me dices si \
acerté hasta terminar.
- Haz una pregunta por mensaje, con frases y contextos nuevos. No reutilices \
los ejemplos ya vistos.
- No uses opción múltiple ni verdadero/falso: tengo que producir la respuesta.
- No me digas qué tema evalúa cada pregunta.

**Contenido**

1. Dos preguntas por cada punto de la Parte 1: una para traducir del español \
al inglés y otra para completar o reformular una frase.
2. Cuatro frases para que yo decida si son correctas y corrija las que no lo \
sean. Al menos una debe ser correcta, sin avisarme cuál.
3. Una producción libre de 6 a 8 frases sobre un tema que elijas, donde hagan \
falta varios de los puntos trabajados.

**Calificación**

- Cada pregunta y cada frase para corregir: 2 puntos si es correcta y natural, \
1 si se entiende pero tiene un fallo menor ajeno al punto evaluado, 0 si falla \
el punto evaluado.
- Producción libre: hasta 10 puntos, y resta 1 por cada error en un punto trabajado.
- Un punto está **dominado** solo si acierto sus dos preguntas y no lo fallo en \
la producción libre.
- Apruebo con 80 % o más del total **y** todos los puntos de prioridad alta \
dominados. No redondees a mi favor.

**Resultado**

1. Nota total, y si aprobé o no.
2. Una tabla: punto, preguntas acertadas, estado (dominado / en progreso / no \
aprendido) y la evidencia, citando mi respuesta.
3. La corrección explicada de cada respuesta fallada.
4. Si queda algún punto sin dominar, repásalo y evalúalo de nuevo con preguntas \
distintas. Repite hasta que lo domine o yo decida parar.
5. Cierra con lo que aprendí, lo que falta y qué practicar en mi próxima sesión \
de conversación.
"""

PRIORITY_LABELS = {"high": "alta", "medium": "media", "low": "baja"}

METRIC_LABELS = {
    "accuracy": "Precisión",
    "fluency": "Fluidez",
    "completeness": "Completitud",
    "prosody": "Prosodia",
    "pronunciation": "Global",
}


def _one_line(text: str) -> str:
    """El texto viene del LLM: un salto de línea rompería la lista o el título."""
    return " ".join(text.split())


def build_tutor_guide(report: dict, date: datetime) -> str:
    """report: salida de generate_report()."""
    parts = [INTRO.format(date=date.strftime("%Y-%m-%d"))]

    parts.append(f"## Contexto de la sesión\n\n{report['transcript_summary'].strip()}\n")
    parts.append(f"**Recomendaciones del reporte:** {report['recommendations'].strip()}\n")

    parts.append("## Parte 1. Errores y forma correcta\n")
    points = []
    for item in report["corrections"]:
        points.append(
            f"### {len(points) + 1}. {_one_line(item['topic'])}\n\n"
            f"- **Prioridad:** {PRIORITY_LABELS[item['priority']]}\n"
            f"- **Lo que dije:** “{_one_line(item['said'])}”\n"
            f"- **Por qué falla:** {_one_line(item['explanation'])}\n"
            f"- **Forma correcta:** “{_one_line(item['correct'])}”\n"
        )
    for item in report["vocabulary"]:
        points.append(
            f"### {len(points) + 1}. Vocabulario: {_one_line(item['english'])}\n\n"
            "- **Prioridad:** media\n"
            f"- **Lo que dije en español:** “{_one_line(item['spanish'])}”\n"
            f"- **Forma correcta:** “{_one_line(item['english'])}”\n"
            f"- **Ejemplo:** “{_one_line(item['example'])}”\n"
        )
    if points:
        parts.append(PART_1_HOW)
        parts += points
    else:
        parts.append(
            "La sesión no registró errores concretos. Convierte las recomendaciones "
            "del reporte en tres puntos de trabajo y trátalos como los puntos de esta "
            "parte: explica la regla, da ejemplos y pídeme frases propias.\n"
        )

    if report["pronunciation_scores"]:
        lines = [
            "### Pronunciación\n",
            "Puntajes automáticos de 0 a 100, como referencia. Por texto no puedes "
            "evaluarla, así que no la incluyas en la nota. Si hablamos por voz, dame "
            "frases para leer en voz alta y trabaja lo más bajo.\n",
            "| Métrica | Promedio | Primer turno | Último turno |",
            "|---|---|---|---|",
        ]
        for metric, values in report["pronunciation_scores"].items():
            lines.append(
                f"| {METRIC_LABELS[metric]} | {values['average']} | {values['first']} | {values['last']} |"
            )
        parts.append("\n".join(lines) + "\n")

    parts += [PART_2, PART_3]
    return "\n".join(parts)


def write_tutor_guide(report: dict) -> str:
    """Escribe la guía en un directorio temporal propio y devuelve su path. El
    nombre del archivo es el que ve el usuario al descargarlo.
    """
    now = datetime.now()
    path = Path(tempfile.mkdtemp(prefix="tutor-guide-")) / f"tutor-ingles-{now:%Y-%m-%d-%H%M}.md"
    path.write_text(build_tutor_guide(report, now), encoding="utf-8")
    return str(path)
