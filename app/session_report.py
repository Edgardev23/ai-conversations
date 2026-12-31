"""Generación del reporte final de sesión: el LLM sintetiza la conversación
y se combina con la tendencia de puntajes de pronunciación/fluidez de Azure.
"""

import json

import anthropic
from openai import OpenAI

import config

# Modelos "inteligentes" para la retroalimentación final (no para la
# conversación turno a turno, que usa el modelo económico de teacher_llm).
REPORT_MODELS = {
    "OpenAI — gpt-5.6-sol": ("openai", "gpt-5.6-sol"),
    "Claude — Opus 5": ("anthropic", "claude-opus-5"),
}

DEFAULT_REPORT_MODEL = "OpenAI — gpt-5.6-sol"

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "transcript_summary": {
            "type": "string",
            "description": "2-4 sentence summary of what was discussed this session.",
        },
        "corrections": {
            "type": "array",
            "description": (
                "Grammar or phrasing issues the student made this session, most important "
                "first. Exactly one rule per item: if a sentence has several errors, split it "
                "into items and quote only the relevant fragment. Merge repeated instances of "
                "the same rule. Empty if there were none."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Short name of the rule or issue, e.g. 'Past simple of irregular verbs'.",
                    },
                    "said": {
                        "type": "string",
                        "description": "The student's exact words, quoted from the transcript, without quotation marks.",
                    },
                    "correct": {
                        "type": "string",
                        "description": "The same phrase, corrected and natural, without quotation marks.",
                    },
                    "explanation": {
                        "type": "string",
                        "description": "Why it is wrong or unnatural and the rule to apply, in 1-2 sentences.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                        "description": (
                            "high: hurts comprehension or is a basic or repeated error; "
                            "medium: clear error, still understandable; low: only sounds unnatural."
                        ),
                    },
                },
                "required": ["topic", "said", "correct", "explanation", "priority"],
                "additionalProperties": False,
            },
        },
        "vocabulary": {
            "type": "array",
            "description": "Words/phrases the student didn't know in English and said in Spanish instead.",
            "items": {
                "type": "object",
                "properties": {
                    "spanish": {"type": "string", "description": "What the student said in Spanish."},
                    "english": {"type": "string", "description": "The English equivalent."},
                    "example": {"type": "string", "description": "A short example sentence in English."},
                },
                "required": ["spanish", "english", "example"],
                "additionalProperties": False,
            },
        },
        "recommendations": {
            "type": "string",
            "description": "2-4 concrete, actionable recommendations of what to practice next.",
        },
    },
    "required": ["transcript_summary", "corrections", "vocabulary", "recommendations"],
    "additionalProperties": False,
}

PRONUNCIATION_METRICS = ["accuracy", "fluency", "completeness", "prosody", "pronunciation"]

_openai_client = None
_anthropic_client = None


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=config.OPENAI_API_KEY)
    return _openai_client


def _get_anthropic_client() -> anthropic.Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    return _anthropic_client


def _format_transcript(history: list[dict]) -> str:
    lines = []
    for turn in history:
        speaker = "Student" if turn["role"] == "user" else "Teacher"
        lines.append(f"{speaker}: {turn['content']}")
        if turn.get("suggestion"):
            lines.append(f"(Note: a more natural way to say the student's line above: {turn['suggestion']})")
    return "\n".join(lines)


def _aggregate_pronunciation(pronunciation_scores: list[dict]) -> dict:
    """pronunciation_scores: salida de assess_pronunciation() por turno del usuario."""
    aggregated = {}
    for metric in PRONUNCIATION_METRICS:
        values = [turn[metric] for turn in pronunciation_scores if turn.get(metric) is not None]
        if values:
            aggregated[metric] = {
                "average": round(sum(values) / len(values), 1),
                "first": round(values[0], 1),
                "last": round(values[-1], 1),
            }
    return aggregated


def _generate_report_text_openai(model_id: str, prompt: str) -> dict:
    client = _get_openai_client()
    response = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "session_report", "strict": True, "schema": REPORT_SCHEMA},
        },
    )
    return json.loads(response.choices[0].message.content)


def _generate_report_text_anthropic(model_id: str, prompt: str) -> dict:
    client = _get_anthropic_client()
    response = client.messages.create(
        model=model_id,
        max_tokens=8192,
        messages=[{"role": "user", "content": prompt}],
        output_config={"format": {"type": "json_schema", "schema": REPORT_SCHEMA}},
    )
    text = next(block.text for block in response.content if block.type == "text")
    return json.loads(text)


def generate_report(
    history: list[dict],
    pronunciation_scores: list[dict],
    model_key: str = DEFAULT_REPORT_MODEL,
) -> dict:
    """history: turnos de la conversación (los del profesor pueden traer "suggestion").
    pronunciation_scores: lista de dicts de assess_pronunciation(), uno por turno del
    usuario evaluado con éxito (puede estar vacía).
    """
    provider, model_id = REPORT_MODELS[model_key]
    transcript = _format_transcript(history)
    prompt = (
        "Below is the transcript of an English conversation practice session between "
        "an AI teacher and a Spanish-speaking student. Write a session report for the "
        "student. Only report the student's own mistakes, never the teacher's. The "
        "student's lines are speech transcriptions, so ignore punctuation, casing and "
        f"spelling.\n\nTranscript:\n{transcript}"
    )

    if provider == "openai":
        report = _generate_report_text_openai(model_id, prompt)
    elif provider == "anthropic":
        report = _generate_report_text_anthropic(model_id, prompt)
    else:
        raise ValueError(f"Proveedor de modelo desconocido: {provider}")

    # Versión en texto plano de lo anterior: es lo que se guarda en la base y lo que
    # alimenta la memoria entre sesiones (ver db.get_memory_summary).
    report["grammar_errors"] = [
        f"“{item['said']}” → “{item['correct']}”: {item['explanation']}" for item in report["corrections"]
    ]
    report["vocab_gaps"] = [f"{item['english']} ({item['spanish']})" for item in report["vocabulary"]]

    report["pronunciation_scores"] = _aggregate_pronunciation(pronunciation_scores)
    # Sin timestamps locales (gpt-4o-transcribe no los soporta, ver stt.py), la fluidez
    # se mide solo con Azure -> ya está en pronunciation_scores["fluency"].
    report["fluency_metrics"] = {}
    return report
