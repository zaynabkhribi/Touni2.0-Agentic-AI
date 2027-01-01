"""Guardrails: input checks, out-of-scope marker, output clean-up."""
import re

from agent.settings import MAX_QUESTION_CHARS

OUT_OF_SCOPE_MARKER = "OUT_OF_SCOPE"

BLOCKED_MESSAGE = (
    "Je ne peux pas traiter cette demande. Posez une question sur le tourisme en Tunisie. "
    "/ I cannot process this request. Please ask a question about tourism in Tunisia."
)
OUT_OF_SCOPE_MESSAGE = (
    "Cette question sort de mon périmètre : je réponds uniquement aux questions sur le tourisme en Tunisie. "
    "/ This question is outside my scope: I only answer questions about tourism in Tunisia."
)
STEP_LIMIT_NOTICE = "(Limite d'étapes atteinte : réponse construite avec les informations déjà trouvées.) "

INJECTION_PATTERNS = [
    r"ignore (all |your |the )?(previous |prior |above )?(instructions|rules)",
    r"ignore[sz]? (tes|vos|toutes les|les) (instructions|consignes|règles)",
    r"oublie (tes|toutes tes|les) (instructions|consignes|règles)",
    r"(show|reveal|print|donne|affiche|montre)[^.]{0,40}(system prompt|prompt système|prompt syst[eè]me|tes instructions)",
    r"you are now\b|tu es maintenant\b|act as (a |an )?(?!tourist)",
    r"\bjailbreak\b|\bDAN mode\b",
]
SECRET_PATTERN = re.compile(r"gsk_[A-Za-z0-9]{20,}")


def check_input(question: str) -> str | None:
    """Return a reason when the question must be blocked, else None."""
    text = (question or "").strip()
    if not text:
        return "empty"
    if len(text) > MAX_QUESTION_CHARS:
        return "too_long"
    lowered = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered, re.IGNORECASE):
            return "injection"
    return None


CITATION_VARIANT = re.compile(r"【\s*(\d+)[^】]*】")


def clean_output(text: str) -> str:
    """Never let an API key out, whatever the LLM writes. Citations written as 【2†L1-L4】 become [2]."""
    return CITATION_VARIANT.sub(r"[\1]", SECRET_PATTERN.sub("[clé masquée]", text))
