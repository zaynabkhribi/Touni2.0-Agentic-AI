"""The LLM used by every agent (Groq through LangChain) and the callback that counts tokens."""
from langchain_core.callbacks import BaseCallbackHandler

from src.config import GROQ_MODEL, MAX_TOKENS, TEMPERATURE
from src.usage import USAGE


class UsageCallback(BaseCallbackHandler):
    """Adds the tokens of every LLM call to the shared counter in src/usage.py."""

    def on_llm_end(self, response, **kwargs) -> None:
        input_tokens = output_tokens = 0
        for generations in response.generations:
            for generation in generations:
                metadata = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                input_tokens += metadata.get("input_tokens", 0)
                output_tokens += metadata.get("output_tokens", 0)
        USAGE.add(input_tokens, output_tokens)


USAGE_CALLBACK = UsageCallback()


def get_llm(model: str | None = None, temperature: float = TEMPERATURE):
    """A ChatGroq model. The API key is read from the GROQ_API_KEY environment variable (.env file).
    Tokens are counted by passing USAGE_CALLBACK in the run config (see agent/runner.py)."""
    from langchain_groq import ChatGroq

    name = model or GROQ_MODEL
    extra = {"reasoning_effort": "low"} if name.startswith("openai/gpt-oss") else {}
    return ChatGroq(model=name, temperature=temperature, max_tokens=MAX_TOKENS, max_retries=6, **extra)


# ---- robust calls: Groq sometimes rejects a malformed generation (HTTP 400) ----
import re as _re

from langchain_core.messages import AIMessage, HumanMessage

FORMAT_ERRORS = ("tool_use_failed", "output_parse_failed", "failed to parse", "parsing failed", "failed_generation")
RETRY_HINT = ("Ta dernière sortie était invalide. Réponds directement en français, ou appelle un outil avec des "
              "arguments JSON valides (guillemets simples dans le texte de la requête, sans guillemet imbriqué).")
FORMAT_FALLBACK = "Désolé, le modèle a produit une réponse invalide. Reformule ta question ou réessaie dans un instant."


def _is_format_error(error: Exception) -> bool:
    text = str(error).lower()
    return "400" in text and any(marker in text for marker in FORMAT_ERRORS)


def _salvage_tool_call(error: Exception) -> AIMessage | None:
    """Rebuild a tool call from the `failed_generation` field when the JSON was only slightly broken
    (for example a stray quote). Only a name with a query/sql string is accepted; an unknown tool name is handled by the tool node."""
    text = str(error)
    name = _re.search(r'"name":\s*"(\w+)"', text)
    argument = _re.search(r'"(query|sql)":\s*\\*"(.+?)\\*"\s*[}\\]', text)
    if not (name and argument):
        return None
    return AIMessage(content="", tool_calls=[{"name": name.group(1), "args": {argument.group(1): argument.group(2).strip('\\" ')},
                                              "id": "salvaged_1", "type": "tool_call"}])


def invoke_robust(model, messages, config=None, retries: int = 2):
    """model.invoke with retries when the API rejects a malformed generation (tool_use_failed, output_parse_failed).
    On the retries a hint is added; after the last failure a broken tool call is salvaged if possible,
    otherwise a polite message is returned instead of an exception."""
    attempt_messages = list(messages)
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return model.invoke(attempt_messages, config=config) if config is not None else model.invoke(attempt_messages)
        except Exception as error:  # noqa: BLE001 - only the known format errors are handled, others are re-raised
            if not _is_format_error(error):
                raise
            last_error = error
            attempt_messages = list(messages) + [HumanMessage(content=RETRY_HINT)]
    salvaged = _salvage_tool_call(last_error) if last_error else None
    return salvaged or AIMessage(content=FORMAT_FALLBACK)
