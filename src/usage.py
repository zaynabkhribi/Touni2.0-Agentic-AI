"""Counts LLM calls and tokens, so the classic RAG and the agents can be compared on the same basis.

Both code paths add to the same counter: src/generator.py (classic RAG, Groq SDK) and
agent/llm.py (agents, LangChain callback)."""
from dataclasses import dataclass


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self.calls += 1
        self.input_tokens += int(input_tokens or 0)
        self.output_tokens += int(output_tokens or 0)

    def reset(self) -> None:
        self.calls = self.input_tokens = self.output_tokens = 0

    def snapshot(self) -> dict:
        return {
            "llm_calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
        }


USAGE = Usage()
