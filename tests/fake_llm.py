"""A scripted chat model for tests: no network, no API key. Each call returns the next scripted message."""
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def ai(content="", tool_calls=None, tokens=(100, 20)):
    return AIMessage(content=content, tool_calls=tool_calls or [],
                     usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1],
                                     "total_tokens": tokens[0] + tokens[1]})


def call(name, args, id="c1"):
    return {"name": name, "args": args, "id": id, "type": "tool_call"}


class FakeLLM(BaseChatModel):
    script: list
    log: list = []

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if not self.script:
            raise RuntimeError("fake LLM script is empty")
        item = self.script.pop(0)
        message = item(messages) if callable(item) else item
        self.log.append(messages)
        return ChatResult(generations=[ChatGeneration(message=message)])
