from __future__ import annotations

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

from assistant.models import QAResult


def print_answer(result: QAResult, as_json: bool) -> None:
    """Print the Q&A result in the requested format."""
    if as_json:
        import json

        # Pydantic models have model_dump() for dict conversion
        print(json.dumps(result.model_dump(), indent=2))
    else:
        print(f"Summary: {result.summary}\nAnswer: {result.answer}")


def stream_chat(model: ChatOllama, question: str) -> str:
    """Stream chat response from model and return full answer."""
    chunks: list[str] = []
    for chunk in model.stream(question):
        if chunk.content:
            print(chunk.content, end="", flush=True)
            chunks.append(chunk.content)
    print()
    return "".join(chunks).strip()


def stream_eval(model: ChatOllama, prompt: ChatPromptTemplate, question: str, answer: str) -> str:
    """Stream evaluation response and return full summary."""
    messages = prompt.format_messages(question=question, answer=answer)
    chunks: list[str] = []
    for chunk in model.stream(messages):
        if chunk.content:
            print(chunk.content, end="", flush=True)
            chunks.append(chunk.content)
    print()
    return "".join(chunks).strip()

