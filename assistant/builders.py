from __future__ import annotations

from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from assistant.config import AskConfig, normalize_base_url


def build_model(config: AskConfig) -> ChatOllama:
    """Build a ChatOllama model instance from configuration."""
    return ChatOllama(
        model=config.model,
        base_url=normalize_base_url(config.host),
        temperature=config.temperature,
        top_p=config.top_p,
    )


def build_chain(model: ChatOllama) -> Runnable:
    """Build the main QA chain with prompt and model."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", "You are a concise Q&A assistant."), ("user", "{question}")]
    )
    return prompt | model | StrOutputParser()


def build_eval_chain(model: ChatOllama) -> tuple[ChatPromptTemplate, Runnable]:
    """Build the evaluation chain for question summarization."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Summarize the user's question succinctly given the answer."),
            ("user", "Question: {question}\nAnswer: {answer}\n\nReturn an improved summary of the question."),
        ]
    )
    return prompt, prompt | model | StrOutputParser()

