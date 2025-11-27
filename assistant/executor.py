from __future__ import annotations

import os
from contextlib import nullcontext
from typing import Optional, Tuple, TypedDict

import typer
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
import logfire

from assistant.config import AskConfig, normalize_base_url


class QAState(TypedDict):
    question: str
    answer: str
    summary: str


class QAResult(TypedDict):
    question: str
    answer: str
    model: str
    summary: str


def build_model(config: AskConfig) -> ChatOllama:
    return ChatOllama(
        model=config.model,
        base_url=normalize_base_url(config.host),
        temperature=config.temperature,
        top_p=config.top_p,
    )


def build_chain(model: ChatOllama) -> Runnable:
    prompt = ChatPromptTemplate.from_messages(
        [("system", "You are a concise Q&A assistant."), ("user", "{question}")]
    )
    return prompt | model | StrOutputParser()


def build_eval_chain(model: ChatOllama) -> tuple[ChatPromptTemplate, Runnable]:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Summarize the user's question succinctly given the answer."),
            ("user", "Question: {question}\nAnswer: {answer}\n\nReturn an improved summary of the question."),
        ]
    )
    return prompt, prompt | model | StrOutputParser()


def build_graph(chain: Runnable, eval_chain: Runnable, config: AskConfig) -> Runnable:
    graph = StateGraph(QAState)

    def run_qa(state: QAState) -> QAState:
        typer.echo("Running QA node...")
        if config.stream:
            answer = chain.invoke({"question": state["question"]})
        else:
            answer = chain.invoke({"question": state["question"]})
        return {"question": state["question"], "answer": answer, "summary": ""}

    def run_eval(state: QAState) -> QAState:
        typer.echo("Running evaluation node...")
        summary = eval_chain.invoke(
            {"question": state["question"], "answer": state["answer"]}
        )
        return {**state, "summary": summary}

    graph.add_node("qa", run_qa)
    graph.add_node("evaluate", run_eval)
    graph.set_entry_point("qa")
    graph.add_edge("qa", "evaluate")
    graph.add_edge("evaluate", END)
    return graph.compile()


def stream_chat(model: ChatOllama, question: str) -> str:
    chunks: list[str] = []
    for chunk in model.stream(question):
        if chunk.content:
            print(chunk.content, end="", flush=True)
            chunks.append(chunk.content)
    print()
    return "".join(chunks).strip()


def print_answer(result: QAResult, as_json: bool) -> None:
    if as_json:
        import json

        print(json.dumps(result, indent=2))
    else:
        print(f"Summary: {result['summary']}\nAnswer: {result['answer']}")


def stream_eval(model: ChatOllama, prompt: ChatPromptTemplate, question: str, answer: str) -> str:
    messages = prompt.format_messages(question=question, answer=answer)
    chunks: list[str] = []
    for chunk in model.stream(messages):
        if chunk.content:
            print(chunk.content, end="", flush=True)
            chunks.append(chunk.content)
    print()
    return "".join(chunks).strip()


class AskExecutor:
    def __init__(self, config: AskConfig):
        self.config = config
        self.logfire_enabled = self._configure_logfire()
        self.model = build_model(config)
        self.chain = build_chain(self.model)
        self.eval_prompt, self.eval_chain = build_eval_chain(self.model)
        self.graph = build_graph(self.chain, self.eval_chain, self.config)

    def _configure_logfire(self) -> bool:
        token_present = bool(os.getenv("LOGFIRE_TOKEN"))
        try:
            logfire.configure(
                send_to_logfire="if-token-present",
                service_name=os.getenv("LOGFIRE_SERVICE_NAME", "assistant-cli"),
                environment=os.getenv("LOGFIRE_ENVIRONMENT", "local"),
            )
            if token_present:
                typer.echo("Logfire: sending traces (token detected).")
            else:
                typer.echo("Logfire: running locally (no LOGFIRE_TOKEN).")
            return True
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"Logfire setup skipped: {exc}")
            return False

    def _span(self, name: str, **attrs):
        if not self.logfire_enabled:
            return nullcontext()
        return logfire.span(name, **attrs)

    def ask(self, question: str) -> Tuple[QAResult, bool]:
        try:
            streaming = self.config.stream and not self.config.json_output
            if streaming:
                typer.echo("Running QA node...")
                with self._span("qa", model=self.config.model, question=question):
                    answer = self.chain.invoke({"question": question})
                typer.echo("Running evaluation node (streaming)...")
                with self._span("evaluate", model=self.config.model, question=question):
                    summary = stream_eval(self.model, self.eval_prompt, question, answer)
            else:
                with self._span("qa", model=self.config.model, question=question):
                    state = self.graph.invoke(
                        {"question": question, "answer": "", "summary": ""}
                    )
                answer = state["answer"]
                summary = state.get("summary", "")
            return (
                {
                    "question": question,
                    "answer": answer,
                    "summary": summary,
                    "model": self.config.model,
                },
                streaming,
            )
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"Error during generation: {exc}")
            raise typer.Exit(code=1) from exc
