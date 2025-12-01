from __future__ import annotations

from typing import Optional

import typer

from assistant.config import AskConfig
from assistant.executor import AskExecutor
from assistant.utils import print_answer

app = typer.Typer(help="Local question answering using Ollama + Pydantic AI.")


def interactive_loop(executor: AskExecutor) -> None:
    typer.echo("Interactive Q&A. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            user_question = typer.prompt("You")
        except (EOFError, KeyboardInterrupt):
            typer.echo("\nGoodbye!")
            break

        if user_question.strip().lower() in {"exit", "quit"}:
            typer.echo("Goodbye!")
            break

        if not user_question.strip():
            continue

        result, streamed = executor.ask(user_question)
        print_answer(
            result,
            as_json=executor.config.json_output,
        )


@app.command()
def ask(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        envvar="ASSISTANT_MODEL",
        help="Model name for Ollama (e.g. qwen2.5:3b, llama3:instruct).",
    ),
    host: Optional[str] = typer.Option(
        None,
        "--host",
        envvar="OLLAMA_HOST",
        help="Ollama host URL if not using the default local instance.",
    ),
    max_tokens: int = typer.Option(
        256, "--max-tokens", "-k", help="Maximum number of new tokens to generate."
    ),
    temperature: float = typer.Option(
        0.6, "--temperature", "-t", help="Sampling temperature."
    ),
    top_p: float = typer.Option(
        0.95, "--top-p", help="Nucleus sampling threshold for generation."
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Return the answer as JSON with metadata."
    ),
    stream: bool = typer.Option(
        True,
        "--stream/--no-stream",
        help="Stream tokens to the console as they arrive.",
    ),
    question: Optional[str] = typer.Argument(
        None, help="Question to ask. If omitted, enters interactive mode."
    ),
) -> None:
    """
    Ask a single question or start an interactive prompt using a local Ollama runner.
    """
    config = AskConfig(
        model=model,
        host=host,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        json_output=json_output,
        stream=stream,
    )
    executor = AskExecutor(config)

    if question:
        result, streamed = executor.ask(question)
        print_answer(
            result,
            as_json=config.json_output,
        )
        return

    interactive_loop(executor)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
