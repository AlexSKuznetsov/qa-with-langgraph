from __future__ import annotations

import os
from contextlib import nullcontext
from typing import Tuple

import typer
import logfire

from assistant.config import AskConfig
from assistant.models import QAStateModel, QAResult
from assistant.builders import build_model, build_chain, build_eval_chain
from assistant.graph import build_graph


class AskExecutor:
    """Main executor for Q&A sessions with validation and observability."""
    
    def __init__(self, config: AskConfig):
        self.config = config
        self.logfire_enabled = self._configure_logfire()
        self.model = build_model(config)
        self.chain = build_chain(self.model)
        self.eval_prompt, self.eval_chain = build_eval_chain(self.model)
        self.graph = build_graph(self.chain, self.eval_chain, self.config)

    def _configure_logfire(self) -> bool:
        """Configure Logfire for observability."""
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
        """Create a Logfire span if enabled, otherwise a no-op context."""
        if not self.logfire_enabled:
            return nullcontext()
        return logfire.span(name, **attrs)

    def ask(self, question: str) -> Tuple[QAResult, bool]:
        """
        Ask a question and get a validated result.
        
        Args:
            question: The question to ask. Must be non-empty.
            
        Returns:
            Tuple of (QAResult, streaming_flag) where QAResult is a validated Pydantic model.
            
        Raises:
            ValueError: If question is empty or invalid.
            typer.Exit: If generation fails.
        """
        # Validate question input
        if not question or not question.strip():
            raise ValueError("Question must not be empty")
        question = question.strip()
        
        try:
            streaming = self.config.stream and not self.config.json_output
            # Use graph for both streaming and non-streaming cases
            # The graph nodes handle streaming internally
            with self._span("qa", model=self.config.model, question=question):
                # Validate initial state
                initial_state = QAStateModel(
                    question=question,
                    answer="",
                    summary=""
                ).to_typed_dict()
                
                state_dict = self.graph.invoke(initial_state)
                
                # Validate final state
                validated_state = QAStateModel.from_typed_dict(state_dict)
            
            # Create and validate result
            result = QAResult(
                question=validated_state.question,
                answer=validated_state.answer,
                summary=validated_state.summary,
                model=self.config.model,
            )
            
            return (result, streaming)
        except ValueError as exc:
            typer.echo(f"Validation error: {exc}")
            raise typer.Exit(code=1) from exc
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"Error during generation: {exc}")
            raise typer.Exit(code=1) from exc
