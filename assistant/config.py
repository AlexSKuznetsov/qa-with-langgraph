from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class AskConfig(BaseModel):
    model: str = Field(..., description="Model name to load via Ollama.")
    host: Optional[str] = Field(
        default=None,
        description="Ollama host URL (defaults to $OLLAMA_HOST or http://127.0.0.1:11434).",
    )
    max_tokens: int = Field(
        256, ge=1, description="Maximum tokens to generate for each answer."
    )
    temperature: float = Field(
        0.6, ge=0.0, le=2.0, description="Sampling temperature for generation."
    )
    top_p: float = Field(
        0.95,
        ge=0.0,
        le=1.0,
        description="Nucleus sampling threshold used by Ollama.",
    )
    json_output: bool = Field(
        False, description="Return the answer as JSON with metadata."
    )
    stream: bool = Field(
        True, description="Stream tokens to the console as they arrive."
    )


def normalize_base_url(host: Optional[str]) -> str:
    raw_host = host or "http://127.0.0.1:11434"
    return raw_host.rstrip("/")
