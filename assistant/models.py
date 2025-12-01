from __future__ import annotations

from typing import TypedDict

from pydantic import BaseModel, Field, field_validator


class QAState(TypedDict):
    """LangGraph state - must remain TypedDict for LangGraph compatibility."""
    question: str
    answer: str
    summary: str


class QAStateModel(BaseModel):
    """Pydantic model for QAState validation."""
    question: str = Field(..., min_length=1, description="The user's question.")
    answer: str = Field(default="", description="The generated answer.")
    summary: str = Field(default="", description="The question summary from evaluation.")

    @classmethod
    def from_typed_dict(cls, state: QAState) -> QAStateModel:
        """Create a validated model from TypedDict."""
        return cls(**state)

    def to_typed_dict(self) -> QAState:
        """Convert back to TypedDict for LangGraph."""
        return {
            "question": self.question,
            "answer": self.answer,
            "summary": self.summary,
        }


class QAResult(BaseModel):
    """Validated result from a Q&A session."""
    question: str = Field(..., min_length=1, description="The user's question.")
    answer: str = Field(..., description="The generated answer.")
    model: str = Field(..., min_length=1, description="The model used for generation.")
    summary: str = Field(..., description="The question summary from evaluation.")

    @field_validator("answer", "summary", mode="before")
    @classmethod
    def normalize_strings(cls, v: str) -> str:
        """Normalize strings by stripping whitespace."""
        if not isinstance(v, str):
            return v
        return v.strip()

    @field_validator("answer", "summary")
    @classmethod
    def validate_non_empty_strings(cls, v: str) -> str:
        """Ensure answer and summary are not empty after normalization."""
        if not v:
            raise ValueError("Answer and summary must not be empty")
        return v

