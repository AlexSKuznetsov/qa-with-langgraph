from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langgraph.graph import END, StateGraph

from assistant.config import AskConfig
from assistant.models import QAState, QAStateModel


def build_graph(chain: Runnable, eval_chain: Runnable, config: AskConfig) -> Runnable:
    """Build the LangGraph workflow for Q&A with evaluation."""
    graph = StateGraph(QAState)

    def run_qa(state: QAState) -> QAState:
        """Run the QA node to generate an answer."""
        from typer import echo
        
        echo("Running QA node...")
        # Validate input state
        validated_state = QAStateModel.from_typed_dict(state)
        
        # Only stream to stdout if streaming is enabled and not outputting JSON
        should_stream = config.stream and not config.json_output
        if should_stream:
            # Stream tokens and print them as they arrive
            chunks: list[str] = []
            for chunk in chain.stream({"question": validated_state.question}):
                if chunk:
                    print(chunk, end="", flush=True)
                    chunks.append(chunk)
            print()  # Newline after streaming
            answer = "".join(chunks).strip()
        else:
            answer = chain.invoke({"question": validated_state.question})
        
        # Validate and return state
        result_state = QAStateModel(
            question=validated_state.question,
            answer=answer,
            summary="",
        )
        return result_state.to_typed_dict()

    def run_eval(state: QAState) -> QAState:
        """Run the evaluation node to generate a summary."""
        from typer import echo
        
        echo("Running evaluation node...")
        # Validate input state
        validated_state = QAStateModel.from_typed_dict(state)
        
        # Only stream to stdout if streaming is enabled and not outputting JSON
        should_stream = config.stream and not config.json_output
        if should_stream:
            # Stream tokens and print them as they arrive
            chunks: list[str] = []
            for chunk in eval_chain.stream(
                {"question": validated_state.question, "answer": validated_state.answer}
            ):
                if chunk:
                    print(chunk, end="", flush=True)
                    chunks.append(chunk)
            print()  # Newline after streaming
            summary = "".join(chunks).strip()
        else:
            summary = eval_chain.invoke(
                {"question": validated_state.question, "answer": validated_state.answer}
            )
        
        # Validate and return state
        result_state = QAStateModel(
            question=validated_state.question,
            answer=validated_state.answer,
            summary=summary,
        )
        return result_state.to_typed_dict()

    graph.add_node("qa", run_qa)
    graph.add_node("evaluate", run_eval)
    graph.set_entry_point("qa")
    graph.add_edge("qa", "evaluate")
    graph.add_edge("evaluate", END)
    return graph.compile()

