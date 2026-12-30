import logging

from langchain.agents import create_agent
from langgraph.errors import GraphRecursionError

from agent.config import ROOT
from agent.llm import get_llm
from agent.middleware import MIDDLEWARE
from agent.prompts import SYSTEM_PROMPT
from agent.schemas import AnalystAnswer, fallback_answer
from agent.tools import TOOLS

# Each middleware hook is its own graph step, so this is only a backstop.
# ModelCallLimitMiddleware (12 LLM calls) is the real limit.
RECURSION_LIMIT = 100

agent = create_agent(
    model=get_llm(),
    tools=TOOLS,
    system_prompt=SYSTEM_PROMPT,
    response_format=AnalystAnswer,
    middleware=MIDDLEWARE,
)

def run(question: str) -> dict:
    """Full state: messages + structured_response. Used by evals."""
    inputs = {"messages": [{"role": "user", "content": question}]}
    return agent.invoke(inputs, config={"recursion_limit": RECURSION_LIMIT})

def ask(question: str, verbose: bool = False) -> AnalystAnswer:
    try:
        result = run(question)
    except GraphRecursionError:
        return fallback_answer("Stopped: step limit reached without an answer.")

    if verbose:
        for msg in result["messages"]:
            msg.pretty_print()
    # check_output middleware always sets this; .get is a last safety net
    return result.get("structured_response") or fallback_answer("No answer.")

def print_answer(a: AnalystAnswer) -> None:
    print(f"\nAnswer:      {a.answer}")
    print(f"Answerable:  {a.answerable}   Confidence: {a.confidence}")
    for item in a.assumptions:
        print(f"Assumption:  {item}")
    if a.sql:
        print(f"SQL:\n{a.sql}")

def setup_audit_log() -> None:
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=log_dir / "audit.log", level=logging.INFO, encoding="utf-8",
        format="%(asctime)s %(levelname)s %(message)s",
    )

def main() -> None:
    setup_audit_log()
    print("Ask about the music store. 'trace' toggles the full trace, 'exit' quits.")
    verbose = False
    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if question.lower() == "trace":
            verbose = not verbose
            print(f"Trace {'on' if verbose else 'off'}")
            continue
        print_answer(ask(question, verbose=verbose))

if __name__ == "__main__":
    main()
