from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langgraph.errors import GraphRecursionError

from agent.llm import get_llm
from agent.prompts import SYSTEM_PROMPT
from agent.schemas import AnalystAnswer
from agent.tools import TOOLS

RECURSION_LIMIT = 20  # graph steps, about 10 model+tool rounds

def build_agent(use_tool_strategy: bool = False):
    # Default: LangChain picks native JSON schema mode when the model supports it.
    # ToolStrategy is the fallback if the proxy rejects response_format.
    response_format = ToolStrategy(AnalystAnswer) if use_tool_strategy else AnalystAnswer
    return create_agent(
        model=get_llm(),
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        response_format=response_format,
    )

agent = build_agent()

def run(question: str) -> dict:
    """Run the agent and return the full state (messages + structured_response)."""
    inputs = {"messages": [{"role": "user", "content": question}]}
    return agent.invoke(inputs, config={"recursion_limit": RECURSION_LIMIT})

def ask(question: str, verbose: bool = False) -> AnalystAnswer:
    """Run the agent and return only the structured answer."""
    try:
        result = run(question)
    except GraphRecursionError:
        return AnalystAnswer(
            answerable=False, sql=None, assumptions=[],
            answer="Stopped: step limit reached without an answer.", confidence="low",
        )

    if verbose:
        for msg in result["messages"]:
            msg.pretty_print()

    answer = result.get("structured_response")
    if answer is None:  # shouldn't happen, but never crash the caller
        return AnalystAnswer(
            answerable=False, sql=None, assumptions=[],
            answer=result["messages"][-1].content or "No answer.", confidence="low",
        )
    return answer

def print_answer(a: AnalystAnswer) -> None:
    print(f"\nAnswer:      {a.answer}")
    print(f"Answerable:  {a.answerable}   Confidence: {a.confidence}")
    for item in a.assumptions:
        print(f"Assumption:  {item}")
    if a.sql:
        print(f"SQL:\n{a.sql}")

def main() -> None:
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
