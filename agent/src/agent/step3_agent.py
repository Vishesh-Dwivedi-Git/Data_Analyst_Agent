import logging
import uuid
import sqlite3

from langchain.agents import create_agent
from langgraph.errors import GraphRecursionError

from agent.config import ROOT
from agent.llm import get_llm
from agent.middleware import MIDDLEWARE
from agent.prompts import SYSTEM_PROMPT
from agent.schemas import AnalystAnswer, fallback_answer
from agent.tools import TOOLS
from langchain.agents.structured_output import StructuredOutputValidationError, ToolStrategy

#from langgraph.checkpoint.memory import InMemorySaver 

from langgraph.checkpoint.sqlite import SqliteSaver
from agent.config import MEMORY_DB_PATH,ROOT
from langchain.agents.structured_output import ToolStrategy
from typing import Callable

from langgraph.types import Command

# Each middleware hook is its own graph step, so this is only a backstop.
# ModelCallLimitMiddleware (12 LLM calls) is the real limit.
RECURSION_LIMIT = 100
# checkpointer=InMemorySaver()

MEMORY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
memory_conn = sqlite3.connect(MEMORY_DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(memory_conn)


agent = create_agent(
    model=get_llm(),
    tools=TOOLS,
    system_prompt=SYSTEM_PROMPT,
    response_format=ToolStrategy(AnalystAnswer),
    middleware=MIDDLEWARE,
    checkpointer=checkpointer
)
def review(value: dict) -> dict:
    """Ask the human about each paused tool call. Returns the resume payload."""
    decisions = []
    for req in value["action_requests"]:
        print("\n" + "=" * 60)
        print(req["description"])
        print("=" * 60)
        while True:
            choice = input("[a]pprove / [e]dit / [r]eject: ").strip().lower()
            if choice in {"a", "approve"}:
                decisions.append({"type": "approve"})
                break
            if choice in {"e", "edit"}:
                sql = input("New SQL (one line): ").strip()
                if sql:
                    decisions.append({"type": "edit",
                                      "edited_action": {"name": req["name"], "args": {"sql": sql}}})
                    break
            elif choice in {"r", "reject"}:
                reason = input("Reason (optional): ").strip()
                decision = {"type": "reject"}
                if reason:
                    decision["message"] = reason
                decisions.append(decision)
                break
    return {"decisions": decisions}

def auto_approve(value: dict) -> dict:
    """For evals and scripts: approve everything without asking."""
    return {"decisions": [{"type": "approve"} for _ in value["action_requests"]]}

def is_summary(m) -> bool:
    return m.additional_kwargs.get("lc_source") == "summarization"

def list_threads() -> list[str]:
    """Thread IDs that have saved checkpoints, newest first."""
    seen: list[str] = []
    for cp in checkpointer.list(None):
        tid = cp.config["configurable"]["thread_id"]
        if tid not in seen:
            seen.append(tid)
    return seen


def make_config(thread_id: str) -> dict:
    return {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": thread_id}}

Reviewer = Callable[[dict], dict]

def _finish(result: dict, config: dict, reviewer: Reviewer) -> dict:
    # One pause per model turn, so keep resuming until the run completes
    while "__interrupt__" in result:
        value = result["__interrupt__"][0].value
        result = agent.invoke(Command(resume=reviewer(value)), config=config)
    return result

def run(question: str, thread_id: str, reviewer: Reviewer = review) -> dict:
    config = make_config(thread_id)
    inputs = {"messages": [{"role": "user", "content": question}]}
    return _finish(agent.invoke(inputs, config=config), config, reviewer)

def resume_pending(thread_id: str, reviewer: Reviewer = review) -> dict | None:
    """If the thread was left paused at a review, finish it. None if nothing is pending."""
    config = make_config(thread_id)
    snapshot = agent.get_state(config)
    if not snapshot.interrupts:
        return None
    print("This conversation has a query waiting for your review.")
    result = agent.invoke(Command(resume=reviewer(snapshot.interrupts[0].value)), config=config)
    return _finish(result, config, reviewer)

def ask(question: str, thread_id: str, verbose: bool = False,reviewer:Reviewer=review) -> AnalystAnswer:
    try:
        result = run(question, thread_id, reviewer)
    except GraphRecursionError:
        return fallback_answer("Stopped: step limit reached without an answer.")
    except StructuredOutputValidationError:
        return fallback_answer("Sorry, I couldn't format an answer. Please rephrase and try again.")


    if verbose:
        msgs = result["messages"]
        # The thread now holds every turn, so print only this turn (from the last question on)
        start = max((i for i, m in enumerate(msgs) if m.type == "human" and not is_summary(m)), default=0)

        for msg in msgs[start:]:
            msg.pretty_print()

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
def show_history(thread_id: str) -> None:
    messages = agent.get_state(make_config(thread_id)).values.get("messages", [])
    questions = [m.content for m in messages if m.type == "human" and not is_summary(m)]
    summaries = [m.content for m in messages if is_summary(m)]

    print(f"Thread {thread_id[:8]}: {len(messages)} messages, {len(questions)} recent questions")
    if summaries:
        print(f"  Summary of earlier turns:\n  {summaries[-1][:400]}...")
    for i, q in enumerate(questions, 1):
        print(f"  {i}. {q}")

def main() -> None:
    setup_audit_log()
    print("Commands: 'new', 'history', 'threads', 'resume <id>', 'trace', 'exit'")
    thread_id = str(uuid.uuid4())
    verbose = False

    try:
        while True:
            question = input("\nQuestion: ").strip()
            if not question:
                continue
            cmd = question.lower()

            if cmd in {"exit", "quit"}:
                break

            if cmd == "new":
                thread_id = str(uuid.uuid4())
                print(f"New conversation: {thread_id[:8]}")
                continue

            if cmd == "history":
                show_history(thread_id)
                continue

            if cmd == "threads":
                for tid in list_threads():
                    print(f"  {tid[:8]}{'  <- current' if tid == thread_id else ''}")
                continue

            if cmd.startswith("resume "):
                prefix = cmd.split(maxsplit=1)[1]
                matches = [t for t in list_threads() if t.startswith(prefix)]
                if len(matches) == 1:
                    thread_id = matches[0]
                    show_history(thread_id)
                    # NEW: if this thread was left paused at a SQL review, finish it first
                    pending = resume_pending(thread_id)
                    if pending:
                        print_answer(pending.get("structured_response") or fallback_answer("No answer."))
                else:
                    print(f"{len(matches)} threads match '{prefix}'. Use 'threads' to see IDs.")
                continue

            if cmd == "trace":
                verbose = not verbose
                print(f"Trace {'on' if verbose else 'off'}")
                continue

            print_answer(ask(question, thread_id, verbose=verbose))
    finally:
        memory_conn.close()


if __name__ == "__main__":
    main()
