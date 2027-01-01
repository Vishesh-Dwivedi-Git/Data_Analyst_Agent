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

#from langgraph.checkpoint.memory import InMemorySaver 

from langgraph.checkpoint.sqlite import SqliteSaver
from agent.config import MEMORY_DB_PATH,ROOT
from langchain.agents.structured_output import ToolStrategy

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

def run(question: str, thread_id: str) -> dict:
    """Full state of the thread: all messages + latest structured_response."""
    inputs = {"messages": [{"role": "user", "content": question}]}
    return agent.invoke(inputs, config=make_config(thread_id))

def ask(question: str, thread_id: str, verbose: bool = False) -> AnalystAnswer:
    try:
        result = run(question, thread_id)
    except GraphRecursionError:
        return fallback_answer("Stopped: step limit reached without an answer.")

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
