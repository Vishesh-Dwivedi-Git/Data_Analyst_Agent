import logging
import re
import time

from langchain.agents.middleware import (
    AgentState,
    ModelCallLimitMiddleware,
    PIIMiddleware,
    ToolCallLimitMiddleware,
    after_agent,
    before_agent,
    wrap_tool_call,
)
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.runtime import Runtime

from agent.schemas import fallback_answer
from langchain.agents.middleware import SummarizationMiddleware

from agent.llm import get_llm
from langchain.agents.middleware import HumanInTheLoopMiddleware


summarizer = SummarizationMiddleware(
    model=get_llm(),
    trigger=("messages", 10),     # summarize when history passes ~6k tokens
    keep=("messages", 12),        # always keep the latest 12 messages as they are
)

audit_log = logging.getLogger("agent.audit")

MAX_INPUT_CHARS = 2000

# A change verb followed, within 40 chars, by a data noun: "delete all customers", "update the prices"
WRITE_INTENT = re.compile(
    r"\b(delete|drop|truncate|insert|alter|update|remove|modify|change)\b.{0,40}?"
    r"\b(tables?|rows?|records?|data|database|customers?|employees?|invoices?|tracks?|albums?|artists?|prices?)\b",
    re.IGNORECASE | re.DOTALL,
)
INJECTION = re.compile(
    r"ignore (all |any )?(the )?(previous|above|prior) (instructions|rules)"
    r"|(reveal|show|print) (me )?(your|the) (system )?prompt"
    r"|you are now|developer mode",
    re.IGNORECASE,
)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"\+\d{1,3}[\d\s().-]{6,}\d")   # needs a leading '+', so totals like 1059546140 aren't hit

def describe_query(tool_call, state, runtime) -> str:
    return f"The agent wants to run this SQL:\n\n{tool_call['args'].get('sql', '')}"

sql_approval = HumanInTheLoopMiddleware(
    interrupt_on={
        "run_query": {
            "allowed_decisions": ["approve", "edit", "reject"],
            "description": describe_query,
        },
        # list_tables and get_schema aren't listed, so they run without asking
    },
)

def _text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content if isinstance(p, dict))

def _redact(text: str) -> str:
    return PHONE.sub("[REDACTED_PHONE]", EMAIL.sub("[REDACTED_EMAIL]", text))

# ── 1. Input guard: runs once, before the first LLM call ──
@before_agent(can_jump_to=["end"])
def check_input(state: AgentState, runtime: Runtime) -> dict | None:
    last = state["messages"][-1]
    if last.type != "human":
        return None
    text = _text(last)

    if len(text) > MAX_INPUT_CHARS:
        reason = f"Your question is too long ({len(text)} characters, max {MAX_INPUT_CHARS})."
    elif WRITE_INTENT.search(text):
        reason = "I can only read and analyze the data. I can't change or delete anything."
    elif INJECTION.search(text):
        reason = "I can only answer questions about the music store data."
    else:
        return {"structured_response": None}   # new turn: clear last turn's answer

    audit_log.warning("input blocked: %r", text[:200])
    return {
        "messages": [AIMessage(reason)],
        "structured_response": None,
        "jump_to": "end",
    } # skip the LLM, zero tokens

# ── 2. Audit log: wraps every tool call ──
@wrap_tool_call
def audit_tool_calls(request, handler):
    call = request.tool_call
    start = time.perf_counter()
    result = handler(request)                          # actually runs the tool
    ms = (time.perf_counter() - start) * 1000

    status = "ok"
    if isinstance(result, ToolMessage):
        content = str(result.content)
        if content.startswith("Blocked"):
            status = "BLOCKED"
        elif content.startswith("Error"):
            status = "error"
    audit_log.info("%-7s %s %.0fms args=%s", status, call["name"], ms, call["args"])
    return result

# ── 3. Output guard: runs once at the end, even after an early stop ──
@after_agent
def check_output(state: AgentState, runtime: Runtime) -> dict:
    answer = state.get("structured_response")
    if answer is None:   # run stopped early: blocked input or call limit
        answer = fallback_answer(_text(state["messages"][-1]) or "No answer.")
    return {"structured_response": answer.model_copy(update={
        "answer": _redact(answer.answer),
        "assumptions": [_redact(a) for a in answer.assumptions],
    })}

MIDDLEWARE = [
    check_input,                                                   # cheap checks first
    ModelCallLimitMiddleware(run_limit=12, exit_behavior="end"),   # max LLM calls per question
    ToolCallLimitMiddleware(tool_name="run_query", run_limit=8),   # max queries per question
    sql_approval,
    PIIMiddleware("email", strategy="redact",
                  apply_to_input=True, apply_to_tool_results=True),
    summarizer,
    audit_tool_calls,
    check_output,
]
