from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agent.llm import get_llm
from agent.prompts import SYSTEM_PROMPT
from agent.tools import TOOLS, TOOLS_BY_NAME

MAX_STEPS = 10

def run_agent(question: str, max_steps: int = MAX_STEPS, verbose: bool = True) -> str:
    llm = get_llm().bind_tools(TOOLS)
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]
    total_tokens = 0

    for step in range(1, max_steps + 1):
        ai_msg = llm.invoke(messages)
        messages.append(ai_msg)
        total_tokens += (ai_msg.usage_metadata or {}).get("total_tokens", 0)

        # No tool calls means the LLM is done and this is the answer
        if not ai_msg.tool_calls:
            if verbose:
                print(f"[done] {step} LLM calls, {total_tokens} tokens")
            return ai_msg.content

        for call in ai_msg.tool_calls:
            if verbose:
                print(f"[step {step}] {call['name']}({call['args']})")

            tool = TOOLS_BY_NAME.get(call["name"])
            if tool is None:
                # The LLM invented a tool name. Reply with an error, don't crash.
                result = ToolMessage(f"Error: unknown tool '{call['name']}'",
                                     tool_call_id=call["id"])
            else:
                result = tool.invoke(call)

            if verbose:
                print(f"         -> {result.content[:150]}")
            messages.append(result)

    # Hard stop: a confused LLM can't loop forever and burn tokens
    return f"Stopped: no answer after {max_steps} steps."

def main() -> None:
    print("Ask about the music store. Type 'exit' to quit.")
    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        print("\nAnswer:", run_agent(question))

if __name__ == "__main__":
    main()
