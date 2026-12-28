from langchain_core.messages import HumanMessage

from agent.llm import get_llm
from agent.tools import TOOLS, TOOLS_BY_NAME

QUESTION = "What tables are in the database?"

def main() -> None:
    llm = get_llm()

    # 0. Without tools, the LLM can only guess
    print("Without tools:", llm.invoke(QUESTION).content[:200], "\n")

    # 1. Send the tool schemas along with every request
    llm_with_tools = llm.bind_tools(TOOLS)
    messages = [HumanMessage(QUESTION)]

    # 2. The LLM doesn't run anything. It replies with a request to call a tool.
    ai_msg = llm_with_tools.invoke(messages)
    print("Text:      ", repr(ai_msg.content))
    print("Tool calls:", ai_msg.tool_calls)
    messages.append(ai_msg)

    # 3. Your code runs each requested tool. Passing the whole call returns a ToolMessage.
    for call in ai_msg.tool_calls:
        tool_msg = TOOLS_BY_NAME[call["name"]].invoke(call)
        messages.append(tool_msg)

    # 4. The LLM sees the tool result and writes the answer
    final = llm_with_tools.invoke(messages)
    messages.append(final)

    print("\n--- full conversation ---")
    for m in messages:
        m.pretty_print()

if __name__ == "__main__":
    main()
    