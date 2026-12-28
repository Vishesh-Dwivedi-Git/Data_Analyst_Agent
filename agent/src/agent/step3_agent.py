from langchain.agents import create_agent
from langgraph.errors import GraphRecursionError

from agent.llm import get_llm
from agent.prompts import SYSTEM_PROMPT
from agent.tools import TOOLS

agent = create_agent(
    model=get_llm(),
    tools=TOOLS,
    system_prompt=SYSTEM_PROMPT,
)

def ask(question: str, verbose: bool = True) -> str:
    inputs = {"messages": [{"role": "user", "content": question}]}
    config = {"recursion_limit": 20}  # step limit, counted in graph steps
    last_msg = None

    try:
        # "updates" yields only what each node added: {"model": {...}} or {"tools": {...}}
        for update in agent.stream(inputs, config=config, stream_mode="updates"):
            for node, data in update.items():
                if not data:
                    continue
                for msg in data.get("messages", []):
                    if verbose:
                        msg.pretty_print()
                    last_msg = msg
    except GraphRecursionError:
        return "Stopped: step limit reached without an answer."

    return last_msg.content if last_msg else "No answer."

def main() -> None:
    print("Ask about the music store. Type 'exit' to quit, 'graph' to see the agent graph.")
    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if question.lower() == "graph":
            print(agent.get_graph().draw_mermaid())
            continue
        print("\nAnswer:", ask(question))

if __name__ == "__main__":
    main()
