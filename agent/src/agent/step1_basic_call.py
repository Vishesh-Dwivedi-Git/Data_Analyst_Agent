from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from agent.llm import get_llm

def demo_invoke(llm) -> None:
    print("\n=== 1. invoke with a string ===")
    reply = llm.invoke("In one sentence, what does a data analyst do?")
    print("content:", reply.content)
    print("type:   ", type(reply).__name__)
    print("tokens: ", reply.usage_metadata)



def demo_conversation(llm) -> None:
    print("\n=== 2. messages and history ===")
    messages = [
        SystemMessage("You are a concise data analyst. Answer in at most 2 sentences."),
        HumanMessage("What is the median of 3, 9, 1, 7, 5?"),
    ]
    reply = llm.invoke(messages)
    print("Q1:", reply.content)

    messages.append(reply)                        # keep the LLM's answer
    messages.append(HumanMessage("And the mean?"))
    reply = llm.invoke(messages)
    print("Q2:", reply.content)


def demo_stream(llm) -> None:
    print("\n=== 3. streaming ===")
    for chunk in llm.stream("Name three SQL aggregate functions, comma separated."):
        print(chunk.content, end="", flush=True)
    print()

def demo_batch(llm) -> None:
    print("\n=== 4. batch ===")
    questions = ["What does GROUP BY do? One sentence.", "What does a JOIN do? One sentence."]
    for q, reply in zip(questions, llm.batch(questions)):
        print(f"{q}\n  -> {reply.content}")

def demo_chain(llm) -> None:
    print("\n=== 5. prompt template + chain ===")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a SQLite expert. Return only the SQL query. No explanation, no markdown."),
        ("human", "Table: {schema}\nQuestion: {question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    sql = chain.invoke({
        "schema": "Invoice(InvoiceId, CustomerId, InvoiceDate, BillingCountry, Total)",
        "question": "Total sales per country, highest first",
    })
    print(sql)


def main() -> None:
    llm = get_llm()
    demo_invoke(llm)
    demo_conversation(llm)
    demo_stream(llm)
    demo_batch(llm)
    demo_chain(llm)


if __name__=="__main__":
    main()

    