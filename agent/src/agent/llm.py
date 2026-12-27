#calls the API with the model client 
from langchain_openai import ChatOpenAI


from agent.config import API_KEY,BASE_URL,MODEL

def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=temperature,
        timeout=60,
    )
