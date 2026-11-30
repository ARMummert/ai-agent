from langchain_ollama import ChatOllama

DEFAULT_MODEL = "phi4-mini"
DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 120


def create_model(
    model_name: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ChatOllama:
    return ChatOllama(
        model=model_name,
        base_url=base_url,
        temperature=temperature,
        client_kwargs={"timeout": DEFAULT_TIMEOUT},
    )
