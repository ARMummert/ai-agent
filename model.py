from collections.abc import Sequence

import httpx
from langchain_core.messages import AIMessage, BaseMessage
from langchain_ollama import ChatOllama

from exceptions import ModelCommunicationError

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
        client_kwargs={"timeout": DEFAULT_TIMEOUT, "trust_env": False},
    )


def invoke_model(
    llm: ChatOllama,
    messages: Sequence[BaseMessage],
) -> AIMessage:
    try:
        return llm.invoke(messages)

    except (
        ConnectionError,
        httpx.NetworkError,
        httpx.TimeoutException,
        httpx.RemoteProtocolError,
    ) as e:
        raise ModelCommunicationError("Unable to complete communication with Ollama") from e
