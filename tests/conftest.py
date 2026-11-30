import socket
from collections.abc import Iterator
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from model import create_model

CUSTOM_MODELS = [
    "llama3.2",
    "qwen3:4b",
    "qwen3:8b",
    "llama3.1:8b",
]

CUSTOM_BASE_URLS = [
    "http://127.0.0.1:11434",
    "http://localhost:11435",
    "http://127.0.0.1:8080",
]

CUSTOM_TEMPERATURES = [
    0.0,
    0.2,
    0.5,
    0.7,
    1.0,
]

MODEL_NORMALIZATION_CASES = [
    ("phi4-mini", "phi4-mini:latest"),
    ("phi4-mini:latest", "phi4-mini:latest"),
    ("llama3.2", "llama3.2:latest"),
    ("qwen3:4b", "qwen3:4b"),
    ("llama3.1:8b", "llama3.1:8b"),
]

MODEL_COMMUNICATION_ERRORS = [
    ConnectionError,
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.ReadError,
    httpx.RemoteProtocolError,
]


@pytest.fixture(params=MODEL_NORMALIZATION_CASES)
def model_normalization_case(
    request: pytest.FixtureRequest,
) -> tuple[str, str]:
    return request.param


@pytest.fixture
def expected_default_model() -> str:
    return "phi4-mini"


@pytest.fixture(params=CUSTOM_MODELS)
def model_name(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def expected_default_base_url() -> str:
    return "http://localhost:11434"


@pytest.fixture(params=CUSTOM_BASE_URLS)
def base_url(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def expected_default_temperature() -> float:
    return 0.0


@pytest.fixture(params=CUSTOM_TEMPERATURES)
def temperature(request: pytest.FixtureRequest) -> float:
    return request.param


# This fixture uses the actual server url returned by the production model.
@pytest.fixture
def ollama_client() -> Iterator[httpx.Client]:
    llm = create_model()

    assert llm.base_url is not None
    # Reusable httpx client
    with httpx.Client(base_url=llm.base_url, timeout=5.0, trust_env=False) as client:
        yield client


@pytest.fixture
def expected_default_timeout() -> float:
    return 120.0


@pytest.fixture
def mock_llm() -> Mock:
    return Mock(spec=ChatOllama)


@pytest.fixture
def human_messages() -> list[HumanMessage]:
    return [HumanMessage(content="Explain what a pressure sensor is and how it works.")]


@pytest.fixture(params=MODEL_COMMUNICATION_ERRORS)
def model_communication_error(request: pytest.FixtureRequest) -> Exception:
    return request.param("Simulated model communication error.")


@pytest.fixture
def unavailable_ollama_url() -> Iterator[str]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
        server_socket.bind(("127.0.0.1", 0))

        port = server_socket.getsockname()[1]

        yield f"http://127.0.0.1:{port}"
