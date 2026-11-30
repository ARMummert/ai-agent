import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from model import create_model
from tests.helpers import normalize_model_name


@pytest.mark.integration
class TestOllama:
    def test_ollama_server_is_available(self, ollama_client: httpx.Client):
        response = ollama_client.get("/api/version")

        assert response.status_code == 200

        payload = response.json()

        assert isinstance(payload, dict)
        assert "version" in payload
        assert isinstance(payload["version"], str)
        assert payload["version"].strip()

    def test_ollama_model_is_available(self, ollama_client: httpx.Client):

        llm = create_model()
        expected_default_model = normalize_model_name(llm.model)

        response = ollama_client.get("/api/tags")

        assert response.status_code == 200
        payload = response.json()

        assert isinstance(payload, dict)
        assert "models" in payload
        assert isinstance(payload["models"], list)

        installed_models = {normalize_model_name(model["name"]) for model in payload["models"]}

        assert expected_default_model in installed_models, (
            f"Model {expected_default_model} is not installed on the Ollama server."
            f"Available models: {installed_models}"
        )

    def test_model_returns_response(self):

        llm = create_model()

        messages = [HumanMessage(content="Explain what an industrial control system is.")]

        response = llm.invoke(messages)

        assert isinstance(response, AIMessage)
        assert isinstance(response.content, str)
        assert response.content.strip()
