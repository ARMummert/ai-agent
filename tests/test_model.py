from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama

from exceptions import ModelCommunicationError
from model import create_model, invoke_model


class TestModel:
    def test_create_model_returns_chat_ollama(self):

        llm = create_model()

        assert isinstance(llm, ChatOllama)

    def test_create_model_uses_default_model(self, expected_default_model: str):

        llm = create_model()

        assert llm.model == expected_default_model

    def test_create_model_uses_custom_model(self, model_name: str):

        llm = create_model(model_name=model_name)

        assert llm.model == model_name

    def test_create_model_uses_default_base_url(self, expected_default_base_url: str):

        llm = create_model()

        assert llm.base_url == expected_default_base_url

    def test_create_model_uses_custom_base_url(self, base_url: str):

        llm = create_model(base_url=base_url)

        assert llm.base_url == base_url

    def test_create_model_accepts_custom_configuration(
        self,
        model_name: str,
        base_url: str,
    ):

        llm = create_model(
            model_name=model_name,
            base_url=base_url,
        )

        assert llm.model == model_name
        assert llm.base_url == base_url

    def test_create_model_uses_default_temperature(
        self,
        expected_default_temperature: float,
    ):

        llm = create_model()

        assert llm.temperature == expected_default_temperature

    def test_create_model_accepts_custom_temperature(
        self,
        temperature: float,
    ):

        llm = create_model(temperature=temperature)

        assert llm.temperature == temperature

    def test_create_model_uses_default_timeout(
        self,
        expected_default_timeout: float,
    ):

        llm = create_model()

        assert llm.client_kwargs is not None

        assert llm.client_kwargs["timeout"] == expected_default_timeout

    def test_invoke_model_returns_response(
        self,
        mock_llm: Mock,
        human_messages: list[HumanMessage],
    ):
        expected_response = AIMessage(
            content="A Pressure Sensor is a device that measures the pressure of an object."
        )

        mock_llm.invoke.return_value = expected_response

        response = invoke_model(llm=mock_llm, messages=human_messages)

        assert response == expected_response

        mock_llm.invoke.assert_called_once_with(human_messages)

    def test_invoke_model_handles_communication_failures(
        self,
        mock_llm: Mock,
        human_messages: list[HumanMessage],
        model_communication_error: Exception,
    ):

        mock_llm.invoke.side_effect = model_communication_error

        with pytest.raises(ModelCommunicationError) as exc_info:
            invoke_model(llm=mock_llm, messages=human_messages)

        assert exc_info.value.__cause__ == model_communication_error

        mock_llm.invoke.assert_called_once_with(human_messages)

    def test_invoke_model_does_not_suppress_unexpected_errors(
        self, mock_llm: Mock, human_messages: list[HumanMessage]
    ):
        mock_llm.invoke.side_effect = ValueError("Unexpected error")

        with pytest.raises(ValueError, match="Unexpected error"):
            invoke_model(llm=mock_llm, messages=human_messages)
