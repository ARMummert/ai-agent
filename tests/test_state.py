import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from state import AgentState


class TestAgentState:
    """
    Pydantic Inheritance, Default State Initialization, State Independence, Validation, Runtime
    Validation Message History Preservation, Updating Existing Messages, State Serialization
    """

    def test_agent_state_is_pydantic_model(self):

        assert issubclass(AgentState, BaseModel)

    def test_agent_state_initializes_empty_messages(self):

        state = AgentState(messages=[])

        assert state.messages == []

    def test_agent_state_instances_are_independent(self):

        state1 = AgentState(messages=[])
        state2 = AgentState(messages=[])

        state1.messages.append(HumanMessage(content="Test Message"))

        assert len(state1.messages) == 1
        assert len(state2.messages) == 0

        assert state1.messages != state2.messages

    def test_agent_state_accepts_human_messages(self, initial_agent_state: AgentState):

        assert len(initial_agent_state.messages) == 1

        assert isinstance(initial_agent_state.messages[0], HumanMessage)

        assert initial_agent_state.messages[0].content == (
            "Explain what a water hammer is in regards to industrial control systems."
        )

    def test_agent_state_raises_validation_error_for_invalid_messages(self, invalid_agent_messages):

        with pytest.raises(ValidationError):
            AgentState(messages=invalid_agent_messages)

    def test_agent_state_preserves_message_history(
        self,
        initial_agent_state: AgentState,
        agent_response: AIMessage,
        state_test_graph,
    ):

        original_message = initial_agent_state.messages[0]

        result = state_test_graph.invoke(initial_agent_state)

        assert len(result["messages"]) == 2

        assert result["messages"][1] == agent_response
        assert result["messages"][0] == original_message

    def test_agent_state_updates_existing_message(
        self,
        initial_agent_state: AgentState,
        agent_response: AIMessage,
        state_test_graph,
    ):

        original_message = initial_agent_state.messages[0]

        assert agent_response.id is not None

        initial_agent_state.messages.append(
            AIMessage(
                content="Original Response.",
                id=agent_response.id,
            )
        )

        result = state_test_graph.invoke(initial_agent_state)

        assert len(result["messages"]) == 2
        assert result["messages"][0] == original_message
        assert result["messages"][1] == agent_response

    def test_agent_state_serializes_to_dictionary(
        self,
        initial_agent_state: AgentState,
    ):

        result = initial_agent_state.model_dump()

        assert isinstance(result, dict)
        assert "messages" in result

        assert result["messages"][0]["content"] == (initial_agent_state.messages[0].content)

    def test_agent_state_json_round_trip(
        self,
        initial_agent_state: AgentState,
    ):

        serialized_state = initial_agent_state.model_dump_json()

        restored_state = AgentState.model_validate_json(serialized_state)

        assert restored_state == initial_agent_state

        assert isinstance(
            restored_state.messages[0],
            HumanMessage,
        )
