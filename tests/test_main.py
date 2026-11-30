from unittest.mock import Mock

import pytest

import main
from exceptions import ModelCommunicationError


def test_main_handles_model_communication_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    error = ModelCommunicationError("Simulated model communication error.")

    monkeypatch.setattr(main, "invoke_model", Mock(side_effect=error), raising=False)

    exit_code = main.main()

    captured = capsys.readouterr()

    assert exit_code == 1
    assert str(error) in captured.err
