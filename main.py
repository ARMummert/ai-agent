import sys

from langchain_core.messages import HumanMessage, SystemMessage

from exceptions import ModelCommunicationError
from model import create_model, invoke_model


def main() -> int:
    llm = create_model()

    messages = [
        SystemMessage(
            content=(
                "You are Sentinel, a technical diagnostic assistant. "
                "Provide concise, factual engineering explanations. "
                "Do not fabricate system measurements or service states. "
                "Acknowledge when information is unavailable."
            )
        ),
        HumanMessage(content="What could cause a pressure sensor to fail?"),
    ]

    try:
        response = invoke_model(
            llm=llm,
            messages=messages,
        )

    except ModelCommunicationError as exc:
        print(f"Sentinel error: {exc}", file=sys.stderr)
        return 1

    print(response.content)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
