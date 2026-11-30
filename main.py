from langchain_core.messages import HumanMessage, SystemMessage

from model import create_model


def main() -> None:
    llm = create_model()

    messages = [
        SystemMessage(
            content=(
                "You are Jax, a technical diagnostic assistant. "
                "Provide concise, factual engineering explanations. "
                "Do not fabricate system measurements or service states. "
                "Acknowledge when information is unavailable."
                "Provide references in the form of URLs that are current within the last 2 years."
            )
        ),
        HumanMessage(content="What could cause a pressure sensor to fail?"),
    ]

    response = llm.invoke(messages)

    print(response.content)


if __name__ == "__main__":
    main()
