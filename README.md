## AI Agent - Axiom

#### *A local-first AI Agent*

A local-first AI Agent built using Python, LangGraph, LangChain, and Ollama. This project is an indenpendent 
engineering project to learn and experiment with LangGraph and LangChain. This agent will be the base agent for 
another project called Oversight ICS – A cognitive reliability and predictive failover agent. 

Axiom is designed around stateful reasoning, validated data contracts, graph-based orchestration, tool integration, 
and local LLM inference. 

Test Driven Development (TDD) was used to build this project. 

### Project Status

In Development

### Objectives

- Local LLM inference
- Stateful agent orchestration
- Validated data contracts
- Graph-based orchestration
- Conditional routing
- Tool integration
- Conversational context
- Test-driven Development

### Technology Stack

- Python 3.14
- LangGraph
- LangChain
- Ollama
- Phi-4-mini
- HTTPX
- Pydantic
- uv
- Pytest
- Ruff

## Installation & Setup

#### Prerequisites

- Git
- Python 3.14
- Ollama
- uv

#### Clone the repository

```bash
git clone https://github.com/ARMummert/ai-agent
```

#### Install uv

```bash
brew install uv
```

#### Install Dependencies

```bash
uv python install 3.14
uv sync
```

#### Install Ollama – Download the latest release from [Ollama](https://ollama.com/download)

Start the Ollama server

```bash
ollama serve
```

#### Verify Ollama is running

```bash
ollama list
```

### Verify Server is Running

```bash
curl http://localhost:11434/api/version
```

#### Verify Ollama is serving Phi-4-mini

```bash
ollama list
```

#### Run the Application

```bash
uv run python main.py
```

#### Downloading Models

```bash
ollama pull phi4-mini
```

### Model Configuration

| Parameter       | Default                |
|-----------------|------------------------|
| Model           | phi4-mini              |
| Base URL        | http://localhost:11434 |
| Temperature     | 0.0                    |
| Network Timeout | 120 seconds            |

### Testing Setup

This project follows Test Driven Development (TDD) principles.

#### Run all tests

```bash
uv run pytest -v
uv run pytest -m integration -v
uv run pytest -m "not integration" -v
```

#### Code Quality

```bash
uv run ruff check .
uv run ruff format .
```
