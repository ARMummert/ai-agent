### AI Agent - Axiom

### *A local-first AI Agent*

A local-first AI Agent built using Python, LangGraph, LangChain, and Ollama. This project is an indenpendent 
engineering project to learn and experiment with LangGraph and LangChain. This agent will be the base agent for 
another project called Oversight ICS – A cognitive reliability and predictive failover agent. 

Axiom is designed around stateful reasoning, validated data contracts, graph-based orchestration, tool integration, 
and local LLM inference. 

Test Driven Development (TDD) was used to build this project. 

## Project Status

In Development

## Objectives

- Local LLM inference
- Stateful agent orchestration
- Tool calling
- Conditional routing
- Conversational context
- Automated testing

## Technology Stack

- Python 3.12
- LangGraph
- LangChain
- Ollama
- uv
- Pytest
- Ruff

## Installation & Setup

1. Clone the repository

## Running the Ollama Server

```bash
ollama serve 
```

## Downloading Models

```bash

ollama pull phi4-mini

```

## Verify HTTP API

```bash
curl -s http://localhost:11434/api/tags | python3 -m json.tool
```

## Testing Setup

1. Run Tests

```bash

uv run pytest -v

uv run pytest -m integration -v

uv run pytest -m "not integration" -v

uv run pytest --markers

uv run pytest --collect-only
```