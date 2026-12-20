# Researcher–Writer–Reviewer Workflow using LangGraph

## Aim
To build a Researcher–Writer–Reviewer workflow using LangGraph and Ollama.

## Project Overview
This project implements a sequential AI workflow consisting of three nodes:

1. **Researcher:** Collects relevant information and evidence on the given topic.
2. **Writer:** Generates a draft using the research findings.
3. **Reviewer:** Evaluates the generated draft and provides feedback.

LangGraph manages the shared state and transitions between the nodes.

## Technologies Used
- Python
- LangGraph
- Ollama
- Llama 3.2
- Pytest
- Mermaid

## Project Structure
```text
langgraph_rwr/
├── workflow.py
├── requirements.txt
├── workflow_diagram.mmd
└── tests/
    └── test_workflow.py
```

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Install and run Ollama, then download the model:

```bash
ollama pull llama3.2
```

## Execution

```bash
python workflow.py "Role of AI in Indian agriculture"
```

## Run Tests

```bash
pytest -v
```

## Workflow Architecture

START → Researcher → Writer → Reviewer → END

## Conclusion
The project demonstrates how LangGraph can coordinate multiple AI agents through a shared state, enabling a structured and modular AI workflow.
