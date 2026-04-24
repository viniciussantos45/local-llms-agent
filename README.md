# local-llms-agent

A Python CLI agent that intelligently routes user queries to local Large Language Models (LLMs) running via [Ollama](https://ollama.com/).

## Objective

The goal of this project is to provide a smart conversational interface that selects the most appropriate local model for each query — using a fast model (`llama3.2:3b`) for simple questions and a reasoning-focused model (`qwen3.5:2b`) for complex problems. When the query requires up-to-date information, the agent automatically performs a web search via DuckDuckGo before answering.

## How it works

1. The user types a question in the terminal.
2. A **classifier** analyzes the query and decides: simple answer, deep reasoning, or web search needed.
3. The appropriate **pipeline** is triggered, calling the selected local model through Ollama.
4. The response is formatted and displayed.

## Tech Stack

- Python 3.13
- [LangChain](https://www.langchain.com/) (langchain-ollama, langchain-community, langchain-core)
- [Ollama](https://ollama.com/) — runs models locally
- DuckDuckGo Search — for real-time web queries

## Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Make sure Ollama is running with the required models
ollama pull llama3.2:3b
ollama pull qwen3.5:2b  # or your configured reasoning model

# Run the agent
python main.py
```
