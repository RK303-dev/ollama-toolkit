# Ollama Toolkit

A menu-driven Python program that runs local AI features using Ollama and gemma3:4b.

## Features
- Streaming chatbot with memory
- Batch questions
- File summarizer
- Structured JSON analysis
- Image description
- Document Q&A (RAG)
- Language translator

## Setup
1. Install [Ollama](https://ollama.com) and run `ollama pull gemma3:4b`
2. `pip install ollama`
3. For document Q&A: `ollama pull nomic-embed-text`
4. Run `python ollama_toolkit.py`