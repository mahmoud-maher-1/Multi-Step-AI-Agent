---
title: Multi-Step AI Agent
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# 🤖 Multi-Step AI Agent

A **Plan-and-Execute AI Agent** powered by LangChain with a RAG knowledge base.

## Features

- **PDF Summarization** — Extract and summarize PDF documents
- **Web Search** — Search the web using DuckDuckGo
- **RAG Knowledge Base** — Ingest documents and ask questions (ChromaDB + sentence-transformers)
- **Email Reports** — Generate styled PDF reports and email them
- **SQL & CSV** — Query SQLite databases and read CSV files
- **Multi-Step Planning** — Automatically chains tools for complex tasks

## Usage

**Chat with the agent naturally:**
```
"Summarize research_paper.pdf"
"Search for latest AI news"
"Store this paper in the knowledge base"
"What does the paper say about machine learning?"
"Email the summary to bob@test.com"
```

## Running Locally

```bash
# CLI mode
python main.py

# FastAPI server
python server.py

# Gradio UI
python gradio_app.py
```

## Environment Variables

Set these as secrets in HuggingFace Spaces:

| Variable | Required | Description |
|---|---|---|
| `LLM_PROVIDER` | Yes | `groq`, `openai`, or `ollama` |
| `GROQ_API_KEY` | If using Groq | Your Groq API key |
| `OPENAI_API_KEY` | If using OpenAI | Your OpenAI API key |
| `AGENT_EMAIL` | For email tool | Gmail address for sending emails |
| `AGENT_EMAIL_PASSWORD` | For email tool | Gmail app password |
