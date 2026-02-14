---
title: Multi-Step AI Agent
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Multi-Step AI Agent

[**Try the Live Demo**](https://huggingface.co/spaces/TheMasterTM/Multi-Step-AI-Agent)

Welcome to the **Multi-Step AI Agent**! This project features a powerful **Plan-and-Execute Agent** capable of breaking down complex tasks into manageable steps. Powered by LangChain and equipped with a RAG (Retrieval-Augmented Generation) knowledge base, it's designed to be your smart assistant for research, analysis, and automation.

### Key Features

*   **📚 RAG Knowledge Base**: Upload PDF documents, summarize them, and ask questions based on their content.
*   **🌐 Web Search**: Access real-time information using DuckDuckGo search.
*   **📧 Email Reports**: Generate professional PDF reports and email them directly.
*   **📊 Data Analysis**: Query SQL databases and analyze CSV files effortlessly.
*   **🧠 Smart Planning**: Automatically chains tools together to solve complex, multi-step problems.

---

## How to Run Locally

Get the agent up and running on your own machine in just a few steps!

### Prerequisites
*   Python 3.8 or higher installed.
*   API Keys for the LLM provider you choose (e.g., OpenAI, Groq).

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/multi-step-ai-agent.git
    cd multi-step-ai-agent
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up environment variables:**
    *   Copy the example environment file:
        ```bash
        cp .env.example .env
        ```
    *   Open `.env` and fill in your API keys (e.g., `OPENAI_API_KEY`, `GROQ_API_KEY`).

### Usage

You can run the agent in different modes depending on your needs:

*   **Interactive Chat UI (Gradio):**
    Great for easy interaction and testing.
    ```bash
    python gradio_app.py
    ```
    *Access the UI at `http://localhost:7860`*

*   **API Server (FastAPI):**
    If you want to integrate the agent into another application.
    ```bash
    python server.py
    ```
    *API documentation available at `http://localhost:7860/docs`*

*   **Command Line Interface (CLI):**
    For quick tests directly in your terminal.
    ```bash
    python main.py
    ```

---

## How to Run on Hugging Face Spaces

Deploying your own version of the agent to the cloud is super easy!

1.  **Create a New Space:**
    *   Go to [huggingface.co/spaces](https://huggingface.co/spaces) and click **Create new Space**.
    *   Select **Docker** as the Space SDK.

2.  **Upload the Code:**
    *   Push this repository's code to your new Space.

3.  **Configure Secrets:**
    *   Go to your Space's **Settings** tab.
    *   Scroll down to **Variables and secrets**.
    *   Add the following secrets (values from your `.env` file):

    | Secret Name | Description |
    | :--- | :--- |
    | `LLM_PROVIDER` | `openai`, `groq`, or `ollama` |
    | `OPENAI_API_KEY` | Your OpenAI API Key (if using OpenAI) |
    | `GROQ_API_KEY` | Your Groq API Key (if using Groq) |
    | `AGENT_EMAIL` | Gmail address for sending emails |
    | `AGENT_EMAIL_PASSWORD` | App Password for the Gmail account |

4.  **Enjoy!**
    *   Your Space will build and launch automatically. Once ready, you can chat with your agent globally! 🌍

---

## 🐳 Run with Docker (Optional)

Prefer using Docker? That's fine!

1.  **Build the image:**
    ```bash
    docker build -t multi-step-agent .
    ```

2.  **Run the container:**
    ```bash
    docker run -p 7860:7860 --env-file .env multi-step-agent
    ```
    *Access the app at `http://localhost:7860`*

    > **Note for Ollama Users:** If you are using **Ollama**, make sure it is running on your machine. You may need to set the `OLLAMA_BASE_URL` in your `.env` to `http://host.docker.internal:11434` so the container can access it.
