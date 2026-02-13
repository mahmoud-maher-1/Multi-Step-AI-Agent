"""
Multi-Step AI Agent — Gradio Chat UI
=====================================
Entry point for HuggingFace Spaces deployment.
Run with:  python gradio_app.py
"""

import gradio as gr
from app.agent.agent import create_agent, get_memory_manager


# ── Initialize agent ────────────────────────────────────────────

print("Initializing agent...")
agent = create_agent()
memory = get_memory_manager()
print("Agent ready!")


# ── Chat handler ────────────────────────────────────────────────

def respond(message: str, history: list[dict]) -> str:
    """Handle a chat message and return the agent's response."""
    if not message.strip():
        return ""

    # Slash commands
    if message.strip().lower() == "/clear":
        memory.clear()
        return "Memory cleared."

    try:
        reply = agent.chat(message)
    except Exception as e:
        reply = f"Error: {e}"

    return reply


# ── File upload handler ─────────────────────────────────────────

def upload_pdf(file_path: str) -> str:
    """Upload a PDF to the knowledge base."""
    if file_path is None:
        return "No file uploaded."

    if not file_path.lower().endswith(".pdf"):
        return "Only PDF files are supported."

    from app.tools.knowledge_base import store_document
    result = store_document.invoke({"file_path": file_path})
    return result


# ── Build Gradio UI ─────────────────────────────────────────────

with gr.Blocks(
    title="Multi-Step AI Agent",
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
    ),
    css="""
        .gradio-container { max-width: 900px !important; }
        footer { display: none !important; }
    """,
) as demo:

    gr.Markdown(
        """
        # 🤖 Multi-Step AI Agent
        **Plan-and-Execute Architecture** · PDF · SQL · CSV · Web Search · Email · RAG Knowledge Base

        Ask me to summarize PDFs, search the web, query databases, email reports, or answer questions
        from stored documents. Upload a PDF below to add it to the knowledge base.
        """
    )

    with gr.Row():
        with gr.Column(scale=4):
            chatbot = gr.ChatInterface(
                fn=respond,
                type="messages",
                examples=[
                    "What can you do?",
                    "Search for latest AI news",
                    "What documents are in the knowledge base?",
                ],
                chatbot=gr.Chatbot(height=500, type="messages"),
            )

        with gr.Column(scale=1):
            gr.Markdown("### 📄 Knowledge Base")
            upload = gr.File(
                label="Upload PDF",
                file_types=[".pdf"],
                type="filepath",
            )
            upload_status = gr.Textbox(
                label="Status",
                interactive=False,
                lines=3,
            )
            upload_btn = gr.Button("Store in Knowledge Base", variant="primary")
            upload_btn.click(
                fn=upload_pdf,
                inputs=upload,
                outputs=upload_status,
            )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
