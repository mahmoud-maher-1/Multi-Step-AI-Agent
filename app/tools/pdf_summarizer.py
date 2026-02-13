"""
Text Summarization Tool

Uses the LLM to summarize any text content.
"""

from langchain_core.tools import tool

from app.core.llm import get_llm


@tool
def summarize_text(text: str) -> str:
    """Summarize a block of text using the AI model. Only use this tool when
    the user explicitly asks to summarize content that has already been
    extracted or provided as text."""

    if not text or not text.strip():
        return "Error: No text provided to summarize."

    # Truncate if too long
    max_chars = 12_000
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[... truncated for length ...]"

    llm = get_llm()
    prompt = (
        "You are a research assistant. Summarize the following content.\n\n"
        "FORMAT RULES:\n"
        "- Use a main heading with # for the title\n"
        "- Use ## for section headings (e.g. ## Key Findings, ## Main Topics)\n"
        "- Use bullet points with - for lists\n"
        "- Use **bold** for important terms\n"
        "- Keep it between 300-600 words\n"
        "- Be clear, direct, and well-organized\n\n"
        f"CONTENT:\n{text}"
    )
    response = llm.invoke(prompt)
    return response.content
