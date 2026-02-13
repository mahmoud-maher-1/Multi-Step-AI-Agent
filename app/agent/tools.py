"""
Tool Registry — central mapping of tool names to their functions.

All tool imports and registrations live here so that the planner,
executor, and agent can reference them from a single source.
"""

from app.tools.pdf_summarizer import summarize_text
from app.tools.data_extractor import extract_pdf_text, query_sqlite, read_csv
from app.tools.web_search import search_google, scrape_url
from app.tools.email_report import generate_and_email_report, summarize_pdf_and_email
from app.tools.knowledge_base import store_document, query_knowledge, list_documents


# ── Tool registry (name -> function) ─────────────────────────────

TOOL_MAP = {
    "extract_pdf_text": extract_pdf_text,
    "summarize_text": summarize_text,
    "query_sqlite": query_sqlite,
    "read_csv": read_csv,
    "search_google": search_google,
    "scrape_url": scrape_url,
    "generate_and_email_report": generate_and_email_report,
    "summarize_pdf_and_email": summarize_pdf_and_email,
    "store_document": store_document,
    "query_knowledge": query_knowledge,
    "list_documents": list_documents,
}

TOOL_DESCRIPTIONS = """
Available tools:
1. extract_pdf_text(file_path) - Extract raw text from a PDF file. Returns unformatted text only.
2. summarize_text(text) - Summarize a block of text using AI. Always use this after extracting text if the user wants a summary.
3. query_sqlite(db_path, sql_query) - Run a SQL query on a SQLite database file.
4. read_csv(file_path) - Read a CSV file and return its contents.
5. search_google(query) - Search the web for information. Returns titles, snippets, and URLs.
6. scrape_url(url) - Visit a website URL and extract its full text content.
7. generate_and_email_report(content, recipient_email) - Convert text into a styled PDF and email it. WARNING: This does NOT summarize — it uses the text exactly as given. If you need to summarize first, call summarize_text before this.
8. summarize_pdf_and_email(pdf_file_path, recipient_email) - All-in-one: extract PDF text, summarize it, generate a styled PDF report, and email it. ALWAYS use this when the user wants to summarize a PDF and email it.
9. store_document(file_path) - Ingest a PDF into the knowledge base for later Q&A. Chunks the text and stores it in a vector database. Use when the user says to store, save, ingest, or add a document.
10. query_knowledge(question) - Ask a question and get an answer based on documents stored in the knowledge base. Uses semantic search to find relevant chunks and generates an answer grounded in the stored content.
11. list_documents() - List all documents currently stored in the knowledge base, showing file names, chunk counts, and ingestion dates.
""".strip()
