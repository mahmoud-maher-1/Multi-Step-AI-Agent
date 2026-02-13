"""
Knowledge Base (RAG) — ingest documents and answer questions from stored context.

Uses ChromaDB for persistent vector storage and sentence-transformers for
local embeddings. No external API keys required for the vector layer.
"""

import os
from datetime import datetime

import chromadb
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.core.embeddings import get_embeddings
from app.core.llm import get_llm
from app.tools.pdf.reader import read_pdf_text


# ── ChromaDB client (lazy singleton) ────────────────────────────

_chroma_client = None
_collection = None


def _get_collection():
    """Return the ChromaDB collection, creating it if needed."""
    global _chroma_client, _collection

    if _collection is not None:
        return _collection

    # Ensure the storage directory exists
    os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)

    _chroma_client = chromadb.PersistentClient(
        path=settings.CHROMA_PERSIST_DIR,
    )
    _collection = _chroma_client.get_or_create_collection(
        name="knowledge_base",
        metadata={"hnsw:space": "cosine"},
    )
    return _collection


# ── Text chunking ───────────────────────────────────────────────

def _chunk_text(text: str, source: str) -> tuple[list[str], list[dict], list[str]]:
    """Split text into overlapping chunks with metadata.

    Returns (chunks, metadatas, ids) ready for ChromaDB insertion.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.RAG_CHUNK_SIZE,
        chunk_overlap=settings.RAG_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_text(text)
    timestamp = datetime.now().isoformat()

    metadatas = []
    ids = []
    for i, chunk in enumerate(chunks):
        chunk_id = f"{source}::chunk_{i}"
        metadatas.append({
            "source": source,
            "chunk_index": i,
            "total_chunks": len(chunks),
            "ingested_at": timestamp,
        })
        ids.append(chunk_id)

    return chunks, metadatas, ids


# ── Tool definitions ────────────────────────────────────────────

@tool
def store_document(file_path: str) -> str:
    """Ingest a PDF document into the knowledge base for later Q&A.
    Only use this tool when the user explicitly asks to store, save, ingest,
    or add a document to the knowledge base."""

    # 1. Extract text
    text = read_pdf_text(file_path, max_chars=3_000_000, include_page_markers=False)
    if text.startswith("Error:"):
        return text

    # 2. Check if already stored
    collection = _get_collection()
    filename = os.path.basename(file_path)

    existing = collection.get(where={"source": filename})
    if existing and existing["ids"]:
        # Remove old version before re-ingesting
        collection.delete(ids=existing["ids"])

    # 3. Chunk the text
    chunks, metadatas, ids = _chunk_text(text, source=filename)

    if not chunks:
        return "Could not extract any text chunks from the document."

    # 4. Embed and store
    embeddings = get_embeddings()
    vectors = embeddings.embed_documents(chunks)

    collection.add(
        documents=chunks,
        embeddings=vectors,
        metadatas=metadatas,
        ids=ids,
    )

    return (
        f"Successfully stored '{filename}' in the knowledge base. "
        f"{len(chunks)} chunks indexed. You can now ask questions about it."
    )


@tool
def query_knowledge(question: str) -> str:
    """Ask a question and get an answer based on documents stored in the
    knowledge base. Only use this tool when the user asks a question that
    should be answered from previously stored/ingested documents."""

    collection = _get_collection()

    # Check if the knowledge base has any documents
    if collection.count() == 0:
        return (
            "The knowledge base is empty. Please store a document first "
            "using the store_document tool."
        )

    # 1. Rewrite vague/follow-up questions into standalone queries
    #    e.g. "what are the key findings in it?" -> "what are the key findings
    #    in the neurodiversity ADHD research paper?"
    search_query = _expand_query(question, collection)

    # 2. Embed the expanded query
    embeddings = get_embeddings()
    query_vector = embeddings.embed_query(search_query)

    # 3. Retrieve top-K relevant chunks
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(settings.RAG_TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    if not results["documents"] or not results["documents"][0]:
        return "No relevant information found in the knowledge base."

    # 4. Build context from retrieved chunks
    context_parts = []
    sources = set()
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        source = meta.get("source", "unknown")
        sources.add(source)
        context_parts.append(f"[From: {source}]\n{doc}")

    context = "\n\n---\n\n".join(context_parts)
    source_list = ", ".join(sorted(sources))

    # 5. Ask the LLM with retrieved context
    llm = get_llm()
    prompt = (
        "Answer the following question using ONLY the context provided below. "
        "If the context doesn't contain enough information to answer, say so.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "RULES:\n"
        "- Base your answer strictly on the provided context\n"
        "- Be specific and cite details from the text\n"
        "- If the context is insufficient, say 'The stored documents don't "
        "contain enough information to answer this fully.'\n"
        "- Use bullet points for clarity when appropriate\n\n"
        f"Sources: {source_list}\n\n"
        "Answer:"
    )

    response = llm.invoke(prompt)
    return response.content


def _expand_query(question: str, collection) -> str:
    """Rewrite vague follow-up questions into standalone search queries.

    If the question contains pronouns like 'it', 'this', 'the paper' without
    specifics, we use the LLM to expand it using the names of stored documents
    as context. This dramatically improves retrieval for follow-up questions.
    """
    # Quick check: if the question already seems specific enough, skip rewriting
    vague_indicators = ["it", "this", "that", "the paper", "the document",
                        "the book", "the article", "the study", "the report"]
    question_lower = question.lower()
    is_vague = any(f" {word}" in f" {question_lower} " for word in vague_indicators)

    if not is_vague:
        return question

    # Get document names for context
    all_meta = collection.get(include=["metadatas"])
    doc_names = sorted({m.get("source", "") for m in all_meta["metadatas"]})

    if not doc_names:
        return question

    doc_list = ", ".join(doc_names)

    llm = get_llm()
    rewrite_prompt = (
        "Rewrite the following question into a standalone, specific search query. "
        "Replace vague references (it, this, the paper, etc.) with specific terms.\n\n"
        f"Documents in the knowledge base: {doc_list}\n"
        f"Original question: {question}\n\n"
        "Reply with ONLY the rewritten question, nothing else."
    )

    response = llm.invoke(rewrite_prompt)
    rewritten = response.content.strip().strip('"').strip("'")

    # Sanity check: if the LLM returned something too short or weird, use original
    if len(rewritten) < 5:
        return question

    return rewritten


@tool
def list_documents() -> str:
    """List all documents currently stored in the knowledge base.
    Only use this tool when the user asks what documents are stored,
    what's in the knowledge base, or wants to see ingested files."""

    collection = _get_collection()

    if collection.count() == 0:
        return "The knowledge base is empty. No documents have been stored yet."

    # Get all metadata to extract unique sources
    all_data = collection.get(include=["metadatas"])

    # Group by source document
    doc_info: dict[str, dict] = {}
    for meta in all_data["metadatas"]:
        source = meta.get("source", "unknown")
        if source not in doc_info:
            doc_info[source] = {
                "chunks": 0,
                "ingested_at": meta.get("ingested_at", "unknown"),
            }
        doc_info[source]["chunks"] += 1

    # Format the list
    lines = [f"Knowledge Base — {len(doc_info)} document(s) stored:\n"]
    for i, (name, info) in enumerate(doc_info.items(), 1):
        lines.append(
            f"{i}. {name} — {info['chunks']} chunks "
            f"(ingested: {info['ingested_at'][:10]})"
        )

    return "\n".join(lines)
