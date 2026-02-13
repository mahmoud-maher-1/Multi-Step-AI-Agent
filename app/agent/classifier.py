"""
Classifier — determines if a user message is casual chat or a task.
"""

from app.core.llm import get_llm


# Keywords that signal a potential tool-use request
_TASK_KEYWORDS = [
    # File operations
    ".pdf", ".csv", ".db", ".sqlite",
    # Actions
    "summarize", "summarise", "extract", "search", "google", "query",
    "email", "send", "scrape", "read", "open", "analyse", "analyze",
    "look up", "lookup", "find", "report",
    # Web
    "http://", "https://", "www.", "website", "url", "web", "browse",
    # Follow-up references
    "email that", "send that", "send it", "mail it", "mail that",
    # Knowledge base / RAG
    "knowledge base", "knowledge", "stored document", "store document",
    "ingest", "stored", "vector",
]


def _keyword_prefilter(message: str) -> str | None:
    """Fast keyword check before calling the LLM classifier.

    Returns:
        'chat' if definitely chat (no task keywords found)
        None if uncertain (proceed to LLM classifier)
    """
    lower = message.lower()
    for kw in _TASK_KEYWORDS:
        if kw in lower:
            return None  # might be a task, let LLM decide
    return "chat"  # no task keywords at all, skip LLM


def classify_intent(user_message: str, chat_history: str, has_previous_results: bool = False) -> str:
    """Return 'chat' or 'task' based on the user's message."""

    # Fast path: if no task keywords at all, it's definitely chat
    prefilter = _keyword_prefilter(user_message)
    if prefilter == "chat" and not has_previous_results:
        return "chat"

    llm = get_llm()

    follow_up_note = ""
    if has_previous_results:
        follow_up_note = (
            "\nIMPORTANT: The agent previously ran tools and has results stored. "
            "If the user refers to previous results (e.g. 'email that', 'send it', "
            "'send both', 'email the summary', 'send that to me'), classify as 'task'.\n"
        )

    prompt = f"""Classify the user message as "chat" or "task". Reply with ONLY one word.

- "chat" = conversation, greetings, questions, opinions, thanks, asking about capabilities.
- "task" = the user wants you to DO something: use a file, database, website, search, or email.
{follow_up_note}
Examples:
"hello" -> chat
"what is AI?" -> chat
"thanks!" -> chat
"tell me a joke" -> chat
"what do you think about PDFs?" -> chat
"how does email work?" -> chat
"what is a CSV file?" -> chat
"what can you do?" -> chat
"help" -> chat
"list your tools" -> chat
"summarize research_paper.pdf" -> task
"give me a rundown of paper.pdf" -> task
"what's in report.pdf?" -> task
"can you read this file? notes.pdf" -> task
"search google for AI news" -> task
"look up machine learning trends" -> task
"go to https://example.com" -> task
"scrape that website" -> task
"query the database for users" -> task
"email that to me" -> task
"send it to bob@test.com" -> task
"read data.csv" -> task
"store this PDF in the knowledge base" -> task
"what documents are in the knowledge base?" -> task
"what does the paper say about AI?" -> task
"list the stored documents" -> task

<chat_history>
{chat_history}
</chat_history>

User message: "{user_message}"

Classification:"""

    response = llm.invoke(prompt)
    result = response.content.strip().lower()

    if "task" in result:
        return "task"
    return "chat"
