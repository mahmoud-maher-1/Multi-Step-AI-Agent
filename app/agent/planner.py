"""
Planner — breaks a user task request into an ordered list of tool calls.
"""

import json
import re

from app.core.llm import get_llm
from app.agent.tools import TOOL_DESCRIPTIONS


def create_plan(user_message: str, tool_context: str = "") -> list[dict]:
    """Break the user request into a list of tool-call steps.

    Returns a list like:
      [
        {"tool": "extract_pdf_text", "args": {"file_path": "paper.pdf"}},
        {"tool": "summarize_text", "args": {"text": "$PREV_RESULT"}},
      ]

    Special values:
      - "$PREV_RESULT"  = output of the previous step in this plan
      - "$LAST_RESULT"  = output of the last tool from the most recent turn
      - "$RESULT_1"     = same as $LAST_RESULT (most recent turn)
      - "$RESULT_2"     = output from 2 turns ago
      - "$ALL_RESULTS"  = all stored results combined
    """
    llm = get_llm()

    context_section = ""
    if tool_context:
        context_section = f"""
<previous_results>
{tool_context}
</previous_results>

IMPORTANT: You have access to results from previous turns. Use these references:
- "$LAST_RESULT" or "$RESULT_1" = most recent turn's output
- "$RESULT_2" = the output from 2 turns ago
- "$RESULT_3" = the output from 3 turns ago (and so on)
- "$ALL_RESULTS" = ALL stored results combined into one string

If the user says "both", "all", or refers to multiple previous results, use "$ALL_RESULTS".
Do NOT re-run tools when the results already exist — just reference them.
"""

    prompt = f"""You are a task planner. Return a JSON array of steps to fulfill the user's request.

RULES:
1. Return ONLY a raw JSON array — no markdown, no backticks, no commentary.
2. Each step: {{"tool": "tool_name", "args": {{"param": "value"}}}}
3. Use "$PREV_RESULT" when a step needs the previous step's output.
4. Use "$LAST_RESULT", "$RESULT_N", or "$ALL_RESULTS" for previous turn data.
5. Do NOT re-run tools if the data already exists in previous results.
6. Use the fewest steps possible.
7. Extract file paths and email addresses exactly as the user provides them.

DO NOT:
- Wrap the JSON in markdown code blocks
- Add text before or after the JSON array
- Invent file names or email addresses the user didn't mention

{TOOL_DESCRIPTIONS}
{context_section}
Examples:

"summarize research_paper.pdf" ->
[{{"tool": "extract_pdf_text", "args": {{"file_path": "research_paper.pdf"}}}}, {{"tool": "summarize_text", "args": {{"text": "$PREV_RESULT"}}}}]

"summarize research_paper.pdf and email it to bob@test.com" ->
[{{"tool": "summarize_pdf_and_email", "args": {{"pdf_file_path": "research_paper.pdf", "recipient_email": "bob@test.com"}}}}]

"search for latest AI trends" ->
[{{"tool": "search_google", "args": {{"query": "latest AI trends"}}}}]

"visit https://example.com and summarize it" ->
[{{"tool": "scrape_url", "args": {{"url": "https://example.com"}}}}, {{"tool": "summarize_text", "args": {{"text": "$PREV_RESULT"}}}}]

"email that to bob@test.com" (previous results exist) ->
[{{"tool": "generate_and_email_report", "args": {{"content": "$LAST_RESULT", "recipient_email": "bob@test.com"}}}}]

"send both results to bob@test.com" (multiple previous results exist) ->
[{{"tool": "generate_and_email_report", "args": {{"content": "$ALL_RESULTS", "recipient_email": "bob@test.com"}}}}]

"store research_paper.pdf in the knowledge base" ->
[{{"tool": "store_document", "args": {{"file_path": "research_paper.pdf"}}}}]

"what does the paper say about machine learning?" ->
[{{"tool": "query_knowledge", "args": {{"question": "what does the paper say about machine learning?"}}}}]

"what documents are in the knowledge base?" ->
[{{"tool": "list_documents", "args": {{}}}}]

User request: "{user_message}"

JSON plan:"""

    response = llm.invoke(prompt)
    raw = response.content.strip()

    # Extract JSON from the response (handle markdown code blocks)
    json_match = re.search(r'\[.*\]', raw, re.DOTALL)
    if json_match:
        raw = json_match.group()

    try:
        plan = json.loads(raw)
        if isinstance(plan, list) and len(plan) > 0:
            return plan
    except json.JSONDecodeError:
        pass

    # Fallback: couldn't parse a plan
    return []
