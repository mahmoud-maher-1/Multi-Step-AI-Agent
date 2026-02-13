"""
Responder — formats the final user-facing answer from tool execution results.
"""

from app.core.llm import get_llm


def format_response(user_message: str, execution_results: list[dict]) -> str:
    """Use the LLM to produce a final user-facing response from the tool results."""
    llm = get_llm()

    # Build a summary of what was done
    steps_summary = ""
    for i, r in enumerate(execution_results, 1):
        # Truncate very long results for the response prompt
        result_preview = r["result"][:2000] if len(r["result"]) > 2000 else r["result"]
        steps_summary += f"\nStep {i} — {r['tool']}:\n{result_preview}\n"

    prompt = f"""The user asked: "{user_message}"

The following tools were executed:
{steps_summary}

Write a response for the user. Follow these rules:

1. PRESENT THE RESULTS directly — do not narrate what tools ran or explain the process.
2. If text was extracted or summarized, show the key information with bullet points.
3. If an email was sent, briefly confirm it (one sentence).
4. If a search was done, present the findings clearly.
5. If there was an error, explain what went wrong simply.
6. Keep it concise — 2 to 4 short paragraphs maximum.
7. Be conversational and direct, not robotic.
8. Use bullet points and short paragraphs for readability.

Response:"""

    response = llm.invoke(prompt)
    return response.content
