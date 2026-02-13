"""
Plan-and-Execute Agent
======================

Architecture:
  1. CLASSIFIER — decides if the message is casual chat or a task needing tools
  2. PLANNER    — breaks a task request into an ordered list of steps
  3. EXECUTOR   — runs each step by calling the appropriate tool
  4. RESPONDER  — formats the final answer from all collected results

Each phase is implemented in its own module under app/agent/.
This file contains only the orchestrator class and factory functions.
"""

from app.core.llm import get_llm
from app.agent.classifier import classify_intent
from app.agent.planner import create_plan
from app.agent.executor import execute_plan
from app.agent.responder import format_response
from app.agent.tools import TOOL_MAP
from app.agent.memory import ChatMemoryManager


# ── Memory singleton ─────────────────────────────────────────────
_memory_manager = ChatMemoryManager()


# ═══════════════════════════════════════════════════════════════════
#  MAIN ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════

class PlanAndExecuteAgent:
    """The main agent that orchestrates classify → plan → execute → respond."""

    def __init__(self):
        self.llm = get_llm()
        self.memory = _memory_manager

    def chat(self, user_message: str, on_step=None) -> str:
        """Process a user message and return the agent's response.

        Args:
            user_message: the user's input text
            on_step: optional callback(step_num, tool_name, status) for UI progress
        """
        history = self.memory.get_history()

        # Build chat history string for context
        chat_history = ""
        for msg in history.messages[-10:]:  # last 10 messages
            role = "User" if msg.type == "human" else "Agent"
            content = msg.content[:200] if len(msg.content) > 200 else msg.content
            chat_history += f"{role}: {content}\n"

        # Check if we have previous tool results
        has_previous_results = self.memory.has_results()

        # ── Phase 1: Classify ──────────────────────────────────────
        intent = classify_intent(user_message, chat_history, has_previous_results)

        if intent == "chat":
            # Normal conversation — just talk
            response = self.llm.invoke(
                f"You are a friendly, helpful AI assistant. "
                f"You can also perform tasks like summarizing PDFs, searching the web, "
                f"querying databases, reading CSVs, scraping websites, and emailing reports.\n\n"
                f"Chat history:\n{chat_history}\n"
                f"User: {user_message}\n\n"
                f"Rules:\n"
                f"- Be conversational and concise (1-3 short paragraphs max).\n"
                f"- If the user asks what you can do, briefly list your capabilities.\n"
                f"- If the user seems to want a task done, suggest they ask directly "
                f"(e.g. 'Just say: summarize report.pdf').\n"
                f"- Don't be preachy or overly formal.\n\n"
                f"Reply:"
            )
            answer = response.content
        else:
            # ── Phase 2: Plan ──────────────────────────────────────
            if on_step:
                on_step(0, "planner", "planning")

            # Pass previous tool context to the planner
            tool_context = self.memory.get_tool_context()
            plan = create_plan(user_message, tool_context=tool_context)

            if not plan:
                answer = (
                    "I understood you want me to do something, but I couldn't "
                    "figure out which tools to use. Could you rephrase your request?"
                )
            else:
                # ── Phase 3: Execute ───────────────────────────────
                results = execute_plan(plan, memory=self.memory, on_step=on_step)

                # Save tool results to memory for next turn
                self.memory.save_tool_results(results)

                # ── Phase 4: Respond ───────────────────────────────
                answer = format_response(user_message, results)

        # Save to memory
        history.add_user_message(user_message)
        history.add_ai_message(answer)

        return answer


def create_agent() -> PlanAndExecuteAgent:
    """Build and return the Plan-and-Execute agent."""
    return PlanAndExecuteAgent()


def get_memory_manager() -> ChatMemoryManager:
    """Return the shared memory manager instance."""
    return _memory_manager
