"""
Conversation memory manager.

Wraps LangChain's chat message history so the agent remembers
prior turns within a session. Also stores tool results across
multiple turns so follow-up requests can reference earlier data.
"""

from langchain_core.chat_history import InMemoryChatMessageHistory


class ChatMemoryManager:
    """Manages conversation history and tool result memory.

    Stores:
      - Chat messages (user + agent text)
      - Tool results from the last N turns (accumulated, not overwritten)

    Result references:
      - $LAST_RESULT  = the last tool output from the most recent turn
      - $RESULT_1     = the last output from 1 turn ago
      - $RESULT_2     = the last output from 2 turns ago
      - $ALL_RESULTS  = all stored results combined into one string
    """

    def __init__(self, max_messages: int = 20, max_result_turns: int = 5):
        self._store: dict[str, InMemoryChatMessageHistory] = {}
        # Accumulated tool results: list of turn-results (each turn is a list of dicts)
        self._result_history: dict[str, list[list[dict]]] = {}
        self.max_messages = max_messages
        self.max_result_turns = max_result_turns

    def get_history(self, session_id: str = "default") -> InMemoryChatMessageHistory:
        """Return (or create) the message history for a session."""
        if session_id not in self._store:
            self._store[session_id] = InMemoryChatMessageHistory()
        return self._store[session_id]

    def save_tool_results(self, results: list[dict], session_id: str = "default") -> None:
        """Append tool execution results from the current turn to history.

        Args:
            results: list of {"tool": name, "result": output} dicts
        """
        if session_id not in self._result_history:
            self._result_history[session_id] = []

        self._result_history[session_id].append(results)

        # Keep only the last N turns
        if len(self._result_history[session_id]) > self.max_result_turns:
            self._result_history[session_id] = self._result_history[session_id][-self.max_result_turns:]

    def get_last_tool_output(self, session_id: str = "default") -> str:
        """Return the last meaningful tool output from the most recent turn."""
        history = self._result_history.get(session_id, [])
        if not history:
            return ""
        # Walk the most recent turn's results backwards to find non-empty output
        for r in reversed(history[-1]):
            if r.get("result") and r["result"].strip():
                return r["result"]
        return ""

    def get_result_by_turns_ago(self, turns_ago: int, session_id: str = "default") -> str:
        """Return the last output from N turns ago (1-indexed).

        turns_ago=1 is the most recent turn, turns_ago=2 is two turns ago, etc.
        """
        history = self._result_history.get(session_id, [])
        idx = len(history) - turns_ago
        if idx < 0 or idx >= len(history):
            return ""
        for r in reversed(history[idx]):
            if r.get("result") and r["result"].strip():
                return r["result"]
        return ""

    def get_all_results_combined(self, session_id: str = "default") -> str:
        """Combine all stored tool outputs into a single string."""
        history = self._result_history.get(session_id, [])
        if not history:
            return ""
        parts = []
        for turn_idx, turn_results in enumerate(history):
            for r in turn_results:
                if r.get("result") and r["result"].strip():
                    parts.append(r["result"])
        return "\n\n---\n\n".join(parts)

    def get_result_history(self, session_id: str = "default") -> list[list[dict]]:
        """Return the full list of turn-results."""
        return self._result_history.get(session_id, [])

    def get_tool_context(self, session_id: str = "default") -> str:
        """Build a text summary of ALL stored tool results for the planner."""
        history = self._result_history.get(session_id, [])
        if not history:
            return ""

        lines = ["Previously stored tool results (from recent turns):"]
        for turn_idx, turn_results in enumerate(history):
            turn_num = turn_idx + 1
            turns_ago = len(history) - turn_idx
            for r in turn_results:
                output = r["result"][:1500] if len(r["result"]) > 1500 else r["result"]
                lines.append(f"- [Turn {turn_num}, $RESULT_{turns_ago}] {r['tool']}: {output}")

        lines.append(f"\nThe most recent result is also accessible as $LAST_RESULT.")
        lines.append(f"To combine ALL results, use $ALL_RESULTS.")
        return "\n".join(lines)

    def has_results(self, session_id: str = "default") -> bool:
        """Check if any tool results are stored."""
        return bool(self._result_history.get(session_id))

    def clear(self, session_id: str = "default") -> None:
        """Wipe conversation history and tool memory for a session."""
        if session_id in self._store:
            self._store[session_id].clear()
        self._result_history.pop(session_id, None)

    def clear_all(self) -> None:
        """Wipe all sessions."""
        self._store.clear()
        self._result_history.clear()
