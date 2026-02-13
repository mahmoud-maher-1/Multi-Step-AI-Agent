"""
Executor — runs each step in a plan by calling the appropriate tool.
"""

import re

from app.agent.tools import TOOL_MAP


def execute_plan(plan: list[dict], memory=None, on_step=None) -> list[dict]:
    """Execute each step in the plan sequentially.

    Args:
        plan: list of {"tool": ..., "args": {...}} dicts
        memory: ChatMemoryManager instance for resolving result references
        on_step: optional callback(step_num, tool_name, status) for progress

    Returns a list of {"tool": ..., "result": ...} dicts.
    """
    results = []
    prev_result = None

    for i, step in enumerate(plan):
        tool_name = step.get("tool", "")
        args = step.get("args", {})

        # Substitute result references in args
        resolved_args = {}
        for key, value in args.items():
            if isinstance(value, str):
                resolved_args[key] = _resolve_references(value, prev_result, memory)
            else:
                resolved_args[key] = value

        if on_step:
            on_step(i + 1, tool_name, "running")

        # Call the tool
        if tool_name in TOOL_MAP:
            try:
                tool_func = TOOL_MAP[tool_name]
                result = tool_func.invoke(resolved_args)
                output = result if isinstance(result, str) else str(result)
            except Exception as e:
                output = f"Error running {tool_name}: {e}"
        else:
            output = f"Unknown tool: {tool_name}"

        prev_result = output
        results.append({"tool": tool_name, "result": output})

        if on_step:
            on_step(i + 1, tool_name, "done")

    return results


def _resolve_references(value: str, prev_result: str | None, memory) -> str:
    """Resolve all $-references in a string value.

    Supported references:
      $PREV_RESULT  — output of the previous step in this plan
      $LAST_RESULT  — most recent turn's last output (same as $RESULT_1)
      $RESULT_N     — output from N turns ago (1 = most recent)
      $ALL_RESULTS  — all stored results combined
    """
    if not memory:
        # Fallback: only handle $PREV_RESULT
        if "$PREV_RESULT" in value:
            return prev_result if prev_result else ""
        return value

    # Order matters: check specific patterns before generic ones

    # $ALL_RESULTS — combine everything
    if "$ALL_RESULTS" in value:
        return memory.get_all_results_combined()

    # $RESULT_N — indexed reference (e.g. $RESULT_2 = 2 turns ago)
    result_n_match = re.search(r'\$RESULT_(\d+)', value)
    if result_n_match:
        n = int(result_n_match.group(1))
        return memory.get_result_by_turns_ago(n)

    # $LAST_RESULT — most recent turn
    if "$LAST_RESULT" in value:
        return memory.get_last_tool_output()

    # $PREV_RESULT — previous step in current plan
    if "$PREV_RESULT" in value:
        return prev_result if prev_result else ""

    return value
