import json


# Maximum length for tool output in traces (prevents huge traces)
MAX_OUTPUT_LENGTH = 2000


def format_tool_call(tool_name: str, detail: str = "") -> str:
    """Format a tool call for the trace.

    Args:
        tool_name: Normalized tool name (Bash, Read, Write, Edit, WebSearch, etc.)
        detail: Optional detail like file path or query

    Returns:
        Formatted markdown string
    """
    if detail:
        return f"**Tool: {tool_name}** `{detail}`"
    return f"**Tool: {tool_name}**"


def format_bash_tool(command: str) -> str:
    """Format a bash command for the trace."""
    return f"**Tool: Bash**\n```bash\n{command}\n```"


def format_tool_result(output: str, truncate: bool = True) -> str:
    """Format a tool result for the trace.

    Args:
        output: The tool output
        truncate: Whether to truncate long outputs

    Returns:
        Formatted markdown string
    """
    output = output.strip()
    if not output:
        return ""
    if truncate and len(output) > MAX_OUTPUT_LENGTH:
        output = output[:MAX_OUTPUT_LENGTH] + "\n... (truncated)"
    return f"**Result:**\n```\n{output}\n```"


def format_assistant_message(provider_name: str, text: str, thinking: bool = False) -> str:
    """Format an assistant message for the trace.

    Args:
        provider_name: The LLM provider name (Claude, Codex, Gemini)
        text: The message text
        thinking: Whether this is a thinking/reasoning step

    Returns:
        Formatted markdown string
    """
    text = text.strip()
    if not text:
        return ""
    if thinking:
        return f"**{provider_name} (thinking):** {text}"
    return f"**{provider_name}:** {text}"


def parse_jsonl_events(stdout: str):
    """Parse JSONL output into events, yielding (event, line) tuples.

    Yields JSON events from newline-delimited JSON output.
    Non-JSON lines are yielded as {"type": "raw", "content": line}.
    """
    for line in stdout.strip().split('\n'):
        if not line.strip():
            continue
        try:
            yield json.loads(line), line
        except json.JSONDecodeError:
            if line.strip():
                yield {"type": "raw", "content": line}, line


def build_trace_text(trace_parts: list[str], fallback: str = "") -> str:
    """Join trace parts into final markdown text."""
    return "\n\n".join(trace_parts) if trace_parts else fallback


def init_usage_dict(model: str, **extra_fields) -> dict:
    """Initialize a standard usage dictionary.

    Args:
        model: The model name
        **extra_fields: Additional provider-specific fields

    Returns:
        Usage dictionary with standard fields
    """
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "reported_cost_usd": None,
        "estimated_cost_usd": 0.0,
        "cost_usd": 0.0,
        "model": model,
        "models": [],
    }
    usage.update(extra_fields)
    return usage
