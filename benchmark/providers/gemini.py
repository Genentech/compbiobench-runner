import os

from benchmark.providers.base import LLMProvider
from benchmark.core.trace import (
    format_assistant_message, format_tool_call, format_bash_tool,
    format_tool_result, parse_jsonl_events, build_trace_text, init_usage_dict,
)
from benchmark.helpers import parse_answer, extract_last_non_empty_line


class GeminiProvider(LLMProvider):
    """Google Gemini CLI provider.

    Model information and pricing from: https://ai.google.dev/gemini-api/docs/pricing
    Last updated: 2026-02
    Note: Some models have tiered pricing based on context length - using base rates here.
    """

    name = "gemini"
    default_model = "gemini-3.1-pro-preview"
    conda_env = "gemini-cli"
    install_url = "https://www.npmjs.com/package/@google/gemini-cli"

    # Model pricing: (input_per_MTok, output_per_MTok, cached_read_per_MTok)
    # Pricing assumes prompts <= 200k tokens (standard tier).
    # Source: https://ai.google.dev/gemini-api/docs/pricing
    model_pricing = {
        "gemini-3.1-pro-preview": (2.00, 12.00, 0.20),
        "gemini-3-flash-preview": (0.50, 3.00, 0.05)
    }

    def calculate_cost(self, input_tokens: int, output_tokens: int, model: str, cached_tokens: int = 0) -> float:
        """Calculate cost accounting for cached token read rate."""
        input_price, output_price, cached_read_price = self.get_model_pricing(model)
        uncached_input = max(0, input_tokens - cached_tokens)
        cost = (uncached_input * input_price + output_tokens * output_price + cached_tokens * cached_read_price) / 1_000_000
        return round(cost, 6)

    def check_model_available(self, model: str, timeout: int = 60, model_reasoning_effort: str | None = None) -> tuple[bool, str]:
        if not os.environ.get("GEMINI_API_KEY"):
            return False, "GEMINI_API_KEY environment variable is not set. Get one from https://aistudio.google.com/apikey"
        return super().check_model_available(model, timeout, model_reasoning_effort)

    def build_test_command(self, model: str) -> list[str]:
        """Build a minimal test command to verify model availability."""
        return ["gemini", "--model", model, "-p", "Reply with only the word OK"]

    def build_command(self, model: str, prompt: str, data_dir: str | None = None, permission_mode: str = "skip",
            workspace_dir: str = None, answer_output_path: str | None = None) -> list[str]:
        cmd = ["gemini", "--output-format", "stream-json", "--model", model, "--yolo", "--sandbox", "false"]
        if workspace_dir:
            cmd.extend(["--include-directories", os.path.abspath(workspace_dir)])
        # REMOVED: No longer add data_dir
        cmd.extend(["-p", prompt])
        return cmd

    def parse_output(self, stdout: str, model: str) -> tuple[str, dict]:
        """Parse Gemini stream-json output (newline-delimited JSON events).

        Builds a rich trace showing the full reasoning chain including:
        - Tool calls (shell commands, web search, file operations)
        - Tool results
        - Assistant messages

        Returns formatted markdown similar to Claude's trace format.
        """
        usage = init_usage_dict(model, cached_tokens=0, thinking_tokens=0)
        trace_parts = []
        current_message = []
        per_model_stats = {}

        def flush_message():
            """Flush accumulated delta messages to trace."""
            if current_message:
                msg = format_assistant_message("Gemini", "".join(current_message))
                if msg:
                    trace_parts.append(msg)
                current_message.clear()

        for event, line in parse_jsonl_events(stdout):
            event_type = event.get("type", "")

            if event_type == "raw":
                trace_parts.append(event["content"])

            elif event_type == "tool_use":
                flush_message()
                tool_name = event.get("tool_name", "")
                params = event.get("parameters", {})

                if tool_name == "run_shell_command":
                    desc = params.get("description", "")
                    if desc:
                        trace_parts.append(format_assistant_message("Gemini", desc))
                    cmd = params.get("command", "")
                    if cmd:
                        trace_parts.append(format_bash_tool(cmd))
                elif tool_name == "google_web_search":
                    trace_parts.append(format_tool_call("WebSearch", params.get("query", "")))
                elif tool_name == "web_fetch":
                    trace_parts.append(format_tool_call("WebFetch", params.get("url", "")))
                elif tool_name in ("edit_file", "read_file", "write_file"):
                    tool_map = {"edit_file": "Edit", "read_file": "Read", "write_file": "Write"}
                    path = params.get("target_file", params.get("file_path", ""))
                    trace_parts.append(format_tool_call(tool_map[tool_name], path))
                else:
                    trace_parts.append(format_tool_call(tool_name))

            elif event_type == "tool_result":
                output = event.get("output", "")
                status = event.get("status", "")
                if output and output.strip():
                    trace_parts.append(format_tool_result(output))
                elif status == "error":
                    error_raw = event.get("error", "Unknown error")
                    error = error_raw.get("message", str(error_raw)) if isinstance(error_raw, dict) else str(error_raw)
                    trace_parts.append(f"**Result:** Error - {error}")

            elif event_type == "message":
                role = event.get("role", "")
                content = event.get("content", "")
                is_delta = event.get("delta", False)

                if role == "assistant":
                    if is_delta:
                        current_message.append(content)
                    elif content.strip():
                        flush_message()
                        trace_parts.append(format_assistant_message("Gemini", content))

            elif event_type == "result":
                stats = event.get("stats", {})
                usage["input_tokens"] = stats.get("input_tokens", stats.get("input", 0))
                usage["output_tokens"] = stats.get("output_tokens", stats.get("output", 0))
                usage["cached_tokens"] = stats.get("cached", 0)
                total = stats.get("total_tokens", 0)
                usage["thinking_tokens"] = max(0, total - usage["input_tokens"] - usage["output_tokens"])
                usage["models"] = list(stats.get("models", {}).keys())
                per_model_stats = stats.get("models", {})

        # Flush any remaining message
        flush_message()

        # Calculate cost per model when multiple models are used
        if len(per_model_stats) > 1:
            total_cost = 0.0
            for model_name, model_stats in per_model_stats.items():
                m_input = model_stats.get("input_tokens", model_stats.get("input", 0))
                m_output = model_stats.get("output_tokens", model_stats.get("output", 0))
                m_cached = model_stats.get("cached", 0)
                m_total = model_stats.get("total_tokens", 0)
                m_thinking = max(0, m_total - m_input - m_output)
                try:
                    total_cost += self.calculate_cost(m_input, m_output + m_thinking, model_name, m_cached)
                except ValueError:
                    total_cost += self.calculate_cost(m_input, m_output + m_thinking, model, m_cached)
            usage["estimated_cost_usd"] = round(total_cost, 6)
        else:
            billable_output = usage["output_tokens"] + usage["thinking_tokens"]
            usage["estimated_cost_usd"] = self.calculate_cost(
                usage["input_tokens"], billable_output, usage["model"] or model, usage["cached_tokens"])
        usage["cost_usd"] = usage["estimated_cost_usd"]

        trace_text = build_trace_text(trace_parts, stdout)
        return trace_text, usage

    def extract_answer(self, stdout: str, model: str, answer_output_path: str | None = None) -> str:
        """Extract answer from the last assistant message in Gemini stream-json output."""
        last_assistant_msg = ""
        current_msg = []
        for event, _ in parse_jsonl_events(stdout):
            event_type = event.get("type", "")
            if event_type == "message" and event.get("role") == "assistant":
                current_msg.append(event.get("content", ""))
            elif current_msg:
                # Non-message event after assistant deltas — flush
                last_assistant_msg = "".join(current_msg)
                current_msg.clear()
        if current_msg:
            last_assistant_msg = "".join(current_msg)
        return parse_answer(extract_last_non_empty_line(last_assistant_msg))
