from typing import cast

from benchmark.providers.base import LLMProvider
from benchmark.core.trace import (
    format_assistant_message, format_tool_call, format_bash_tool,
    format_tool_result, parse_jsonl_events, build_trace_text, init_usage_dict,
)
from benchmark.helpers import parse_answer, extract_last_non_empty_line, get_last_claude_result_payload


class ClaudeProvider(LLMProvider):
    """Claude Code CLI provider.

    Model information from: https://platform.claude.com/docs/en/about-claude/models/overview
    Pricing from: https://platform.claude.com/docs/en/about-claude/pricing
    Last updated: 2026-02
    """

    name = "claude"
    default_model = "claude-sonnet-4-5"
    conda_env = "claude-cli"
    install_url = "https://docs.anthropic.com/en/docs/claude-code"

    # Model pricing in USD per 1M tokens.
    # Keep only actively used models for now.
    model_pricing = {
        "claude-opus-4-5": {
            "input_usd_per_1m": 5.00,
            "cache_write_5m_usd_per_1m": 6.25,
            "cache_write_1h_usd_per_1m": 10.00,
            "cache_read_usd_per_1m": 0.50,
            "output_usd_per_1m": 25.00,
        },
        "claude-sonnet-4-5": {
            "input_usd_per_1m": 3.00,
            "cache_write_5m_usd_per_1m": 3.75,
            "cache_write_1h_usd_per_1m": 6.00,
            "cache_read_usd_per_1m": 0.30,
            "output_usd_per_1m": 15.00,
        },
        "claude-haiku-4-5-20251001": {
            "input_usd_per_1m": 1.00,
            "cache_write_5m_usd_per_1m": 1.25,
            "cache_write_1h_usd_per_1m": 2.00,
            "cache_read_usd_per_1m": 0.10,
            "output_usd_per_1m": 5.00,
        },
    }
    model_pricing['claude-opus-4-6'] = model_pricing['claude-opus-4-5']
    model_pricing['claude-opus-4-7'] = model_pricing['claude-opus-4-5']
    model_pricing['claude-opus-5'] = model_pricing['claude-opus-4-5']
    model_pricing['claude-sonnet-4-6'] = model_pricing['claude-sonnet-4-5']

    def get_model_pricing(self, model: str) -> dict[str, float]:
        """Get Claude pricing map for a model (exact match required)."""
        if model not in self.model_pricing:
            raise ValueError(
                f"No pricing configured for model {model!r} in provider {self.name!r}. "
                "Add it to model_pricing before running benchmarks."
            )
        pricing = self.model_pricing[model]
        if isinstance(pricing, dict):
            return cast(dict[str, float], pricing)
        raise ValueError(
            f"Invalid pricing configuration for model {model!r} in provider {self.name!r}."
        )

    def calculate_cost_with_cache(self, input_tokens: int, cache_creation_tokens: int, cache_read_tokens: int,
                                  output_tokens: int, model: str) -> float:
        """Estimate cost with explicit cache write/read rates."""
        pricing = self.get_model_pricing(model)
        base_input_tokens = max(0, input_tokens)
        cost = (
            base_input_tokens * pricing["input_usd_per_1m"]
            + cache_creation_tokens * pricing["cache_write_5m_usd_per_1m"]
            + cache_read_tokens * pricing["cache_read_usd_per_1m"]
            + output_tokens * pricing["output_usd_per_1m"]
        ) / 1_000_000
        return round(cost, 6)

    def build_test_command(self, model: str) -> list[str]:
        """Build a minimal test command to verify model availability."""
        return ["claude", "--print", "--model", model, "-p", "Reply with only the word OK"]

    def build_command(self, model: str, prompt: str, data_dir: str | None = None, permission_mode: str = "skip",
            workspace_dir: str = None, answer_output_path: str | None = None) -> list[str]:
        cmd = [
            "claude",
            "--print",
            "--verbose",  # Required for stream-json
            "--output-format", "stream-json",  # Captures full reasoning chain with tool calls
            "--model", model,
        ]

        # Only add workspace directory
        if workspace_dir:
            cmd.extend(["--add-dir", workspace_dir])

        # REMOVED: No longer add data_dir

        # Add permission flag based on mode
        if permission_mode == "skip":
            cmd.append("--dangerously-skip-permissions")
        else:
            cmd.extend(["--permission-mode", permission_mode])

        cmd.extend(["-p", prompt])
        return cmd

    def parse_output(self, stdout: str, model: str) -> tuple[str, dict]:
        """Parse Claude stream-json output (newline-delimited JSON events).

        Builds a rich trace showing the full reasoning chain including:
        - Assistant messages and thoughts
        - Tool calls (bash commands, file reads, etc.)
        - Tool results
        - Final result with usage stats

        Returns both reported_cost_usd (from Claude) and estimated_cost_usd (calculated).
        """
        usage = init_usage_dict(model, cache_creation_tokens=0, cache_read_tokens=0)
        trace_parts = []
        final_result = ""
        for event, line in parse_jsonl_events(stdout):
            event_type = event.get("type", "")

            if event_type == "raw":
                trace_parts.append(event["content"])

            elif event_type == "assistant":
                # Assistant message with content blocks
                message = event.get("message", {})
                for block in message.get("content", []):
                    if block.get("type") == "text":
                        msg = format_assistant_message("Claude", block.get("text", ""))
                        if msg:
                            trace_parts.append(msg)
                    elif block.get("type") == "tool_use":
                        tool_name = block.get("name", "unknown")
                        tool_input = block.get("input", {})
                        # Format tool call
                        if tool_name == "Bash":
                            trace_parts.append(format_bash_tool(tool_input.get("command", "")))
                        elif tool_name in ("Read", "Write", "Edit"):
                            trace_parts.append(format_tool_call(tool_name, tool_input.get("file_path", "")))
                        elif tool_name == "Grep":
                            trace_parts.append(format_tool_call(tool_name, tool_input.get("pattern", "")))
                        elif tool_name in ("WebFetch", "WebSearch"):
                            trace_parts.append(format_tool_call(tool_name, tool_input.get("url", tool_input.get("query", ""))))
                        else:
                            trace_parts.append(format_tool_call(tool_name))

            elif event_type == "user":
                # Tool results
                message = event.get("message", {})
                for block in message.get("content", []):
                    if block.get("type") == "tool_result":
                        content = block.get("content", "")
                        # Handle content as list of text blocks (e.g., from subagents)
                        if isinstance(content, list):
                            text_parts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
                            content = "\n".join(text_parts)
                        result = format_tool_result(content)
                        if result:
                            trace_parts.append(result)

            elif event_type == "result":
                # Final result with usage stats
                value = event.get("result", "")
                if isinstance(value, str):
                    final_result = value.strip()
                elif value is None:
                    final_result = ""
                else:
                    final_result = str(value).strip()
                usage["model"] = event.get("model", model)

                # Prefer per-model usage breakdown when present.
                if "modelUsage" in event and isinstance(event["modelUsage"], dict):
                    models = []
                    total_input = 0
                    total_output = 0
                    total_cache_creation = 0
                    total_cache_read = 0
                    for model_name, model_usage in event["modelUsage"].items():
                        if not isinstance(model_usage, dict):
                            continue
                        entry = {"model": model_name}
                        for key in (
                            "inputTokens",
                            "outputTokens",
                            "cacheReadInputTokens",
                            "cacheCreationInputTokens",
                            "webSearchRequests",
                            "costUSD",
                        ):
                            if key in model_usage:
                                entry[key] = model_usage[key]
                        models.append(entry)
                        total_input += int(model_usage.get("inputTokens", 0) or 0)
                        total_output += int(model_usage.get("outputTokens", 0) or 0)
                        total_cache_creation += int(model_usage.get("cacheCreationInputTokens", 0) or 0)
                        total_cache_read += int(model_usage.get("cacheReadInputTokens", 0) or 0)

                    usage["models"] = models
                    usage["input_tokens"] = total_input
                    usage["output_tokens"] = total_output
                    usage["cache_creation_tokens"] = total_cache_creation
                    usage["cache_read_tokens"] = total_cache_read
                elif "usage" in event:
                    u = event["usage"]
                    usage["input_tokens"] = u.get("input_tokens", 0)
                    usage["output_tokens"] = u.get("output_tokens", 0)
                    usage["cache_creation_tokens"] = u.get("cache_creation_input_tokens", 0)
                    usage["cache_read_tokens"] = u.get("cache_read_input_tokens", 0)

                if "total_cost_usd" in event:
                    usage["reported_cost_usd"] = event["total_cost_usd"]
                    usage["cost_usd"] = event["total_cost_usd"]

        # Calculate estimated cost from model usage when available.
        if usage.get("models"):
            estimated_total = 0.0
            for model_usage in usage["models"]:
                model_name = str(model_usage.get("model", usage["model"]))
                estimated_total += self.calculate_cost_with_cache(
                    int(model_usage.get("inputTokens", 0) or 0),
                    int(model_usage.get("cacheCreationInputTokens", 0) or 0),
                    int(model_usage.get("cacheReadInputTokens", 0) or 0),
                    int(model_usage.get("outputTokens", 0) or 0),
                    model_name,
                )
            usage["estimated_cost_usd"] = round(estimated_total, 6)
        else:
            usage["estimated_cost_usd"] = self.calculate_cost_with_cache(
                usage["input_tokens"],
                usage["cache_creation_tokens"],
                usage["cache_read_tokens"],
                usage["output_tokens"],
                usage["model"],
            )
        if usage["cost_usd"] == 0.0:
            usage["cost_usd"] = usage["estimated_cost_usd"]

        # Build the full trace with final result at the end
        if final_result and final_result not in trace_parts:
            trace_parts.append(f"**Final Answer:**\n{final_result}")

        return build_trace_text(trace_parts, stdout), usage

    def extract_answer(self, stdout: str, model: str, answer_output_path: str | None = None) -> str:
        """Extract answer from Claude stream-json `result` events."""
        saw_result_event, final_result = get_last_claude_result_payload(stdout)

        # Claude may return multi-line text; benchmark answers are typically in the
        # final line, so take the last non-empty line from the result payload.
        answer = parse_answer(extract_last_non_empty_line(final_result))
        if answer.startswith("ERROR:") and not saw_result_event:
            return "ERROR: no result event"
        return answer
