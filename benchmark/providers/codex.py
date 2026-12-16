from typing import cast

from benchmark.providers.base import LLMProvider
from benchmark.core.trace import (
    format_assistant_message, format_tool_call, format_bash_tool,
    format_tool_result, parse_jsonl_events, build_trace_text, init_usage_dict,
)
from benchmark.helpers import read_answer_file


class CodexProvider(LLMProvider):
    """OpenAI Codex CLI provider.

    Model information and pricing from: https://developers.openai.com/api/docs/models/
    Last updated: 2026-08
    """

    name = "codex"
    default_model = "gpt-5.3-codex"
    conda_env = "codex-cli"
    install_url = "https://github.com/openai/codex"

    # Model pricing in USD per 1M tokens.
    model_pricing = {
        "gpt-5.6-sol": {
            "input_usd_per_1m": 5.00,
            "cached_input_usd_per_1m": 0.50,
            "cache_write_input_usd_per_1m": 6.25,
            "output_usd_per_1m": 30.00,
        },
        "gpt-5.4": {
            "input_usd_per_1m": 2.50,
            "cached_input_usd_per_1m": 0.25,
            "output_usd_per_1m": 15.00
        },
        "gpt-5.3-codex": {
            "input_usd_per_1m": 1.75,
            "cached_input_usd_per_1m": 0.175,
            "output_usd_per_1m": 14.00,
        },
        "gpt-5.1-codex-mini": {
            "input_usd_per_1m": 0.25,
            "cached_input_usd_per_1m": 0.025,
            "output_usd_per_1m": 2.00,
        },
    }

    def get_model_pricing(self, model: str) -> dict[str, float]:
        """Get Codex pricing map for a model."""
        if model in self.model_pricing:
            pricing = self.model_pricing[model]
            if isinstance(pricing, dict):
                return cast(dict[str, float], pricing)
        raise ValueError(
            f"No pricing configured for model {model!r} in provider {self.name!r}. "
            "Add it to model_pricing before running benchmarks."
        )

    def calculate_cost_with_cache(self, input_tokens: int, cached_input_tokens: int,
                                  output_tokens: int, model: str,
                                  cache_write_input_tokens: int = 0) -> float:
        """Calculate cost with cache reads and writes classified within input tokens."""
        token_counts = (input_tokens, cached_input_tokens, cache_write_input_tokens, output_tokens)
        if any(tokens < 0 for tokens in token_counts):
            raise ValueError("Token counts cannot be negative")
        if cached_input_tokens + cache_write_input_tokens > input_tokens:
            raise ValueError(
                "Cached input tokens plus cache-write input tokens cannot exceed total input tokens"
            )

        pricing = self.get_model_pricing(model)
        non_cached_input_tokens = input_tokens - cached_input_tokens
        input_rate = pricing["input_usd_per_1m"]
        cache_write_rate = pricing.get("cache_write_input_usd_per_1m", input_rate)
        cost = (
            non_cached_input_tokens * input_rate
            + cached_input_tokens * pricing["cached_input_usd_per_1m"]
            + cache_write_input_tokens * (cache_write_rate - input_rate)
            + output_tokens * pricing["output_usd_per_1m"]
        ) / 1_000_000
        return round(cost, 6)

    def build_test_command(self, model: str) -> list[str]:
        """Build a minimal test command to verify model availability."""
        return ["codex", "exec", "--model", model, "Reply with only the word OK"]

    def build_command(self, model: str, prompt: str, data_dir: str | None = None, permission_mode: str = "skip",
            workspace_dir: str = None, answer_output_path: str | None = None) -> list[str]:
        cmd = ["codex", "exec", "--json", "--model", model, "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check"]
        if answer_output_path:
            cmd.extend(["-o", answer_output_path])
        if workspace_dir:
            cmd.extend(["--add-dir", workspace_dir])
        # REMOVED: No longer add data_dir
        cmd.append(prompt)
        return cmd

    def parse_output(self, stdout: str, model: str) -> tuple[str, dict]:
        """Parse Codex JSONL output (newline-delimited JSON events).

        Builds a rich trace showing the full reasoning chain including:
        - Reasoning/thinking steps
        - Command executions (bash commands)
        - Web searches
        - Agent messages (final answers)

        Returns formatted markdown similar to Claude's trace format.
        """
        usage = init_usage_dict(
            model,
            cached_input_tokens=0,
            cache_write_input_tokens=0,
            reasoning_output_tokens=0,
        )
        trace_parts = []

        for event, line in parse_jsonl_events(stdout):
            event_type = event.get("type", "")

            if event_type == "raw":
                trace_parts.append(event["content"])

            elif event_type == "item.completed":
                item = event.get("item", {})
                item_type = item.get("type", "")

                if item_type == "reasoning":
                    msg = format_assistant_message("Codex", item.get("text", ""), thinking=True)
                    if msg:
                        trace_parts.append(msg)

                elif item_type == "command_execution":
                    cmd = item.get("command", "")
                    output = item.get("aggregated_output", "")
                    if cmd:
                        trace_parts.append(format_bash_tool(cmd))
                    result = format_tool_result(output)
                    if result:
                        trace_parts.append(result)

                elif item_type == "web_search":
                    action = item.get("action", {})
                    action_type = action.get("type", "")
                    query = item.get("query", "") or action.get("query", "")
                    url = action.get("url", "")
                    if action_type == "search" and query:
                        trace_parts.append(format_tool_call("WebSearch", query))
                    elif action_type == "open_page" and url:
                        trace_parts.append(format_tool_call("WebFetch", url))

                elif item_type == "agent_message":
                    msg = format_assistant_message("Codex", item.get("text", ""))
                    if msg:
                        trace_parts.append(msg)

                elif item_type == "file_edit":
                    trace_parts.append(format_tool_call("Edit", item.get("path", "")))

                elif item_type == "file_read":
                    trace_parts.append(format_tool_call("Read", item.get("path", "")))

            elif event_type == "turn.completed":
                if "usage" in event:
                    u = event["usage"]
                    usage["input_tokens"] = u.get("input_tokens", 0)
                    usage["output_tokens"] = u.get("output_tokens", 0)
                    usage["cached_input_tokens"] = u.get("cached_input_tokens", 0)
                    usage["cache_write_input_tokens"] = u.get("cache_write_input_tokens", 0)
                    usage["reasoning_output_tokens"] = u.get("reasoning_output_tokens", 0)

            elif event_type == "message.content":
                content = event.get("content", "")
                if content.strip():
                    trace_parts.append(content)

        usage["estimated_cost_usd"] = self.calculate_cost_with_cache(
            usage["input_tokens"],
            usage["cached_input_tokens"],
            usage["output_tokens"],
            model,
            usage["cache_write_input_tokens"],
        )
        usage["cost_usd"] = usage["estimated_cost_usd"]
        usage["cached_tokens"] = usage["cached_input_tokens"]
        usage["models"] = [{
            "model": model,
            "input_tokens": usage["input_tokens"],
            "cached_input_tokens": usage["cached_input_tokens"],
            "cache_write_input_tokens": usage["cache_write_input_tokens"],
            "output_tokens": usage["output_tokens"],
            "reasoning_output_tokens": usage["reasoning_output_tokens"],
        }]

        trace_text = build_trace_text(trace_parts, stdout)
        return trace_text, usage

    def extract_answer(self, stdout: str, model: str, answer_output_path: str | None = None) -> str:
        """Extract answer from Codex `--output-last-message` file."""
        if not answer_output_path:
            return "ERROR: missing answer file path"
        return read_answer_file(answer_output_path)
