import json
import os


def save_prompt_md(prompt_path: str, question_id: str, model: str, timeout_minutes: int,
                   difficulty: str, file_paths: str | None, workspace_paths: list[str] | None, prompt: str) -> None:
    """Save human-readable prompt file."""
    with open(prompt_path, 'w') as f:
        f.write(f"# Prompt: {question_id}\n\n")
        f.write("| Field | Value |\n")
        f.write("|-------|-------|\n")
        f.write(f"| **Model** | {model} |\n")
        f.write(f"| **Timeout** | {timeout_minutes} min |\n")
        f.write(f"| **Difficulty** | {difficulty} |\n")
        if file_paths:
            f.write(f"| **Original Files** | `{file_paths}` |\n")
        if workspace_paths:
            f.write(f"| **Workspace Files** | `{', '.join(workspace_paths)}` |\n")
        f.write(f"\n## Prompt\n\n```\n{prompt}\n```\n")


def save_trace_md(trace_path: str, question_id: str, llm: str, model: str,
                  timestamp: str, elapsed_time: float, return_code: int | None,
                  answer: str, result_text: str, usage: dict, stderr: str,
                  extraction_debug: dict[str, str] | None = None) -> None:
    """Save human-readable trace file with LLM reasoning and key metrics.

    This file is designed for human review - use result.json and raw_* files for machine parsing.
    """
    with open(trace_path, 'w') as f:
        f.write(f"# Trace: {question_id}\n\n")

        # Execution summary
        f.write("## Summary\n\n")
        f.write("| Field | Value |\n")
        f.write("|-------|-------|\n")
        f.write(f"| **LLM** | {llm} ({model}) |\n")
        f.write(f"| **Timestamp** | {timestamp} |\n")
        f.write(f"| **Elapsed** | {elapsed_time:.2f}s |\n")
        f.write(f"| **Return Code** | {return_code} |\n")

        # Usage metrics
        if usage:
            input_tok = usage.get('input_tokens', 0)
            output_tok = usage.get('output_tokens', 0)
            cost = usage.get('cost_usd', 0.0)
            f.write(f"| **Input Tokens** | {input_tok:,} |\n")
            f.write(f"| **Output Tokens** | {output_tok:,} |\n")
            # Show cache tokens if present (Claude)
            cache_creation = usage.get('cache_creation_tokens', 0)
            cache_read = usage.get('cache_read_tokens', 0)
            if cache_creation or cache_read:
                f.write(f"| **Cache Created** | {cache_creation:,} |\n")
                f.write(f"| **Cache Read** | {cache_read:,} |\n")
            # Show cached/thinking tokens if present (Gemini)
            cached = usage.get('cached_tokens', 0)
            thinking = usage.get('thinking_tokens', 0)
            if cached:
                f.write(f"| **Cached Tokens** | {cached:,} |\n")
            if thinking:
                f.write(f"| **Thinking Tokens** | {thinking:,} |\n")
            cache_write_input = usage.get('cache_write_input_tokens', 0)
            reasoning_output = usage.get('reasoning_output_tokens', 0)
            if cache_write_input:
                f.write(f"| **Cache Write Input Tokens** | {cache_write_input:,} |\n")
            if reasoning_output:
                f.write(f"| **Reasoning Output Tokens** | {reasoning_output:,} |\n")
            f.write(f"| **Cost** | ${cost:.4f} |\n")

        f.write("\n")

        # Final answer (extracted)
        f.write("## Answer\n\n")
        if answer:
            f.write(f"```\n{answer}\n```\n\n")
        else:
            f.write("_(no answer extracted)_\n\n")

        if extraction_debug:
            f.write("## Answer Extraction Debug\n\n")
            for key, value in extraction_debug.items():
                f.write(f"### {key}\n\n")
                if value:
                    f.write(f"```\n{value}\n```\n\n")
                else:
                    f.write("_(empty)_\n\n")

        # Full LLM reasoning/response
        f.write("## LLM Response\n\n")
        if result_text:
            f.write(f"{result_text}\n")
        else:
            f.write("_(no output)_\n")

        # Errors if any
        if stderr:
            f.write(f"\n## Errors\n\n```\n{stderr}\n```\n")


def save_raw_output_files(raw_stdout_path: str, raw_stderr_path: str, stdout: str, stderr: str) -> None:
    """Save raw provider stdout/stderr as verbatim files."""
    with open(raw_stdout_path, 'w', encoding='utf-8') as f:
        f.write(stdout or "")
    with open(raw_stderr_path, 'w', encoding='utf-8') as f:
        f.write(stderr or "")


def save_result_json(result_path: str, raw_stdout_path: str | None, raw_stderr_path: str | None,
                     idx: int, question_id: str, question: str,
                     file_paths: str | None, difficulty: str, prompt: str,
                     llm: str, model: str, version: str, timestamp: str,
                     return_code: int | None, answer: str, elapsed_time: float,
                     usage: dict, final_output: str, model_reasoning_effort: str | None = None) -> None:
    """Save inferred/normalized benchmark result JSON for a question."""

    execution = {
        "llm": llm,
        "model": model,
        "version": version,
        "timestamp": timestamp,
        "elapsed_time": round(elapsed_time, 2),
        "return_code": return_code,
    }
    if model_reasoning_effort:
        execution["model_reasoning_effort"] = model_reasoning_effort

    result = {
        "idx": idx,
        "question_id": question_id,
        "status": "error" if answer.startswith("ERROR") else "success",

        # Input
        "input": {
            "question": question,
            "file_paths": file_paths,
            "difficulty": difficulty,
            "prompt": prompt,
        },

        # Execution
        "execution": execution,

        # Output
        "output": {
            "answer": answer,
            "final_output": final_output,
            "raw_stdout_file": os.path.basename(raw_stdout_path) if raw_stdout_path else None,
            "raw_stderr_file": os.path.basename(raw_stderr_path) if raw_stderr_path else None,
        },

        # Usage & Cost
        "usage": {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "cache_creation_tokens": usage.get("cache_creation_tokens", 0),
            "cache_read_tokens": usage.get("cache_read_tokens", 0),
            "cached_tokens": usage.get("cached_tokens", 0),
            "thinking_tokens": usage.get("thinking_tokens", 0),
            "cache_write_input_tokens": usage.get("cache_write_input_tokens", 0),
            "reasoning_output_tokens": usage.get("reasoning_output_tokens", 0),
            "models": usage.get("models", []),
        },
        "cost": {
            "reported_usd": usage.get("reported_cost_usd"),
            "estimated_usd": usage.get("estimated_cost_usd", 0.0),
            "total_usd": usage.get("cost_usd", 0.0),
        },
    }

    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
