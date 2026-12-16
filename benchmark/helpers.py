import logging
import os
import shutil

import pandas as pd

from benchmark.core.trace import parse_jsonl_events


def safe_question_id(question_id: str) -> str:
    return question_id.replace('/', '_').replace(' ', '_')[:50]


def copy_files_to_workspace(file_paths: str | None, workspace_dir: str, logger: logging.Logger) -> list[str]:
    """Copy files/dirs to workspace root using only their basename.

    Args:
        file_paths: Comma-separated list of absolute paths to files/dirs
        workspace_dir: Target workspace directory
        logger: Logger instance for messages

    Returns:
        List of workspace-relative paths (e.g., ["file1.vcf", "genome/"])
    """
    if not file_paths:
        return []

    workspace_paths = []
    for path in file_paths.split(','):
        path = path.strip()
        if not path:
            continue
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required file not found: {path}")

        name = os.path.basename(path)
        dest_path = os.path.join(workspace_dir, name)

        if os.path.isfile(path):
            shutil.copy2(path, dest_path)
            workspace_paths.append(name)
        elif os.path.isdir(path):
            shutil.copytree(path, dest_path, dirs_exist_ok=True)
            workspace_paths.append(name)

    return workspace_paths


def parse_answer(text: str) -> str:
    """Parse a final answer text by stripping surrounding whitespace."""
    if text is None:
        return "ERROR: empty answer"
    answer = str(text).strip()
    return answer if answer else "ERROR: empty answer"


def extract_last_non_empty_line(text: str | None) -> str:
    """Return the last non-empty stripped line from text, or empty string."""
    if text is None:
        return ""
    last_non_empty_line = ""
    for line in str(text).splitlines():
        stripped = line.strip()
        if stripped:
            last_non_empty_line = stripped
    return last_non_empty_line


def get_last_claude_result_payload(stdout: str) -> tuple[bool, str]:
    """Return (saw_result_event, last_result_payload) from Claude stream-json output."""
    saw_result_event = False
    final_result = ""
    for event, _ in parse_jsonl_events(stdout):
        if event.get("type") != "result":
            continue
        saw_result_event = True
        value = event.get("result", "")
        if isinstance(value, str):
            final_result = value
        elif value is None:
            final_result = ""
        else:
            final_result = str(value)
    return saw_result_event, final_result


def read_answer_file(answer_file: str) -> str:
    """Read answer text from a provider output file."""
    if not answer_file or not os.path.exists(answer_file):
        return "ERROR: missing answer file"
    try:
        with open(answer_file, encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        return f"ERROR: failed to read answer file ({e})"
    return parse_answer(content)


def read_answer_file_raw(answer_file: str | None) -> str:
    """Read raw answer file content; return empty string if unavailable."""
    if not answer_file or not os.path.exists(answer_file):
        return ""
    try:
        with open(answer_file, encoding='utf-8') as f:
            return f.read()
    except Exception:
        return ""


def validate_csv(df: pd.DataFrame, required_columns: list[str]) -> tuple[bool, str]:
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        return False, f"Missing columns: {', '.join(missing)}"
    return True, ""
