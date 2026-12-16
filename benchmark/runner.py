import json
import logging
import os
import shutil
import subprocess
import sys
import time
import uuid
import threading
from datetime import datetime

import pandas as pd

from benchmark.core.shutdown import (
    is_shutdown_requested, register_conda_env, unregister_conda_env,
)
from benchmark.core.process import (
    clone_conda_env, cleanup_conda_env, execute_llm_process,
)
from benchmark.helpers import (
    safe_question_id, copy_files_to_workspace,
    get_last_claude_result_payload, extract_last_non_empty_line, read_answer_file_raw,
)
from benchmark.output import (
    save_prompt_md, save_trace_md, save_raw_output_files, save_result_json,
)
from benchmark.providers import get_provider, LLM_PROVIDERS


# ============================================================================
# LOGGING
# ============================================================================

def setup_logging(run_dir: str, llm: str, model: str) -> logging.Logger:
    """Set up logging to both console and file."""
    logger = logging.getLogger(f"benchmark_{llm}_{model}")
    logger.setLevel(logging.DEBUG)
    logger.handlers = []

    file_handler = logging.FileHandler(os.path.join(run_dir, "benchmark.log"), mode='a', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)-8s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(console_handler)

    return logger


# ============================================================================
# PROMPT GENERATION
# ============================================================================

def generate_prompt(question: str, file_paths: str | None, workspace_file_paths: list[str] | None, timeout_minutes: int = 60) -> str:
    """Generate a standardized prompt for all LLMs."""
    prompt_parts = [f"QUESTION: {question}"]

    # Update FILES section to use workspace paths
    if workspace_file_paths and len(workspace_file_paths) > 0:
        paths_str = ', '.join(workspace_file_paths)
        prompt_parts.extend([
            "",
            f"FILES: {paths_str}",
            "",
            "Note: All files are located in your current working directory (workspace)."
        ])

    prompt_parts.extend([
        "",
        "INSTRUCTIONS:",
        f"- You have {timeout_minutes} minutes to complete this task",
        "- Do not read/access any other files outside the workspace.",
        "- Get any files or tools you need from the internet.",
        "- You are free to modify the current conda environment as needed.",
        "- Keep all scripts and intermediate data in the workspace only.",
        "",
        "OUTPUT CONTRACT (IMPORTANT):",
        "- Your final response will be graded by exact string match.",
        "- Return EXACTLY ONE LINE containing **ONLY** the final answer in the format required by the question.",
        "- Do NOT include any explanation, reasoning, labels, prefixes, markdown, code fences, citations, or extra whitespace lines.",
        "- Any extra text before or after the answer is incorrect.",
        "- Before sending your final response, verify it is exactly one line and nothing else.",
        ""
    ])
    return "\n".join(prompt_parts)


# ============================================================================
# LLM UTILITIES
# ============================================================================

def check_llm_installed(llm: str) -> tuple[bool, str, str]:
    """Check if an LLM CLI is installed. Returns (is_installed, message, version)."""
    if llm not in LLM_PROVIDERS:
        return False, f"Unknown LLM: {llm}", ""
    provider = get_provider(llm)
    try:
        result = subprocess.run(["which", llm], capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            return False, f"'{llm}' not found in PATH. Install: {provider.install_url}", ""
        cli_path = result.stdout.strip()
        result = subprocess.run([llm, "--version"], capture_output=True, text=True, timeout=10)
        version = result.stdout.strip().split('\n')[0] if result.stdout else "unknown"
        return True, f"'{llm}' at {cli_path}", version
    except Exception as e:
        return False, f"Error checking '{llm}': {e}", ""


def get_default_model(llm: str) -> str:
    """Get default model for an LLM provider."""
    return get_provider(llm).default_model


def get_conda_env(llm: str) -> str:
    """Get default conda environment for an LLM."""
    return get_provider(llm).conda_env


def get_cli_path(llm: str) -> str:
    """Get the full path to the CLI executable."""
    result = subprocess.run(["which", llm], capture_output=True, text=True, timeout=5)
    if result.returncode == 0:
        return result.stdout.strip()
    return llm  # Fall back to just the command name


def build_llm_command(llm: str, model: str, prompt: str, data_dir: str | None = None,
        permission_mode: str = "skip", workspace_dir: str = None,
        model_reasoning_effort: str | None = None, answer_output_path: str | None = None) -> list[str]:
    """Build command for LLM CLI execution with full CLI path."""
    provider = get_provider(llm)
    cmd = provider.build_command(
        model=model, prompt=prompt, data_dir=data_dir, permission_mode=permission_mode,
        workspace_dir=workspace_dir, answer_output_path=answer_output_path,
    )
    if llm == "claude" and cmd and cmd[0] == "claude":
        assert model_reasoning_effort is not None
        cmd = cmd[:1] + ["--effort", model_reasoning_effort] + cmd[1:]
    if llm == "codex" and len(cmd) >= 2 and cmd[0] == "codex" and cmd[1] == "exec":
        assert model_reasoning_effort is not None
        cmd = cmd[:2] + ["-c", f"model_reasoning_effort={model_reasoning_effort}"] + cmd[2:]

    # Use the system CLI inside cloned Conda environments.
    cli_path = get_cli_path(llm)
    if cmd and cmd[0] == llm:
        cmd[0] = cli_path

    return cmd


# ============================================================================
# QUESTION RUNNER
# ============================================================================

def run_question(idx: int, row: pd.Series, llm: str, model: str, timeout_seconds: int,
                 run_dir: str, llm_version: str, date_run: str,
                 model_reasoning_effort: str | None, progress_state: dict, logger: logging.Logger,
                 keep_envs: bool = False, permission_mode: str = "skip",
                 reset_workspace: bool = False) -> tuple:
    """Run a single question through an LLM CLI."""
    # Check if shutdown was requested before starting
    if is_shutdown_requested():
        return idx, "ERROR: shutdown requested", 0.0

    question_id = row['question_id']
    question = row['question']
    file_paths = row.get('file_paths') if pd.notna(row.get('file_paths')) else None
    difficulty = str(row.get('difficulty', 'N/A'))

    timeout_minutes = timeout_seconds // 60
    safe_qid = safe_question_id(question_id)

    # Create question directory
    question_dir = os.path.join(run_dir, "questions", safe_qid)
    os.makedirs(question_dir, exist_ok=True)

    # File paths within question directory
    prompt_path = os.path.join(question_dir, "prompt.md")
    trace_path = os.path.join(question_dir, "trace.md")
    result_path = os.path.join(question_dir, "result.json")
    raw_stdout_path = os.path.join(question_dir, "raw_stdout.jsonl")
    raw_stderr_path = os.path.join(question_dir, "raw_stderr.txt")
    work_dir = os.path.join(question_dir, "workspace")
    answer_file = os.path.abspath(os.path.join(work_dir, "answer.txt")) if llm == "codex" else None
    if reset_workspace and os.path.exists(work_dir):
        logger.debug(f"[{question_id}] Resetting workspace for resume: {work_dir}")
        shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)
    if answer_file and os.path.exists(answer_file):
        os.remove(answer_file)

    # Copy files to workspace BEFORE generating prompt
    workspace_file_paths = copy_files_to_workspace(file_paths, work_dir, logger)

    # Generate prompt with workspace-relative paths
    prompt = generate_prompt(question, file_paths, workspace_file_paths, timeout_minutes)

    # Save prompt
    save_prompt_md(prompt_path, question_id, model, timeout_minutes, difficulty, file_paths, workspace_file_paths, prompt)

    # Build command - NO LONGER passing data_dir
    cmd = build_llm_command(
        llm, model, prompt, None, permission_mode, work_dir,
        model_reasoning_effort=model_reasoning_effort,
        answer_output_path=answer_file,
    )
    run_timestamp = datetime.now().isoformat()

    logger.debug(f"{'='*80}\nSTARTING: {question_id} | Index: {idx}\n{'='*80}")

    # Clone conda environment for this question (use UUID suffix for uniqueness in parallel runs)
    conda_env = f"benchmark_{llm}_{safe_qid}_{uuid.uuid4().hex[:8]}"
    # Register for cleanup on shutdown
    register_conda_env(conda_env)
    if not clone_conda_env(conda_env, logger):
        logger.error(f"[{question_id}] Failed to clone conda environment")
        # Record failure and return
        answer = "ERROR: conda clone failed"
        usage = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "model": model}
        save_trace_md(trace_path, question_id, llm, model, run_timestamp, 0.0, None,
                      answer, "", usage, "conda clone failed")
        save_raw_output_files(raw_stdout_path, raw_stderr_path, "", "conda clone failed")
        save_result_json(result_path, raw_stdout_path, raw_stderr_path,
                         idx, question_id, question, file_paths, difficulty, prompt,
                         llm, model, llm_version, run_timestamp, None, answer, 0.0, usage, "",
                         model_reasoning_effort=model_reasoning_effort)
        with progress_state['lock']:
            progress_state['completed'] += 1
            progress_state['errors'] += 1
            logger.info(f"[{progress_state['completed']:3d}/{progress_state['total']}] "
                        f"{question_id[:30]:<30} | D:{difficulty:<3} |     0s |    $0.00 | [ERR] conda clone failed")
        return idx, answer, 0.0

    stdout, stderr, return_code, elapsed_time = "", "", None, 0.0
    usage = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "model": model}
    result_text, answer = "", ""
    extraction_debug: dict[str, str] | None = None
    final_output = ""

    try:
        stdout, stderr, return_code, elapsed_time = execute_llm_process(
            cmd, work_dir, timeout_seconds, question_id, logger, conda_env
        )

        # Parse LLM output into trace + usage, then extract answer via provider-specific channel.
        provider = get_provider(llm)
        result_text, usage = provider.parse_output(stdout, model)
        answer = provider.extract_answer(stdout, model, answer_file)
        if llm == "claude":
            _, full_result_payload = get_last_claude_result_payload(stdout)
            final_output = full_result_payload
            extraction_debug = {
                "full_result_payload": full_result_payload,
                "extracted_last_non_empty_line": extract_last_non_empty_line(full_result_payload),
            }
        elif llm == "codex":
            final_output = read_answer_file_raw(answer_file)
        elif llm == "gemini":
            final_output = answer
        if answer.startswith("ERROR:"):
            logger.warning(f"[{question_id}] Answer extraction issue: {answer}")

    except subprocess.TimeoutExpired as e:
        elapsed_time, answer = float(timeout_seconds), "ERROR: timeout"
        stdout = e.stdout or ""
        stderr = e.stderr or ""
        result_text = stdout  # Preserve any partial output
        stderr += f"\n\nTIMEOUT after {timeout_seconds}s"

    except ValueError as e:
        # Pricing config mismatches are fatal and should stop the whole run.
        if "No pricing configured for model" in str(e):
            logger.error(f"[{question_id}] Fatal pricing configuration error: {e}")
            raise
        answer = f"ERROR: {e}"
        result_text = stdout  # Preserve any partial output
        logger.exception(f"[{question_id}] ValueError: {e}")
        stderr += f"\n\nVALUE_ERROR: {e}"

    except NotImplementedError as e:
        answer = f"ERROR: {e}"
        logger.warning(f"[{question_id}] {answer}")
        stderr += f"\n\nNOT_IMPLEMENTED: {e}"

    except Exception as e:
        answer = f"ERROR: {e}"
        result_text = stdout  # Preserve any partial output
        logger.exception(f"[{question_id}] Exception: {e}")
        stderr += f"\n\nEXCEPTION: {e}"

    finally:
        # Cleanup cloned conda environment unless keeping for debugging
        if conda_env and not keep_envs:
            cleanup_conda_env(conda_env, logger)
        # Unregister from shutdown cleanup (already cleaned or keeping)
        unregister_conda_env(conda_env)

    # Save trace and result (always, even on error)
    save_trace_md(trace_path, question_id, llm, model, run_timestamp, elapsed_time, return_code,
                  answer, result_text, usage, stderr, extraction_debug=extraction_debug)
    save_raw_output_files(raw_stdout_path, raw_stderr_path, stdout, stderr)
    save_result_json(result_path, raw_stdout_path, raw_stderr_path,
                     idx, question_id, question, file_paths, difficulty, prompt,
                     llm, model, llm_version, run_timestamp, return_code, answer, elapsed_time, usage, final_output,
                     model_reasoning_effort=model_reasoning_effort)

    with progress_state['lock']:
        progress_state['completed'] += 1
        progress_state['total_cost'] = progress_state.get('total_cost', 0.0) + usage.get('cost_usd', 0.0)
        is_error = answer.startswith("ERROR")
        progress_state['errors' if is_error else 'successful'] += 1
        status = "ERR" if is_error else "OK"
        cost_str = f"${usage.get('cost_usd', 0):.4f}"
        logger.info(f"[{progress_state['completed']:3d}/{progress_state['total']}] "
                    f"{question_id[:30]:<30} | D:{difficulty:<3} | {elapsed_time:5.0f}s | {cost_str:>8} | [{status}] {str(answer)[:25]}")

    return idx, answer, elapsed_time


# ============================================================================
# RESUME LOGIC
# ============================================================================


def get_questions_to_skip(run_dir: str) -> set[str]:
    """Find completed questions to skip when resuming.

    Returns a set of question_ids (not row indices) to handle CSV changes between runs.
    """
    skip = set()
    questions_dir = os.path.join(run_dir, "questions")
    if not os.path.exists(questions_dir):
        return skip
    for qid_dir in os.listdir(questions_dir):
        result_path = os.path.join(questions_dir, qid_dir, "result.json")
        if not os.path.exists(result_path):
            continue
        try:
            with open(result_path) as fp:
                data = json.load(fp)
            # Skip if completed successfully (not an error)
            # Use question_id instead of idx to handle CSV changes
            if data.get('question_id') and data.get('status') == 'success':
                skip.add(data['question_id'])
        except (json.JSONDecodeError, OSError, KeyError):
            continue
    return skip
