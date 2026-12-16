import json
import logging
import os
import signal
import subprocess
import time
import threading

from benchmark.core.shutdown import (
    is_shutdown_requested, register_process, unregister_process,
)


# Path to the compbio environment file (go up from benchmark/core/ to repo root)
COMPBIO_ENV_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "environment.yml",
)

# Base environment name (created once, cloned for each question)
BASE_ENV_NAME = "compbio-benchmark"


def has_mamba() -> bool:
    """Check if mamba is available."""
    try:
        result = subprocess.run(["which", "mamba"], capture_output=True, text=True, timeout=5)
        return result.returncode == 0
    except Exception:
        return False


# Cache mamba availability
_HAS_MAMBA: bool | None = None


def use_mamba() -> bool:
    """Check if we should use mamba (cached)."""
    global _HAS_MAMBA
    if _HAS_MAMBA is None:
        _HAS_MAMBA = has_mamba()
    return _HAS_MAMBA


def ensure_base_conda_env(logger: logging.Logger) -> bool:
    """Ensure the base compbio conda environment exists. Creates it from environment.yml if needed.

    Uses mamba for env creation if available (much faster dependency solving).
    """
    try:
        # Check if base env already exists
        result = subprocess.run(
            ["conda", "env", "list", "--json"],
            capture_output=True,
            text=True,
            timeout=30
        )
        if result.returncode == 0:
            env_data = json.loads(result.stdout)
            env_names = [os.path.basename(e) for e in env_data.get("envs", [])]
            if BASE_ENV_NAME in env_names:
                logger.debug(f"Base environment '{BASE_ENV_NAME}' already exists")
                return True

        # Create base environment from file - try mamba first, fall back to conda
        if not os.path.exists(COMPBIO_ENV_FILE):
            logger.error(f"Environment file not found: {COMPBIO_ENV_FILE}")
            return False

        for cmd in (["mamba"] if use_mamba() else []) + ["conda"]:
            logger.info(f"Creating base environment '{BASE_ENV_NAME}' from {COMPBIO_ENV_FILE} (using {cmd})...")
            result = subprocess.run(
                [cmd, "env", "create", "-f", COMPBIO_ENV_FILE],
                capture_output=True,
                text=True,
                timeout=900  # 15 min for full env creation
            )
            if result.returncode == 0:
                break
            logger.warning(f"{cmd} failed: {result.stderr[:500]}")

        if result.returncode != 0:
            logger.error("Failed to create base conda env with all methods")
            return False

        logger.info(f"Base environment '{BASE_ENV_NAME}' created successfully")
        return True
    except subprocess.TimeoutExpired:
        logger.error("Timeout creating base conda environment")
        return False
    except Exception as e:
        logger.error(f"Error creating base conda env: {e}")
        return False


def clone_conda_env(clone_name: str, logger: logging.Logger) -> bool:
    """Clone the base compbio environment for a question.

    Always uses conda for cloning since mamba doesn't support --clone.
    Uses CONDA_NO_PLUGINS=true to avoid plugin conflicts in parallel execution.
    """
    try:
        logger.debug(f"Cloning '{BASE_ENV_NAME}' -> '{clone_name}'")
        env = os.environ.copy()
        env["CONDA_NO_PLUGINS"] = "true"
        result = subprocess.run(
            ["conda", "create", "-n", clone_name, "--clone", BASE_ENV_NAME, "-q", "-y"],
            capture_output=True,
            text=True,
            timeout=300,  # 5 min for clone
            env=env
        )
        if result.returncode != 0:
            logger.error(f"Failed to clone conda env: {result.stderr[:500]}")
            return False
        logger.debug(f"Cloned environment: {clone_name}")
        return True
    except subprocess.TimeoutExpired:
        logger.error("Timeout cloning conda env")
        return False
    except Exception as e:
        logger.error(f"Error cloning conda env: {e}")
        return False


def cleanup_conda_env(env_name: str, logger: logging.Logger) -> None:
    """Remove a conda environment."""
    try:
        logger.debug(f"Removing conda env: {env_name}")
        subprocess.run(
            ["conda", "env", "remove", "-n", env_name, "-y", "-q"],
            capture_output=True,
            timeout=60
        )
    except Exception as e:
        logger.warning(f"Failed to cleanup conda env {env_name}: {e}")


def execute_llm_process(
    cmd: list[str],
    work_dir: str,
    timeout_seconds: int,
    question_id: str,
    logger: logging.Logger,
    conda_env: str | None = None
) -> tuple[str, str, int | None, float]:
    """Execute LLM process with optional conda environment. Returns (stdout, stderr, return_code, elapsed_time)."""
    # Check if shutdown was requested before starting
    if is_shutdown_requested():
        raise InterruptedError("Shutdown requested")

    start_time = time.time()
    stdout_lines, stderr_lines = [], []

    def read_stream(stream, lines_list, stream_name):
        try:
            for line in iter(stream.readline, ''):
                if line:
                    lines_list.append(line)
                    logger.debug(f"[{question_id}] [{stream_name}] {line.rstrip()}")
        except Exception as e:
            logger.error(f"[{question_id}] Error reading {stream_name}: {e}")
        finally:
            stream.close()

    # Create environment without CLAUDECODE to allow nested Claude Code sessions
    env = os.environ.copy()
    env.pop("CLAUDECODE", None)  # Remove to prevent "nested session" error

    # Wrap command with conda run if conda_env is specified
    if conda_env:
        # Use --live-stream to preserve PATH and allow access to system node/CLIs
        # The cloned env provides Python isolation while the CLI tools remain accessible
        cmd = ["conda", "run", "-n", conda_env, "--live-stream"] + cmd
        logger.debug(f"[{question_id}] Using conda env: {conda_env}")

    # Start process in its own process group so we can kill all children
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, cwd=work_dir, bufsize=1, env=env,
                               start_new_session=True)

    # Register process for cleanup on shutdown
    register_process(process)

    stdout_thread = threading.Thread(target=read_stream, args=(process.stdout, stdout_lines, "stdout"))
    stderr_thread = threading.Thread(target=read_stream, args=(process.stderr, stderr_lines, "stderr"))
    stdout_thread.start()
    stderr_thread.start()

    timeout_exc = None
    try:
        return_code = process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as e:
        logger.warning(f"[{question_id}] Timeout after {timeout_seconds}s")
        timeout_exc = e
    finally:
        # ALWAYS kill the process group to reap orphaned background daemons/servers
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass  # Process group already terminated
        process.wait()
        # Unregister process after completion
        unregister_process(process)

    # Because the pipes are explicitly severed by the kill, threads will naturally terminate
    stdout_thread.join(timeout=5)
    stderr_thread.join(timeout=5)

    if timeout_exc:
        timeout_exc.stdout = ''.join(stdout_lines).strip()
        timeout_exc.stderr = ''.join(stderr_lines).strip()
        raise timeout_exc

    return ''.join(stdout_lines).strip(), ''.join(stderr_lines).strip(), return_code, time.time() - start_time
