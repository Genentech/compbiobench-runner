import logging
import os
import signal
import subprocess
import sys
import threading


# Global state for tracking running processes and cleanup
_shutdown_requested = False
_active_processes: list[subprocess.Popen] = []
_active_conda_envs: list[str] = []
_process_lock = threading.Lock()


def request_shutdown():
    """Signal that shutdown has been requested."""
    global _shutdown_requested
    _shutdown_requested = True


def is_shutdown_requested() -> bool:
    """Check if shutdown has been requested."""
    return _shutdown_requested


def register_process(proc: subprocess.Popen) -> None:
    """Register a process for cleanup on shutdown."""
    with _process_lock:
        _active_processes.append(proc)


def unregister_process(proc: subprocess.Popen) -> None:
    """Unregister a process after it completes."""
    with _process_lock:
        if proc in _active_processes:
            _active_processes.remove(proc)


def register_conda_env(env_name: str) -> None:
    """Register a conda environment for cleanup on shutdown."""
    with _process_lock:
        _active_conda_envs.append(env_name)


def unregister_conda_env(env_name: str) -> None:
    """Unregister a conda environment after cleanup."""
    with _process_lock:
        if env_name in _active_conda_envs:
            _active_conda_envs.remove(env_name)


def cleanup_all_processes() -> None:
    """Kill all active processes."""
    with _process_lock:
        procs = list(_active_processes)
    for proc in procs:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass


def cleanup_all_conda_envs(logger: logging.Logger | None = None) -> None:
    """Remove all registered conda environments."""
    with _process_lock:
        envs = list(_active_conda_envs)
    for env_name in envs:
        try:
            if logger:
                logger.debug(f"Cleaning up conda env: {env_name}")
            subprocess.run(
                ["conda", "env", "remove", "-n", env_name, "-y", "-q"],
                capture_output=True,
                timeout=60
            )
        except Exception:
            pass


def signal_handler(signum, frame):
    """Handle SIGINT/SIGTERM for graceful shutdown."""
    if is_shutdown_requested():
        # Second signal - force exit
        print("\nForce exit requested. Terminating immediately...")
        sys.exit(1)

    print("\n\nShutdown requested (Ctrl+C). Cleaning up...")
    request_shutdown()

    # Kill all running LLM processes
    cleanup_all_processes()

    # Clean up conda environments
    cleanup_all_conda_envs()

    print("Cleanup complete. Exiting.")
    sys.exit(0)
