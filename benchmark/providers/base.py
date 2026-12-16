import os
import subprocess
from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Abstract base class for LLM CLI providers."""

    name: str = ""
    default_model: str = ""
    conda_env: str = ""
    install_url: str = ""

    # Model pricing: provider-specific model pricing maps.
    model_pricing: dict[str, object] = {}

    @abstractmethod
    def build_command(self, model: str, prompt: str, data_dir: str | None = None, permission_mode: str = "skip",
            workspace_dir: str = None, answer_output_path: str | None = None) -> list[str]:
        """Build the CLI command to execute."""
        pass

    @abstractmethod
    def parse_output(self, stdout: str, model: str) -> tuple[str, dict]:
        """
        Parse CLI output and extract trace text and usage info.
        Returns (trace_text, usage_dict).
        usage_dict should contain: input_tokens, output_tokens, cost_usd, model
        """
        pass

    @abstractmethod
    def extract_answer(self, stdout: str, model: str, answer_output_path: str | None = None) -> str:
        """Extract final answer from provider-specific output channels."""
        pass

    @abstractmethod
    def build_test_command(self, model: str) -> list[str]:
        """Build a minimal test command to verify model availability."""
        pass

    def check_model_available(self, model: str, timeout: int = 60, model_reasoning_effort: str | None = None) -> tuple[bool, str]:
        """Test if a model is accessible by sending a minimal prompt.

        Sends a simple test prompt to verify the model is reachable and working.
        Catches API errors, auth issues, Bedrock connectivity problems, rate limits, etc.

        Args:
            model: The model name to test
            timeout: Timeout in seconds for the test
            model_reasoning_effort: Optional reasoning effort setting for supporting models

        Returns:
            (success, message) tuple
        """
        cmd = self.build_test_command(model)
        if self.name == "claude" and cmd and cmd[0] == "claude":
            assert model_reasoning_effort is not None
            cmd = cmd[:1] + ["--effort", model_reasoning_effort] + cmd[1:]
        if self.name == "codex" and len(cmd) >= 2 and cmd[0] == "codex" and cmd[1] == "exec":
            assert model_reasoning_effort is not None
            cmd = cmd[:2] + ["-c", f"model_reasoning_effort={model_reasoning_effort}"] + cmd[2:]

        # Remove CLAUDECODE env var to allow nested sessions
        env = os.environ.copy()
        env.pop("CLAUDECODE", None)

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
            if result.returncode == 0:
                return True, f"Model {model!r} is accessible"

            # Check stderr and stdout for common error patterns
            output = (result.stderr + result.stdout).lower()
            if "not found" in output or "invalid model" in output or "does not exist" in output:
                return False, f"Model {model!r} not found or invalid"
            if "authentication" in output or "unauthorized" in output or "api key" in output:
                return False, f"Authentication error for model {model!r}"
            if "rate limit" in output or "quota" in output:
                return False, f"Rate limit or quota error for model {model!r}"
            if "timeout" in output or "timed out" in output:
                return False, f"API timeout for model {model!r}"

            # Generic failure with truncated error message
            error_msg = (result.stderr or result.stdout or "unknown error")[:200]
            return False, f"Model test failed: {error_msg}"

        except subprocess.TimeoutExpired:
            return False, f"Model {model!r} test timed out after {timeout}s (API may be unreachable)"
        except FileNotFoundError:
            return False, f"CLI {self.name!r} not found"
        except Exception as e:
            return False, f"Error testing model {model!r}: {e}"

    def get_model_pricing(self, model: str) -> tuple[float, float]:
        """Get pricing per 1M tokens (input, output) for a model."""
        if model in self.model_pricing:
            return self.model_pricing[model]
        raise ValueError(
            f"No pricing configured for model {model!r} in provider {self.name!r}. "
            "Add it to model_pricing before running benchmarks."
        )

    def calculate_cost(self, input_tokens: int, output_tokens: int, model: str) -> float:
        """Calculate cost in USD given token counts and model."""
        input_price, output_price = self.get_model_pricing(model)
        cost = (input_tokens * input_price + output_tokens * output_price) / 1_000_000
        return round(cost, 6)
