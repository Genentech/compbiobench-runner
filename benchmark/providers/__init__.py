from benchmark.providers.claude import ClaudeProvider
from benchmark.providers.codex import CodexProvider
from benchmark.providers.gemini import GeminiProvider
from benchmark.providers.base import LLMProvider

# Provider registry
LLM_PROVIDERS: dict[str, LLMProvider] = {
    "claude": ClaudeProvider(),
    "codex": CodexProvider(),
    "gemini": GeminiProvider(),
}

def get_provider(llm: str) -> LLMProvider:
    """Get the native CLI provider by name."""
    if llm not in LLM_PROVIDERS:
        raise ValueError(f"Unknown LLM: {llm}. Available: {list(LLM_PROVIDERS.keys())}")
    return LLM_PROVIDERS[llm]
