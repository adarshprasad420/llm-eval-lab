"""Model adapters.

Every adapter exposes one method: ``generate(prompt, system=None) -> str``.
Only the standard library is used, so the project installs with zero dependencies.

Spec strings (used on the CLI):
    ollama:<model>           local Ollama server (free), e.g. ollama:llama3.2
    openai:<model>           any OpenAI-compatible /v1/chat/completions endpoint
                             (OpenAI, Groq, Together, vLLM, LM Studio...).
                             Env: OPENAI_API_KEY, OPENAI_BASE_URL
    anthropic:<model>        Anthropic Messages API. Env: ANTHROPIC_API_KEY
    scripted:<path.json>     replays canned answers; used for tests and dry runs
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field


class ModelError(RuntimeError):
    """Raised when a model call fails (network, auth, bad response)."""


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:500]
        raise ModelError(f"HTTP {e.code} from {url}: {body}") from e
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        raise ModelError(f"request to {url} failed: {e}") from e


@dataclass
class Model:
    name: str
    temperature: float = 0.7
    max_tokens: int = 1024
    timeout: float = 120.0

    @property
    def spec(self) -> str:
        return self.name

    def generate(self, prompt: str, system: str | None = None) -> str:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class OllamaModel(Model):
    base_url: str = field(default_factory=lambda: os.environ.get("OLLAMA_HOST", "http://localhost:11434"))

    @property
    def spec(self) -> str:
        return f"ollama:{self.name}"

    def generate(self, prompt: str, system: str | None = None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        out = _post_json(
            f"{self.base_url.rstrip('/')}/api/chat",
            {"model": self.name, "messages": messages, "stream": False,
             "options": {"temperature": self.temperature, "num_predict": self.max_tokens}},
            {}, self.timeout,
        )
        try:
            return out["message"]["content"]
        except (KeyError, TypeError) as e:
            raise ModelError(f"unexpected Ollama response: {str(out)[:300]}") from e


@dataclass
class OpenAICompatModel(Model):
    base_url: str = field(default_factory=lambda: os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""))

    @property
    def spec(self) -> str:
        return f"openai:{self.name}"

    def generate(self, prompt: str, system: str | None = None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        out = _post_json(
            f"{self.base_url.rstrip('/')}/chat/completions",
            {"model": self.name, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens},
            headers, self.timeout,
        )
        try:
            return out["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise ModelError(f"unexpected response: {str(out)[:300]}") from e


@dataclass
class AnthropicModel(Model):
    api_key: str = field(default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY", ""))

    @property
    def spec(self) -> str:
        return f"anthropic:{self.name}"

    def generate(self, prompt: str, system: str | None = None) -> str:
        if not self.api_key:
            raise ModelError("ANTHROPIC_API_KEY is not set")
        payload = {"model": self.name, "max_tokens": self.max_tokens, "temperature": self.temperature,
                   "messages": [{"role": "user", "content": prompt}]}
        if system:
            payload["system"] = system
        out = _post_json("https://api.anthropic.com/v1/messages", payload,
                         {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}, self.timeout)
        try:
            return "".join(b.get("text", "") for b in out["content"] if b.get("type") == "text")
        except (KeyError, TypeError) as e:
            raise ModelError(f"unexpected response: {str(out)[:300]}") from e


@dataclass
class ScriptedModel(Model):
    """Replays canned answers: {task_id: answer} or {task_id: [answer per sample]}.

    Lets the whole pipeline run offline (tests, CI, dry runs) with no API key.
    """
    answers: dict = field(default_factory=dict)

    @property
    def spec(self) -> str:
        return f"scripted:{self.name}"

    def generate(self, prompt: str, system: str | None = None,
                 task_id: str | None = None, sample: int = 0) -> str:
        if task_id is None or task_id not in self.answers:
            return ""
        ans = self.answers[task_id]
        if isinstance(ans, list):
            return ans[sample % len(ans)]
        return ans


def load_model(spec: str, temperature: float = 0.7, max_tokens: int = 1024) -> Model:
    provider, _, name = spec.partition(":")
    if not name:
        raise ValueError(f"model spec must look like provider:name, got {spec!r}")
    kw = {"temperature": temperature, "max_tokens": max_tokens}
    if provider == "ollama":
        return OllamaModel(name, **kw)
    if provider == "openai":
        return OpenAICompatModel(name, **kw)
    if provider == "anthropic":
        return AnthropicModel(name, **kw)
    if provider == "scripted":
        with open(name) as f:
            return ScriptedModel(os.path.splitext(os.path.basename(name))[0], answers=json.load(f), **kw)
    raise ValueError(f"unknown provider {provider!r} (use ollama, openai, anthropic or scripted)")
