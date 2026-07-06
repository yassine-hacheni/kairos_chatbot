import os
import time
import requests
from .base import BaseLLM
from . import llm_registry

MODEL_MAP = {
    "llama3": "ollama", "llama3.1": "ollama", "mistral": "ollama",
    "phi3": "ollama", "gemma2": "ollama", "qwen2": "ollama", "codellama": "ollama",
    "openai/gpt-oss-20b": "groq", "openai/gpt-oss-120b": "groq",
    "llama-3.3-70b-versatile": "groq", "qwen/qwen3.6-27b": "groq",
    "gemini-2.5-flash": "google_free", "gemini-2.5-flash-lite": "google_free",
    "gemini-2.5-pro": "google_free", "gemini-2.0-flash": "google_free",
    "Qwen/Qwen2.5-7B-Instruct": "huggingface", "microsoft/Phi-3.5-mini-instruct": "huggingface",
}

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@llm_registry.register("local")
class LocalLLM(BaseLLM):
    """Free/local providers only: Ollama, Groq, Gemini free tier, HuggingFace."""

    def __init__(self, model, temperature=0.7, max_tokens=1024, api_key_env=None,
                 ollama_host="http://localhost:11434", max_retries=8, retry_backoff_seconds=1.5, **_):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.ollama_host = ollama_host
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.provider = MODEL_MAP.get(model)
        if not self.provider:
            raise ValueError(f"Unknown/unsupported free model '{model}'. Add it to MODEL_MAP.")
        self.api_key = os.getenv(api_key_env) if api_key_env else None

    def chat(self, messages, **kwargs):
        system = next((m["content"] for m in messages if m["role"] == "system"), "You are a helpful assistant.")
        convo = [m for m in messages if m["role"] != "system"]
        handler = getattr(self, f"_call_{self.provider}")

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                text = handler(system, convo)
                return {"text": text, "usage": {}}
            except requests.exceptions.HTTPError as e:
                status = e.response.status_code if e.response is not None else None
                last_error = e
                if status not in RETRYABLE_STATUS_CODES or attempt == self.max_retries:
                    raise
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                last_error = e
                if attempt == self.max_retries:
                    raise
            wait = self.retry_backoff_seconds * (2 ** (attempt - 1))
            time.sleep(wait)
        raise last_error  # pragma: no cover — loop always returns or raises above

    def _call_ollama(self, system, convo):
        payload = {"model": self.model, "messages": [{"role": "system", "content": system}] + convo, "stream": False}
        r = requests.post(f"{self.ollama_host}/api/chat", json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def _call_groq(self, system, convo):
        key = self.api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise EnvironmentError("Missing GROQ_API_KEY.")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        payload = {"model": self.model, "messages": [{"role": "system", "content": system}] + convo,
                   "temperature": self.temperature}
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, timeout=60)
        if r.status_code == 400:
            raise ValueError(f"Groq rejected model '{self.model}' (likely deprecated). See https://console.groq.com/docs/models")
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def _call_google_free(self, system, convo):
        key = self.api_key or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise EnvironmentError("Missing GOOGLE_API_KEY.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": key}
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user" if m["role"] != "assistant" else "model", "parts": [{"text": m["content"]}]} for m in convo],
        }
        r = requests.post(url, headers=headers, json=payload, timeout=60)
        if r.status_code == 404:
            raise ValueError(f"Model '{self.model}' not found. Try 'gemini-2.5-flash'.")
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]

    def _call_huggingface(self, system, convo):
        key = self.api_key or os.getenv("HF_API_KEY") or os.getenv("HF_TOKEN")
        if not key:
            raise EnvironmentError("Missing HF_API_KEY / HF_TOKEN.")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        payload = {"model": self.model, "messages": [{"role": "system", "content": system}] + convo}
        r = requests.post("https://router.huggingface.co/v1/chat/completions", headers=headers, json=payload, timeout=60)
        if r.status_code == 403:
            raise PermissionError("403 from HF router. Use a fine-grained token with 'Inference Providers' permission, "
                                   "and accept the model license on huggingface.co if it's gated.")
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
