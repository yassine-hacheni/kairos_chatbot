import os
import time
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
    """Free/local providers only, called via each provider's official SDK."""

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
        self._client = None  # lazily built per-provider SDK client

    def chat(self, messages, **kwargs):
        system = next((m["content"] for m in messages if m["role"] == "system"), "You are a helpful assistant.")
        convo = [m for m in messages if m["role"] != "system"]
        handler = getattr(self, f"_call_{self.provider}")

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                text = handler(system, convo)
                return {"text": text, "usage": {}}
            except Exception as e:
                status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
                last_error = e
                retryable = status in RETRYABLE_STATUS_CODES or status is None and isinstance(e, (ConnectionError, TimeoutError))
                if not retryable or attempt == self.max_retries:
                    raise
            time.sleep(self.retry_backoff_seconds * (2 ** (attempt - 1)))
        raise last_error  # pragma: no cover

    # ---- Ollama SDK ----
    def _call_ollama(self, system, convo):
        import ollama
        if self._client is None:
            self._client = ollama.Client(host=self.ollama_host)
        r = self._client.chat(model=self.model, messages=[{"role": "system", "content": system}] + convo)
        return r["message"]["content"]

    # ---- Groq SDK ----
    def _call_groq(self, system, convo):
        from groq import Groq
        key = self.api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise EnvironmentError("Missing GROQ_API_KEY.")
        if self._client is None:
            self._client = Groq(api_key=key)
        try:
            r = self._client.chat.completions.create(
                model=self.model, temperature=self.temperature,
                messages=[{"role": "system", "content": system}] + convo,
            )
        except Exception as e:
            if getattr(e, "status_code", None) == 400:
                raise ValueError(f"Groq rejected model '{self.model}' (likely deprecated). See https://console.groq.com/docs/models")
            raise
        return r.choices[0].message.content

    # ---- Google Gemini SDK ----
    def _call_google_free(self, system, convo):
        from google import genai
        from google.genai import types
        key = self.api_key or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise EnvironmentError("Missing GOOGLE_API_KEY.")
        if self._client is None:
            self._client = genai.Client(api_key=key)
        contents = [
            types.Content(role="user" if m["role"] != "assistant" else "model",
                           parts=[types.Part(text=m["content"])])
            for m in convo
        ]
        try:
            r = self._client.models.generate_content(
                model=self.model, contents=contents,
                config=types.GenerateContentConfig(system_instruction=system),
            )
        except Exception as e:
            if getattr(e, "status_code", None) == 404 or "404" in str(e):
                raise ValueError(f"Model '{self.model}' not found. Try 'gemini-2.5-flash'.")
            raise
        return r.text

    # ---- HuggingFace SDK ----
    def _call_huggingface(self, system, convo):
        from huggingface_hub import InferenceClient
        key = self.api_key or os.getenv("HF_API_KEY") or os.getenv("HF_TOKEN")
        if not key:
            raise EnvironmentError("Missing HF_API_KEY / HF_TOKEN.")
        if self._client is None:
            self._client = InferenceClient(api_key=key)
        try:
            r = self._client.chat.completions.create(
                model=self.model, messages=[{"role": "system", "content": system}] + convo,
            )
        except Exception as e:
            if getattr(e, "status_code", None) == 403 or "403" in str(e):
                raise PermissionError("403 from HF. Use a fine-grained token with 'Inference Providers' permission, "
                                       "and accept the model license on huggingface.co if it's gated.")
            raise
        return r.choices[0].message.content
