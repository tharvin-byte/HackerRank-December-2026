"""Gemini API client wrapper with structured JSON outputs, multimodal support, and token accounting.

Secrets policy:
- Reads GEMINI_API_KEY (or GOOGLE_API_KEY) from environment / local .env file.
- Never prints, logs, or serializes API keys.
"""

from __future__ import annotations

import mimetypes
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# Published Gemini API standard pricing per 1M tokens (USD) for cost estimation in usage_report.md.
# Updated transparently from Google AI Studio pricing for gemini-2.5-flash / gemini-2.5-pro.
MODEL_PRICING_PER_1M: Dict[str, Dict[str, float]] = {
    "gemini-4-hydrogen": {"input": 1.50, "cached_input": 0.075, "output": 7.50},
    "gemini-4-neon": {"input": 2.50, "cached_input": 0.25, "output": 15.00},
    "gemini-4-carbon": {"input": 4.00, "cached_input": 0.40, "output": 20.00},
    "gemini-3.8-flash": {"input": 0.75, "cached_input": 0.075, "output": 3.75},
    "gemini-3.6-flash": {"input": 0.30, "cached_input": 0.03, "output": 2.50},
    "gemini-3.5-flash-lite": {"input": 0.15, "cached_input": 0.015, "output": 0.60},
    "gemini-2.5-flash": {"input": 0.30, "cached_input": 0.03, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "cached_input": 0.01, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "cached_input": 0.125, "output": 10.00},
}


@dataclass
class CallUsage:
    provider: str
    model: str
    stage: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "stage": self.stage,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
        }


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
) -> float:
    rates = MODEL_PRICING_PER_1M.get(model, MODEL_PRICING_PER_1M["gemini-3.5-flash-lite"])
    uncached_in = max(0, input_tokens - cached_input_tokens)
    return (
        (uncached_in / 1_000_000.0) * rates["input"]
        + (cached_input_tokens / 1_000_000.0) * rates["cached_input"]
        + (output_tokens / 1_000_000.0) * rates["output"]
    )


def load_api_env(repo_root: Optional[str] = None) -> None:
    """Load local .env if present without overwriting already-exported env vars."""
    candidates = []
    if repo_root:
        candidates.extend([os.path.join(repo_root, ".env"), os.path.join(repo_root, "code", ".env")])
    candidates.append(os.path.join(os.getcwd(), ".env"))
    for path in candidates:
        if os.path.exists(path):
            load_dotenv(path, override=False)


class GeminiStructuredClient:
    """Thin, auditable wrapper around google-genai for text + multimodal structured JSON calls."""

    def __init__(
        self,
        model: Optional[str] = None,
        repo_root: Optional[str] = None,
        max_retries: int = 4,
        rpm: Optional[float] = None,
    ) -> None:
        load_api_env(repo_root)
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.max_retries = max_retries
        env_rpm = os.environ.get("GEMINI_RPM", "").strip()
        self.rpm = rpm if rpm is not None else (float(env_rpm) if env_rpm else 0.0)
        self._min_interval = (60.0 / self.rpm) if self.rpm > 0 else 0.0
        self._rate_lock = threading.Lock()
        self._last_call_ts = 0.0
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key or not api_key.strip():
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=... to your local .env "
                "file (never commit it) or export it in your shell."
            )
        from google import genai  # local import keeps Phase 1 pure stdlib

        self._client = genai.Client(api_key=api_key.strip())

    def _wait_for_rpm_slot(self) -> None:
        if self._min_interval <= 0:
            return
        with self._rate_lock:
            now = time.monotonic()
            wait = self._min_interval - (now - self._last_call_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_call_ts = time.monotonic()

    def _extract_usage(self, response: Any, stage: str) -> CallUsage:
        um = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
        cached_tok = int(getattr(um, "cached_content_token_count", 0) or 0)
        out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
        thoughts_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
        # Gemini bills thinking tokens as output tokens
        billed_out = out_tok + thoughts_tok
        total_tok = int(getattr(um, "total_token_count", 0) or (in_tok + billed_out))
        cost = estimate_cost_usd(self.model, in_tok, cached_tok, billed_out)
        return CallUsage(
            provider="google-gemini",
            model=self.model,
            stage=stage,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            output_tokens=billed_out,
            total_tokens=total_tok,
            estimated_cost_usd=cost,
        )

    def generate_structured(
        self,
        *,
        stage: str,
        system_instruction: str,
        user_prompt: str,
        response_schema: Type[T],
        media_paths: Optional[List[str]] = None,
        temperature: float = 0.0,
    ) -> Tuple[T, CallUsage]:
        """Run a Gemini call returning a validated Pydantic object and exact CallUsage."""
        from google.genai import types

        contents: List[Any] = []
        uploaded_files: List[Any] = []

        try:
            for path in media_paths or []:
                mime, _ = mimetypes.guess_type(path)
                if not mime:
                    mime = "video/mp4" if path.lower().endswith(".mp4") else "image/jpeg"
                size = os.path.getsize(path)
                if size <= 15 * 1024 * 1024:
                    with open(path, "rb") as f:
                        contents.append(types.Part.from_bytes(data=f.read(), mime_type=mime))
                else:
                    up = self._client.files.upload(file=path)
                    while getattr(up, "state", None) and str(up.state).endswith("PROCESSING"):
                        time.sleep(1.5)
                        up = self._client.files.get(name=up.name)
                    uploaded_files.append(up)
                    contents.append(up)

            contents.append(user_prompt)

            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=response_schema,
            )

            last_exc: Optional[Exception] = None
            for attempt in range(self.max_retries):
                try:
                    self._wait_for_rpm_slot()
                    resp = self._client.models.generate_content(
                        model=self.model,
                        contents=contents,
                        config=config,
                    )
                    usage = self._extract_usage(resp, stage)
                    parsed = resp.parsed
                    if parsed is None:
                        parsed = response_schema.model_validate_json(resp.text)
                    return parsed, usage
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc).lower()
                    # Fail fast on daily quota exhaustion instead of sleeping fruitlessly
                    if "per day" in msg or "requestsperday" in msg:
                        raise
                    transient = any(
                        tok in msg
                        for tok in ("429", "resource_exhausted", "quota", "500", "503", "timeout", "unavailable")
                    )
                    if not transient or attempt == self.max_retries - 1:
                        raise
                    time.sleep(min(30.0, 2.0 * (2**attempt)))

            raise RuntimeError(f"Gemini call failed after retries: {last_exc}")
        finally:
            for up in uploaded_files:
                try:
                    self._client.files.delete(name=up.name)
                except Exception:
                    pass
