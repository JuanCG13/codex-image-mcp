"""Image generation through the OpenRouter images API (POST /api/v1/images).

Billed per image to the OpenRouter account whose key is in $OPENROUTER_API_KEY.
The key is only sent to OpenRouter, in the Authorization header.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "black-forest-labs/flux-3-image-klein"
MAX_REFERENCES = 10


class OpenRouterError(RuntimeError):
    """Raised when OpenRouter cannot produce the requested image."""


def base_url() -> str:
    return os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")


def default_model() -> str:
    return os.environ.get("OPENROUTER_IMAGE_MODEL") or DEFAULT_MODEL


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise OpenRouterError("OPENROUTER_API_KEY is not set; add it to the MCP server's "
                              "environment to use provider=openrouter")
    return key


def _data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def generate(prompt: str, refs: list[Path], model: str | None = None,
             aspect_ratio: str | None = None, resolution: str | None = None,
             seed: int | None = None, timeout: int = 300) -> tuple[bytes, dict]:
    """Generate one image; returns its bytes and OpenRouter's usage (with cost in USD)."""
    if len(refs) > MAX_REFERENCES:
        raise OpenRouterError(f"at most {MAX_REFERENCES} reference images, got {len(refs)}")
    body: dict = {"model": model or default_model(), "prompt": prompt, "n": 1,
                  "output_format": "png", "response_format": "b64_json"}
    if refs:
        body["input_references"] = [{"type": "image_url", "image_url": {"url": _data_url(r)}}
                                    for r in refs]
    for name, value in (("aspect_ratio", aspect_ratio), ("resolution", resolution), ("seed", seed)):
        if value is not None:
            body[name] = value
    req = urllib.request.Request(
        base_url() + "/images", data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json",
                 "X-Title": "codex-image-mcp"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as e:
        raise OpenRouterError(f"OpenRouter returned HTTP {e.code}: {_error_message(e)}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise OpenRouterError(f"could not reach OpenRouter: {getattr(e, 'reason', e)}") from e
    except json.JSONDecodeError as e:
        raise OpenRouterError("OpenRouter answered with something that is not JSON") from e
    items = payload.get("data") or []
    if not items or not items[0].get("b64_json"):
        raise OpenRouterError(f"OpenRouter returned no image: {json.dumps(payload)[:300]}")
    try:
        data = base64.b64decode(items[0]["b64_json"])
    except ValueError as e:
        raise OpenRouterError("OpenRouter returned an image that is not valid base64") from e
    return data, payload.get("usage") or {}


def _error_message(e: urllib.error.HTTPError) -> str:
    try:
        body = json.loads(e.read() or b"{}")
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        return str(error) if error else json.dumps(body)[:300]
    except (ValueError, OSError):
        return e.reason or "no detail"
