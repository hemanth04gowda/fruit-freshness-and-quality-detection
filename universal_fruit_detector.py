"""Vision API adapter used by the Streamlit application.

Supports OpenRouter's OpenAI-compatible chat-completions API and the
Google Gemini generateContent API. API keys must be supplied by the caller;
this module never reads or prints secrets.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image


@dataclass
class FruitAnalysis:
    fruit_name: str
    freshness: str
    confidence: float
    visual_reason: str
    is_fruit: bool


_PROMPT = """Inspect the supplied image for fruit identity and visible freshness.
Return ONLY a valid JSON object with these keys:
{
  "is_fruit": true,
  "fruit_name": "Apple",
  "freshness": "Fresh",
  "confidence": 0.0,
  "visual_reason": "Brief explanation based only on visible evidence"
}
Rules:
- is_fruit must be a boolean.
- freshness must be Fresh, Moderate, Rotten, or N/A.
- confidence must be a number from 0.0 to 1.0.
- Do not infer internal spoilage from an external image.
- If the image is not a fruit or cannot be identified, use is_fruit=false,
  fruit_name="Unknown", freshness="N/A".
"""


def _image_data(image: Image.Image) -> tuple[str, str]:
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")
    converted = image.convert("RGB")
    buffer = io.BytesIO()
    converted.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii"), "image/jpeg"


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Vision service did not return a JSON object")
    value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Vision service returned an invalid response")
    return value


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = Request(url, data=body, headers={**headers, "Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=45) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Vision API returned HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Could not connect to the vision API: {exc}") from exc
    if not isinstance(result, dict):
        raise RuntimeError("Vision API returned an unexpected response")
    return result


def _call_openrouter(api_key: str, image_b64: str, mime_type: str) -> str:
    model = os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-flash")
    response = _post_json(
        "https://openrouter.ai/api/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 350,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": _PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}}
                ]
            }]
        },
        {"Authorization": f"Bearer {api_key}", "HTTP-Referer": "https://github.com/hemanth04gowda/fruit-freshness-and-quality-detection", "X-Title": "SmartFruit"}
    )
    return response["choices"][0]["message"]["content"]


def _call_gemini(api_key: str, image_b64: str, mime_type: str) -> str:
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    query = urlencode({"key": api_key})
    response = _post_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?{query}",
        {
            "contents": [{
                "parts": [
                    {"text": _PROMPT},
                    {"inline_data": {"mime_type": mime_type, "data": image_b64}}
                ]
            }],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 350}
        },
        {}
    )
    return response["candidates"][0]["content"]["parts"][0]["text"]


def analyze_fruit(image: Image.Image, api_key: str, provider: str = "openrouter") -> FruitAnalysis:
    """Send a fruit image to the selected vision provider and normalize its result."""
    if not api_key or not api_key.strip():
        raise ValueError("A vision API key is required")
    image_b64, mime_type = _image_data(image)
    provider = provider.strip().lower()
    if provider == "gemini":
        raw_text = _call_gemini(api_key.strip(), image_b64, mime_type)
    elif provider == "openrouter":
        raw_text = _call_openrouter(api_key.strip(), image_b64, mime_type)
    else:
        raise ValueError("provider must be 'openrouter' or 'gemini'")

    data = _extract_json(raw_text)
    raw_is_fruit = data.get("is_fruit", False)
    if isinstance(raw_is_fruit, str):
        is_fruit = raw_is_fruit.strip().lower() in {"true", "yes", "1"}
    else:
        is_fruit = bool(raw_is_fruit)
    fruit_name = str(data.get("fruit_name", "Unknown")).strip() or "Unknown"
    freshness = str(data.get("freshness", "N/A")).strip().title()
    if freshness not in {"Fresh", "Moderate", "Rotten", "N/A"}:
        freshness = "N/A"
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence > 1.0 and confidence <= 100.0:
        confidence /= 100.0
    confidence = max(0.0, min(1.0, confidence))
    reason = str(data.get("visual_reason", "No visual explanation was provided.")).strip()
    if not is_fruit:
        fruit_name, freshness = "Unknown", "N/A"
    return FruitAnalysis(fruit_name, freshness, confidence, reason, is_fruit)


__all__ = ["FruitAnalysis", "analyze_fruit"]
