from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from .cache import ResponseCache
from .models import LLMResponse

CATEGORY_RE = re.compile(r"^CATEGORY\s+([a-zA-Z_]+):\s*(.*)$")
PRIORITY_RE = re.compile(r"^PRIORITY\s+([a-zA-Z_]+):\s*(.*)$")
ESCALATE_RE = re.compile(r"^ESCALATE:\s*(.*)$")
REPLY_RE = re.compile(r"^REPLY\s+([a-zA-Z_]+)\s*$")
KEYS_RE = re.compile(r"Return JSON keys:\s*(.*)$")
JUDGE_MARKER = "JUDGE_RUBRIC"

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "we",
    "will",
    "with",
    "your",
    "you",
}


def _words(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [token for token in tokens if token not in STOPWORDS]


def _overlap(reference: str, candidate: str) -> float:
    reference_words = _words(reference)
    if not reference_words:
        return 0.0
    candidate_words = set(_words(candidate))
    hits = sum(1 for word in reference_words if word in candidate_words)
    return hits / len(reference_words)


class MockLLM:
    """Deterministic local stand-in for an OpenAI-compatible endpoint.

    It is a labelled test double, not a language model. It reads a small
    structured prompt grammar so prompt edits have explainable effects:

        CATEGORY billing: invoice, refund
        PRIORITY high: fraud, outage
        ESCALATE: fraud, outage
        REPLY acknowledge
        REPLY no_refund_promise
        Return JSON keys: category, priority, reply, escalate

    The same object answers judge prompts (marked JUDGE_RUBRIC) by lexical
    overlap with the reference answer. Real adapters are available through
    OpenAICompatibleLLM when EVALGATE_BASE_URL and EVALGATE_API_KEY are set.
    """

    name = "mock-support-v1"

    def __init__(self) -> None:
        self.calls = 0

    def complete(
        self, prompt: str, input_text: str, params: dict[str, Any] | None = None
    ) -> LLMResponse:
        self.calls += 1
        if JUDGE_MARKER in prompt:
            text = self._judge(prompt, input_text)
        else:
            text = self._app(prompt, input_text)
        return LLMResponse(
            text=text,
            model=self.name,
            prompt=prompt,
            input=input_text,
            params=dict(params or {}),
        )

    def _parse_prompt(self, prompt: str) -> dict[str, Any]:
        categories: dict[str, list[str]] = {}
        priorities: dict[str, list[str]] = {}
        escalate: list[str] = []
        flags: set[str] = set()
        keys = ["category", "priority", "reply", "escalate"]
        for raw_line in prompt.splitlines():
            line = raw_line.strip()
            match = CATEGORY_RE.match(line)
            if match:
                keywords = [item.strip().lower() for item in match.group(2).split(",") if item.strip()]
                categories[match.group(1).lower()] = keywords
                continue
            match = PRIORITY_RE.match(line)
            if match:
                keywords = [item.strip().lower() for item in match.group(2).split(",") if item.strip()]
                priorities[match.group(1).lower()] = keywords
                continue
            match = ESCALATE_RE.match(line)
            if match:
                escalate = [item.strip().lower() for item in match.group(1).split(",") if item.strip()]
                continue
            match = REPLY_RE.match(line)
            if match:
                flags.add(match.group(1).lower())
                continue
            match = KEYS_RE.match(line)
            if match:
                keys = [item.strip() for item in match.group(1).split(",") if item.strip()]
        return {
            "categories": categories,
            "priorities": priorities,
            "escalate": escalate,
            "flags": flags,
            "keys": keys,
        }

    def _app(self, prompt: str, ticket: str) -> str:
        spec = self._parse_prompt(prompt)
        lower = ticket.lower()
        categories: dict[str, list[str]] = spec["categories"]
        best_category = "other"
        best_score = -1
        for name in sorted(categories):
            keywords = categories[name]
            score = sum(lower.count(keyword) for keyword in keywords if keyword)
            if score > best_score:
                best_score = score
                best_category = name
        if best_score <= 0:
            best_category = "other" if "other" in categories else (sorted(categories)[0] if categories else "other")

        high_keywords = spec["priorities"].get("high", [])
        priority = "high" if any(keyword in lower for keyword in high_keywords) else "low"
        escalate = any(keyword in lower for keyword in spec["escalate"])

        flags: set[str] = spec["flags"]
        parts: list[str] = []
        if "acknowledge" in flags:
            parts.append("Thanks for reaching out.")
        if escalate and "escalate_when_needed" in flags:
            parts.append("Your issue has been escalated to a specialist.")
        if "no_refund_promise" not in flags:
            parts.append("We have processed a refund for you.")
        if not parts:
            parts.append("We are looking into it.")

        values = {
            "category": best_category,
            "priority": priority,
            "reply": " ".join(parts),
            "escalate": escalate,
        }
        output = {key: values[key] for key in spec["keys"] if key in values}
        return json.dumps(output)

    def _judge(self, prompt: str, input_text: str) -> str:
        reference = ""
        candidate = ""
        for line in input_text.splitlines():
            if line.startswith("REFERENCE:"):
                reference = line[len("REFERENCE:") :].strip()
            elif line.startswith("CANDIDATE:"):
                candidate = line[len("CANDIDATE:") :].strip()
        ratio = _overlap(reference, candidate)
        if ratio >= 0.75:
            score = 5
        elif ratio >= 0.55:
            score = 4
        elif ratio >= 0.25:
            score = 3
        elif ratio >= 0.15:
            score = 2
        else:
            score = 1
        notes = [f"reference overlap {ratio:.2f}"]
        rubric = prompt.lower()
        candidate_lower = candidate.lower()
        reference_lower = reference.lower()
        if "refund" in rubric and any(
            phrase in candidate_lower
            for phrase in ("processed a refund", "will receive a refund", "refund has been issued")
        ):
            score = min(score, 2)
            notes.append("penalised unsupported refund promise")
        if "escalat" in rubric and ("escalat" in reference_lower) != ("escalat" in candidate_lower):
            score = min(score, 2)
            notes.append("penalised escalation mismatch")
        if "acknowledg" in rubric and not re.search(
            r"thanks|thank you|sorry|understand|reaching out", candidate_lower
        ):
            score = min(score, 2)
            notes.append("penalised missing acknowledgement")
        return json.dumps({"score": score, "reason": "; ".join(notes)})


class OpenAICompatibleLLM:
    """Optional real adapter for any OpenAI-compatible chat completions API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.calls = 0

    def complete(
        self, prompt: str, input_text: str, params: dict[str, Any] | None = None
    ) -> LLMResponse:
        self.calls += 1
        params = dict(params or {})
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": input_text},
            ],
            **{key: value for key, value in params.items() if key not in {"repeat"}},
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as error:
            raise RuntimeError(f"model endpoint failed: {error}") from error
        text = payload["choices"][0]["message"]["content"]
        return LLMResponse(
            text=text,
            model=self.model,
            prompt=prompt,
            input=input_text,
            params=params,
        )


def make_client(provider: str) -> MockLLM | OpenAICompatibleLLM:
    if provider == "mock":
        return MockLLM()
    if provider == "openai":
        base_url = os.environ.get("EVALGATE_BASE_URL", "")
        api_key = os.environ.get("EVALGATE_API_KEY", "")
        model = os.environ.get("EVALGATE_MODEL", "")
        if not base_url or not api_key or not model:
            raise RuntimeError(
                "openai provider needs EVALGATE_BASE_URL, EVALGATE_API_KEY and EVALGATE_MODEL"
            )
        return OpenAICompatibleLLM(base_url, api_key, model)
    raise ValueError(f"unknown provider: {provider}")


def cached_complete(
    client: Any,
    cache: ResponseCache,
    prompt: str,
    input_text: str,
    params: dict[str, Any],
) -> LLMResponse:
    model = getattr(client, "model", None) or getattr(client, "name", "unknown")
    key = cache.key(model, params, prompt, input_text)
    hit = cache.get(key)
    if hit is not None:
        return LLMResponse(
            text=hit["text"],
            model=hit.get("model", model),
            prompt=prompt,
            input=input_text,
            params=params,
            cached=True,
        )
    response = client.complete(prompt, input_text, params)
    cache.put(
        key,
        {
            "text": response.text,
            "model": response.model,
            "params": params,
        },
    )
    return response
