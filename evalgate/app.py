from __future__ import annotations

import json
from typing import Any

from .llm import cached_complete
from .models import Case, LLMResponse
from .cache import ResponseCache


class SupportTicketApp:
    """Demo app under test: classify a support ticket and draft a reply."""

    name = "support_ticket"

    def respond(
        self,
        prompt: str,
        case: Case,
        client: Any,
        params: dict[str, Any],
        cache: ResponseCache | None = None,
    ) -> tuple[dict[str, Any], str, LLMResponse]:
        if cache is not None:
            response = cached_complete(client, cache, prompt, case.input, params)
        else:
            response = client.complete(prompt, case.input, params)
        raw = response.text
        try:
            output = json.loads(raw)
        except json.JSONDecodeError:
            output = {}
        if not isinstance(output, dict):
            output = {}
        return output, raw, response
