"""Optional LLM enrichment (off by default).

Produces ``scenario`` records: the model writes a short fact pattern and a
reference answer grounded in one provision. It needs the ``llm`` extra
(``litellm``) and an explicit model name; nothing here runs unless a caller
asks for it. Unit tests inject a fake ``completion``; the optional integration
test uses real LiteLLM against a loopback server with outside sockets blocked.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from regllm.errors import RegllmError
from regllm.generate.templates import SYSTEM_PROMPT
from regllm.schema import Provision, Record, make_record_id

Completion = Callable[..., Any]

PROMPT = """You write evaluation items for compliance models.
Using ONLY the provision below, write one realistic scenario question a compliance
officer might ask, and a reference answer that applies the provision to it.
The answer must quote the operative words of the provision and name {citation}.
Do not invent facts about the law that are not in the text.

Provision {citation} ({title}, {instrument}):
{text}

Reply with a JSON object: {{"question": "...", "answer": "..."}}"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class LLMReport:
    """One outcome per provision; provider retries are part of the same call."""

    asked: int = 0
    kept: int = 0
    failures: Counter[str] = field(default_factory=Counter)

    @property
    def dropped(self) -> int:
        return sum(self.failures.values())

    def failed(self, max_failures: int | None = None) -> bool:
        if max_failures is None:
            return self.asked > 0 and self.kept == 0
        return self.dropped > max_failures

    def summary(self) -> str:
        detail = ", ".join(f"{count} {reason}" for reason, count in sorted(self.failures.items()))
        summary = f"model step: {self.asked} asked, {self.kept} kept, {self.dropped} dropped"
        return f"{summary} ({detail})" if detail else summary


class _ReplyError(Exception):
    """A model reply cannot be used, with a reason safe to include in reports."""


def _litellm_completion() -> Completion:
    try:
        import litellm
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RegllmError(
            "LLM enrichment needs the optional 'llm' extra: pip install 'regllm[llm]'"
        ) from exc
    return litellm.completion


class LLMGenerator:
    """Generates scenario records with a chat model via litellm."""

    def __init__(
        self,
        model: str,
        completion: Completion | None = None,
        temperature: float = 0.2,
        include_context: bool = True,
    ) -> None:
        if not model:
            raise RegllmError("an LLM model name is required for enrichment")
        self.model = model
        self.temperature = temperature
        self.include_context = include_context
        self._completion = completion
        self.report = LLMReport()

    @property
    def completion(self) -> Completion:
        if self._completion is None:
            self._completion = _litellm_completion()
        return self._completion

    def generate(self, provisions: Iterable[Provision]) -> list[Record]:
        self.report = LLMReport()
        return [r for p in provisions if (r := self.scenario(p)) is not None]

    def scenario(self, p: Provision) -> Record | None:
        prompt = PROMPT.format(
            citation=p.citation, title=p.title, instrument=p.instrument, text=p.text
        )
        # Resolve the optional dependency before catching provider failures.
        completion = self.completion
        self.report.asked += 1
        try:
            response = completion(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
            )
        except Exception as exc:
            reason = _provider_failure(exc)
            if reason is None:
                raise
            self.report.failures[reason] += 1
            return None
        try:
            question, answer = _parse(_message_content(response))
        except _ReplyError as exc:
            self.report.failures[str(exc)] += 1
            return None
        user = (
            f"Provision text ({p.citation}, {p.instrument}):\n{p.text}\n\n{question}"
            if self.include_context
            else question
        )
        record = Record(
            id=make_record_id("scenario", [p.citation], user + "\n" + answer),
            task="scenario",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            reference=answer,
            citations=[p.citation],
            provenance={p.citation: p.content_hash},
            generator=f"llm:{self.model}",
            difficulty=3,
            metadata={
                "jurisdiction": p.jurisdiction,
                "regulator": p.regulator,
                "instrument": p.instrument,
                "context": "open_book" if self.include_context else "closed_book",
                "source_urls": [p.source_url],
            },
        )
        record.validate()
        self.report.kept += 1
        return record


def _provider_failure(exc: Exception) -> str | None:
    """Recognise SDK error shapes without requiring litellm for injected calls.

    Only errors from the completion call reach here. Unknown exceptions still
    propagate so that coding errors are not mistaken for provider outages.
    """
    names = {cls.__name__ for cls in type(exc).__mro__}
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(exc, TimeoutError) or names & {"Timeout", "APITimeoutError"}:
        return "timeout"
    if status in (408, 504):
        return "timeout"
    if status == 429 or "RateLimitError" in names:
        return "rate_limited"
    if (isinstance(status, int) and 500 <= status < 600) or "InternalServerError" in names:
        return "server_error"
    if isinstance(exc, ConnectionError) or "APIConnectionError" in names:
        return "connection_error"
    if isinstance(status, int) and 400 <= status < 500:
        return "provider_error"
    return None


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)


def _message_content(response: Any) -> str:
    choices = _field(response, "choices")
    if not isinstance(choices, (list, tuple)) or not choices:
        raise _ReplyError("not_json")
    choice = choices[0]
    message = _field(choice, "message")
    finish_reason = _field(choice, "finish_reason")
    if _field(message, "refusal") or finish_reason == "content_filter":
        raise _ReplyError("refused")
    if finish_reason == "length":
        raise _ReplyError("truncated")
    content = _field(message, "content")
    if not isinstance(content, str):
        raise _ReplyError("not_json")
    return content


def _parse(content: str) -> tuple[str, str]:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        match = _JSON_RE.search(content)
        if not match:
            raise _ReplyError("not_json") from None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            raise _ReplyError("not_json") from None
    if not isinstance(data, dict):
        raise _ReplyError("missing_fields")
    question, answer = data.get("question"), data.get("answer")
    if not isinstance(question, str) or not isinstance(answer, str):
        raise _ReplyError("missing_fields")
    if not question.strip() or not answer.strip():
        raise _ReplyError("missing_fields")
    return question.strip(), answer.strip()
