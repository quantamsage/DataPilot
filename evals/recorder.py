"""Telemetry for real API calls without changing production code (decision D4).

``RecordingClient`` is handed to the production ``AnthropicProvider`` through its
existing ``client=`` parameter. The provider builds its request exactly as in
production; the recorder sees ``beta.messages.create(**request)``, reserves the
worst-case cost with the budget guard, forwards the call to a real
``anthropic.Anthropic`` client built with the production timeout and
``max_retries=2``, and records what happened:

requested and served model (a mismatch is flagged), usage including cache fields
and per-attempt iterations, stop reason, latency, request id, the exception class
and HTTP status for failures, and the estimated cost. Prompts are stored only as a
SHA-256 hash; credentials are never stored.
"""

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

import anthropic

from app.config import Settings
from evals.budget import Budget
from evals.pricing import CostEstimate, Pricing, estimate_cost, reservation, retry_adjusted_cost

PRODUCTION_MAX_RETRIES = 2  # app.services.ai_provider.AnthropicProvider uses the same


@dataclass
class CallRecord:
    item_id: str
    phase: str  # "sql" or "explanation"
    requested_model: str
    served_model: str | None = None
    model_mismatch: bool = False
    fallback_used: bool = False
    stop_reason: str | None = None
    usage: dict[str, Any] | None = None
    latency_seconds: float | None = None
    request_id: str | None = None
    prompt_sha256: str = ""
    error_class: str | None = None
    http_status: int | None = None
    reserved_usd: str = "0"
    estimated_cost_usd: str | None = None
    charged_usd: str | None = None
    cost_note: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def prompt_hash(request: dict[str, Any]) -> str:
    payload = json.dumps({"system": request.get("system"), "messages": request.get("messages")},
                         ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def usage_dict(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump(mode="json", exclude_none=True)
    return dict(vars(usage))


def _fallback_served(usage: Any) -> bool:
    return any(getattr(it, "type", None) == "fallback_message" for it in (getattr(usage, "iterations", None) or []))


def production_client(settings: Settings) -> anthropic.Anthropic:
    """A client configured exactly as ``AnthropicProvider`` configures its own."""
    return anthropic.Anthropic(
        api_key=settings.anthropic_api_key.get_secret_value(),
        timeout=settings.ai_timeout_seconds,
        max_retries=PRODUCTION_MAX_RETRIES,
    )


class _Messages:
    def __init__(self, owner: "RecordingClient") -> None:
        self._owner = owner

    def create(self, **request: Any) -> Any:
        return self._owner._create(request)


class _Beta:
    def __init__(self, owner: "RecordingClient") -> None:
        self.messages = _Messages(owner)


class RecordingClient:
    """Stands in for ``anthropic.Anthropic`` inside ``AnthropicProvider``."""

    def __init__(self, inner: Any, budget: Budget, pricing: Pricing, retries: int = PRODUCTION_MAX_RETRIES) -> None:
        self._inner = inner
        self._budget = budget
        self._pricing = pricing
        self._retries = retries
        self.beta = _Beta(self)
        self.records: list[CallRecord] = []
        self.item_id = ""
        self.phase = "sql"

    def _create(self, request: dict[str, Any]) -> Any:
        record = CallRecord(
            item_id=self.item_id,
            phase=self.phase,
            requested_model=request["model"],
            prompt_sha256=prompt_hash(request),
            params={
                "max_tokens": request.get("max_tokens"),
                "effort": (request.get("output_config") or {}).get("effort"),
                "betas": request.get("betas", []),
                "fallbacks": request.get("fallbacks"),
            },
        )
        self.records.append(record)
        amount = reservation(self._pricing, request, self._retries)
        record.reserved_usd = str(amount)
        held = self._budget.reserve(amount, f"{self.item_id}/{self.phase}")  # raises before anything is sent
        started = time.perf_counter()
        try:
            response = self._inner.beta.messages.create(**request)
        except BaseException as exc:
            record.latency_seconds = round(time.perf_counter() - started, 3)
            record.error_class = type(exc).__name__
            record.http_status = getattr(exc, "status_code", None)
            note = "call failed after it may have been sent; full reservation charged"
            record.charged_usd = str(self._budget.settle(held, CostEstimate(None, note)))
            record.cost_note = note
            raise
        record.latency_seconds = round(time.perf_counter() - started, 3)
        record.served_model = getattr(response, "model", None)
        record.model_mismatch = not self._pricing.same_model(record.requested_model, record.served_model)
        record.stop_reason = getattr(response, "stop_reason", None)
        record.request_id = getattr(response, "_request_id", None)
        usage = getattr(response, "usage", None)
        record.usage = usage_dict(usage)
        record.fallback_used = _fallback_served(usage)
        estimate = estimate_cost(self._pricing, record.requested_model, record.served_model or "", usage)
        record.estimated_cost_usd = None if estimate.usd is None else str(estimate.usd)
        adjusted = retry_adjusted_cost(estimate, held.amount, self._retries)
        record.charged_usd = str(self._budget.settle(held, adjusted))
        record.cost_note = adjusted.reason
        return response


INFRASTRUCTURE_STATUSES = frozenset({401, 402, 403, 408, 409, 429, 500, 502, 503, 504, 529})


def is_infrastructure_failure(record: CallRecord) -> bool:
    """Design §3.8: network, timeout, rate limit, 5xx, auth or credit problems.

    A failure with no HTTP status (connection error, timeout) counts; a 4xx outside
    the list above (for example 400, a malformed request) is not infrastructure.
    """
    if record.error_class is None:
        return False
    return record.http_status is None or record.http_status in INFRASTRUCTURE_STATUSES


def check_live_preconditions(pricing: Pricing, models: list[str], today: date) -> None:
    """Fail closed before a paid run: fresh prices and a verified price for every model."""
    pricing.check_fresh(today)
    for model in models:
        pricing.require(model)


def total_usd(records: list[CallRecord], key: str = "charged_usd") -> Decimal:
    return sum((Decimal(getattr(r, key)) for r in records if getattr(r, key) is not None), Decimal(0))
