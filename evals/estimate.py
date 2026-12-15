"""Dry-run cost estimate: build the real first request for every item, send nothing.

The production ``AnthropicProvider`` is given a capture client that records the
request dict and raises, so the request is byte-for-byte what a live run would send
first. Two figures come out, both labelled as estimates:

* **worst-case reservation** per call: the bound the budget guard reserves
  (``evals.pricing.reservation``). A run stops once the remaining cap is below it,
  so up to one reservation of the cap can be left unused.
* **planning estimate** per item: assumptions from design §3.9, stated in the
  output: ``PLANNING_CALLS_PER_ITEM`` calls the size of the first request
  (``PLANNING_CHARS_PER_TOKEN`` characters per token) and
  ``PLANNING_OUTPUT_TOKENS_PER_ITEM`` output tokens including thinking. Thinking
  length is the main uncertainty; the live run tracks actual spend.
"""

from dataclasses import dataclass
from decimal import ROUND_UP, Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.services.ai_provider import AnthropicProvider
from evals.benchmark import Item
from evals.pricing import MILLION, Pricing, reservation
from evals.recorder import EVALUATION_MAX_RETRIES
from evals.runner import SeededFirstReply, _ask
from evals.workspace import Workspace, evaluation_settings

PLANNING_CALLS_PER_ITEM = 3
PLANNING_OUTPUT_TOKENS_PER_ITEM = 3000
PLANNING_CHARS_PER_TOKEN = 3


class _Captured(Exception):
    pass


class CaptureClient:
    """Records the request and stops before anything could be sent."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **request: Any) -> Any:
        self.requests.append(request)
        raise _Captured


@dataclass(frozen=True)
class ModelEstimate:
    model: str
    items: int
    planning_usd: Decimal
    max_reservation_usd: Decimal

    def to_json(self) -> dict[str, Any]:
        return {"model": self.model, "items": self.items, "planning_usd": str(self.planning_usd),
                "max_reservation_usd": str(self.max_reservation_usd)}


def first_requests(items: list[Item], model: str, root: Path) -> list[dict[str, Any]]:
    root.mkdir(parents=True, exist_ok=True)
    workspace = Workspace(evaluation_settings(root, anthropic_model=model, ai_server_fallback=False))
    captured: list[dict[str, Any]] = []
    try:
        for item in items:
            client = CaptureClient()
            provider: Any = AnthropicProvider(workspace.settings, client=client)
            if item.seed_first_reply:
                provider = SeededFirstReply(provider, item.seed_first_reply)
            try:
                _ask(workspace, item, provider)
            except _Captured:
                pass
            if len(client.requests) != 1:
                raise RuntimeError(f"{item.id}: expected to capture one request, got {len(client.requests)}")
            captured.append(client.requests[0])
    finally:
        workspace.close()
    return captured


def _planning(pricing: Pricing, request: dict[str, Any]) -> Decimal:
    rates = pricing.require(request["model"])
    chars = len(str(request.get("system", ""))) + sum(len(str(m["content"])) for m in request["messages"])
    tokens_in = -(-chars // PLANNING_CHARS_PER_TOKEN)
    rate_in, rate_out = rates.for_input(tokens_in)
    return (PLANNING_CALLS_PER_ITEM * tokens_in * rate_in + PLANNING_OUTPUT_TOKENS_PER_ITEM * rate_out) / MILLION


def estimate(items: list[Item], models: list[str], pricing: Pricing, root: Path, repetitions: int = 1) -> list[ModelEstimate]:
    out = []
    for model in models:
        pricing.require(model)
        requests = first_requests(items, model, root / f"estimate-{model}")
        planning = sum((_planning(pricing, r) for r in requests), Decimal(0)) * repetitions
        worst = max((reservation(pricing, r, EVALUATION_MAX_RETRIES) for r in requests), default=Decimal(0))
        cent = Decimal("0.0001")
        out.append(ModelEstimate(model, len(items) * repetitions, planning.quantize(cent, ROUND_UP), worst.quantize(cent, ROUND_UP)))
    return out


def describe(estimates: list[ModelEstimate], cap: Decimal | None) -> str:
    lines = [
        "Dry-run cost estimate (nothing was sent; these are ESTIMATES, not billing data)",
        (f"Planning assumptions: {PLANNING_CALLS_PER_ITEM} calls per item, {PLANNING_OUTPUT_TOKENS_PER_ITEM} output "
         f"tokens per item including thinking, {PLANNING_CHARS_PER_TOKEN} characters per input token."),
        "",
        f"{'model':<22}{'items':>7}{'planning $':>14}{'worst-case $/call':>20}",
    ]
    for e in estimates:
        lines.append(f"{e.model:<22}{e.items:>7}{e.planning_usd:>14}{e.max_reservation_usd:>20}")
    total = sum((e.planning_usd for e in estimates), Decimal(0))
    lines += ["", f"Planning total: ${total}",
              f"Evaluation SDK retries: {EVALUATION_MAX_RETRIES}; planned guard charges equal estimated usage on successful, priceable calls."]
    if cap is not None:
        verdict = "fits within" if total <= cap else "EXCEEDS"
        lines.append(f"Cap: ${cap}. The planning total {verdict} the cap.")
        peak = max((e.max_reservation_usd for e in estimates), default=Decimal(0))
        lines.append(f"Planning total plus one captured maximum reservation: ${total + peak} (illustrative headroom, not a guarantee).")
        lines.append("Failed or unpriceable calls retain the full reservation; later requests may be larger.")
        lines.append("The guard reserves the worst case before each call, so a run may stop with up to one "
                     "worst-case reservation of the cap unused.")
    return "\n".join(lines)
