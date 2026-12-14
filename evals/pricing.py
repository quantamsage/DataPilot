"""Published prices and conservative cost estimates (design §5).

Two different numbers, never mixed up:

* **reservation** (before a call): an upper bound. Input tokens are bounded by the
  UTF-8 byte length of everything sent plus a fixed allowance for the API's own
  formatting; output by ``max_tokens`` (which includes thinking). With server-side
  fallback on, a second attempt priced at the most expensive listed model is added.
  The whole is multiplied by (1 + SDK retries), since a retried request may bill.
* **estimated cost** (after a call): token counts from the response, which are
  measured, times published prices, which makes the dollar figure an *estimate*.
  It is not billing data. If any part cannot be priced (an unlisted model, cache
  tokens with no listed price, an unknown usage entry), the cost is **unknown** and
  the guard keeps the full reservation as spent.
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

PRICING_PATH = Path(__file__).resolve().parent / "pricing.json"
MILLION = Decimal(1_000_000)
# Tokens the API may add around our text (structured-output instructions, roles, schema
# formatting). Deliberately generous; the byte bound on our own text is already loose.
FORMATTING_ALLOWANCE_TOKENS = 8000


class PricingError(Exception):
    """Prices are missing, malformed or too old to trust: fail closed."""


@dataclass(frozen=True)
class Rates:
    input: Decimal
    output: Decimal
    cache_read: Decimal | None
    cache_write: Decimal | None
    long_threshold: int | None = None
    long_input: Decimal | None = None
    long_output: Decimal | None = None

    def for_input(self, input_tokens: int) -> tuple[Decimal, Decimal]:
        if self.long_threshold is not None and input_tokens > self.long_threshold:
            return self.long_input, self.long_output  # type: ignore[return-value]
        return self.input, self.output

    @property
    def highest(self) -> tuple[Decimal, Decimal]:
        if self.long_threshold is not None:
            return max(self.input, self.long_input), max(self.output, self.long_output)  # type: ignore[type-var]
        return self.input, self.output


def _dec(value: Any, where: str) -> Decimal | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise PricingError(f"{where}: prices must be decimal strings, got {value!r}")
    try:
        result = Decimal(value)
    except ArithmeticError as exc:
        raise PricingError(f"{where}: bad price {value!r}") from exc
    if result < 0:
        raise PricingError(f"{where}: negative price")
    return result


@dataclass(frozen=True)
class Pricing:
    verified_on: date
    max_age_days: int
    models: dict[str, Rates]
    sha256: str
    aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def same_model(self, requested: str, served: str | None) -> bool:
        """Design §3.4: the served id must be the requested one or a recorded alias of it."""
        return served is not None and (served == requested or served in self.aliases.get(requested, ()))

    def rates(self, model: str) -> Rates | None:
        return self.models.get(model)

    def require(self, model: str) -> Rates:
        rates = self.rates(model)
        if rates is None:
            raise PricingError(f"no verified price for {model!r}; add it to evals/pricing.json after checking it")
        return rates

    def check_fresh(self, today: date) -> None:
        age = (today - self.verified_on).days
        if age < 0 or age > self.max_age_days:
            raise PricingError(
                f"prices were verified on {self.verified_on} ({age} days ago); re-check them and update "
                f"verified_on in evals/pricing.json before a paid run (limit {self.max_age_days} days)"
            )

    @property
    def most_expensive(self) -> tuple[Decimal, Decimal]:
        return max(r.highest[0] for r in self.models.values()), max(r.highest[1] for r in self.models.values())


def load_pricing(path: Path = PRICING_PATH) -> Pricing:
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
        verified_on = date.fromisoformat(data["verified_on"])
        max_age = int(data["max_age_days_for_live_runs"])
        models = {}
        for name, entry in data["models"].items():
            long = entry.get("long_context")
            models[name] = Rates(
                input=_dec(entry["input"], name),
                output=_dec(entry["output"], name),
                cache_read=_dec(entry.get("cache_read"), name),
                cache_write=_dec(entry.get("cache_write"), name),
                long_threshold=int(long["above_input_tokens"]) if long else None,
                long_input=_dec(long["input"], name) if long else None,
                long_output=_dec(long["output"], name) if long else None,
            )
            if models[name].input is None or models[name].output is None:
                raise PricingError(f"{name}: input and output prices are required")
    except (KeyError, TypeError, ValueError) as exc:
        raise PricingError(f"evals/pricing.json is malformed: {exc}") from exc
    if not models:
        raise PricingError("evals/pricing.json lists no models")
    raw_aliases = data.get("model_aliases", {})
    if not isinstance(raw_aliases, dict) or not all(
        isinstance(v, list) and all(isinstance(s, str) for s in v) for v in raw_aliases.values()
    ):
        raise PricingError("model_aliases must map a model id to a list of ids")
    aliases = {k: tuple(v) for k, v in raw_aliases.items()}
    return Pricing(verified_on, max_age, models, hashlib.sha256(raw).hexdigest(), aliases)


def input_token_bound(request: dict[str, Any]) -> int:
    """An upper bound on input tokens: one token never covers less than one byte."""
    sent = json.dumps(
        {k: request.get(k) for k in ("system", "messages", "output_config", "tools")},
        ensure_ascii=False, sort_keys=True,
    )
    return len(sent.encode("utf-8")) + FORMATTING_ALLOWANCE_TOKENS


def reservation(pricing: Pricing, request: dict[str, Any], retries: int) -> Decimal:
    """Worst-case cost of one ``messages.create`` call, including retries and fallback."""
    rates = pricing.require(request["model"])
    tokens_in = input_token_bound(request)
    tokens_out = int(request["max_tokens"])
    rate_in, rate_out = rates.highest
    attempt = (tokens_in * rate_in + tokens_out * rate_out) / MILLION
    if request.get("fallbacks"):
        fb_in, fb_out = pricing.most_expensive
        attempt += (tokens_in * fb_in + tokens_out * fb_out) / MILLION
    return attempt * (1 + retries)


@dataclass(frozen=True)
class CostEstimate:
    usd: Decimal | None  # None: cannot be priced reliably
    reason: str


def _usage_entries(usage: Any, served_model: str, requested_model: str) -> list[tuple[str, Any]] | None:
    iterations = getattr(usage, "iterations", None)
    if not iterations:
        return [(served_model, usage)]
    entries = []
    for it in iterations:
        kind = getattr(it, "type", None)
        if kind not in ("message", "fallback_message"):
            return None  # compaction, advisor, or a type we do not know how to price
        entries.append((getattr(it, "model", None) or requested_model, it))
    return entries


def estimate_cost(pricing: Pricing, requested_model: str, served_model: str, usage: Any) -> CostEstimate:
    """Estimated cost of a completed call from its measured usage (see module docstring)."""
    if usage is None:
        return CostEstimate(None, "response carried no usage")
    entries = _usage_entries(usage, served_model, requested_model)
    if entries is None:
        return CostEstimate(None, "usage has an iteration type that cannot be priced")
    total = Decimal(0)
    for model, entry in entries:
        rates = pricing.rates(model)
        if rates is None:
            return CostEstimate(None, f"no verified price for {model}")
        tokens_in = int(getattr(entry, "input_tokens", 0) or 0)
        tokens_out = int(getattr(entry, "output_tokens", 0) or 0)
        cache_read = int(getattr(entry, "cache_read_input_tokens", 0) or 0)
        cache_write = int(getattr(entry, "cache_creation_input_tokens", 0) or 0)
        rate_in, rate_out = rates.for_input(tokens_in + cache_read + cache_write)
        total += tokens_in * rate_in + tokens_out * rate_out
        if cache_read:
            if rates.cache_read is None:
                return CostEstimate(None, f"cache-read tokens with no verified price for {model}")
            total += cache_read * rates.cache_read
        if cache_write:
            if rates.cache_write is None:
                return CostEstimate(None, f"cache-write tokens with no verified price for {model}")
            total += cache_write * rates.cache_write
    return CostEstimate(total / MILLION, f"{len(entries)} attempt(s) priced from pricing.json")


def retry_adjusted_cost(estimate: CostEstimate, held: Decimal, retries: int) -> CostEstimate:
    """Retain allowance for SDK attempts whose usage is not observable."""
    if estimate.usd is None or not estimate.usd.is_finite() or estimate.usd < 0:
        return CostEstimate(None, "unpriceable response; full reservation retained")
    if retries < 0:
        raise ValueError("retries must be nonnegative")
    allowance = held - held / (1 + retries)
    return CostEstimate(estimate.usd + allowance,
                        f"{estimate.reason}; retained worst-case allowance for {retries} unobserved SDK retries")
