"""Input completeness for local model calls (L1 addendum §E.4, amendment 2).

Each call gets exactly one state:

``truncation_detected``
    The engine's own telemetry shows the input reached the usable context
    (``prompt_eval_count >= num_ctx - num_predict``). ``prompt_eval_count`` is the
    whole input: tokens reused from the prompt cache are part of it, and
    ``prompt_eval_cached_count`` reports that part separately (S3A-1, see
    ``INPUT_TOTAL_BASIS``). The two are never added together.

``input_verified_complete``
    A byte bound proves the whole input fits, and the serialization path is
    established. The model's tokenizer is byte-level BPE (GGUF ``tokenizer.ggml.model =
    gpt2``): every token stands for at least one byte, so a text never needs more tokens
    than it has UTF-8 bytes. Special tokens are single tokens whose literal text is
    longer than one byte. The bound adds up:

    * the UTF-8 bytes of every message sent (system and user, including any schema
      text added in ``json`` mode);
    * the ChatML wrapper the pinned template puts around a system message, a user
      message and the assistant turn;
    * an allowance for the model's default system prompt (68 bytes plus its wrapper),
      in case the engine adds it next to an explicit one;
    * a margin for begin/end tokens.

    It then requires ``bound <= num_ctx - num_predict``, so the reserved output
    capacity also fits.

``input_completeness_unverified``
    Everything else. In particular, a call is never "verified" while the engine's
    serialization path is not established: whether it adds the default system prompt,
    and whether schema-constrained output inserts any prompt text. Establishing that
    needs the approved capability probe (stage 3) and a reviewed, pinned
    ``SerializationProfile``.

Token telemetry alone never makes a call ``input_verified_complete``: a shortened
prompt would report a smaller count. Telemetry whose cached count exceeds its total is
inconsistent and keeps a call unverified.
"""

from dataclasses import dataclass
from typing import Any

from app.services.ai_provider import AIResponseError, parse_json_object
from evals.local_provider import OPTIONS

# The pinned template layer (see evals.local_checks.PINNED_FILES) renders a system
# message, a user message and the assistant turn as ChatML. These are its literal parts.
TEMPLATE_DIGEST = "1e65450c30670713aa47fe23e8b9662bdf4065e81cc8e3cbfaa98924fcc0d320"
CHATML_SYSTEM_PREFIX = "<|im_start|>system\n"
CHATML_USER_PREFIX = "<|im_start|>user\n"
CHATML_END = "<|im_end|>\n"
CHATML_ASSISTANT_PREFIX = "<|im_start|>assistant\n"
DEFAULT_SYSTEM_TEXT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
BOUNDARY_TOKEN_MARGIN = 8  # begin/end-of-sequence or other engine-added single tokens

# How the engine's input-token telemetry is read (S3A-1). Inferred from the stage-3A probe
# record, not from documented engine behaviour: calls B and C sent the prompt call A had just
# sent and each reported prompt_eval_count 44 with prompt_eval_cached_count 43 (= total - 1,
# the last token re-evaluated), so the cached tokens are part of the total, not extra to it.
INPUT_TOTAL_BASIS = ("input token total includes cached tokens: prompt_eval_count is the whole input and "
                     "prompt_eval_cached_count is the part of it reused from the prompt cache (inferred from "
                     "the capability probe, not documented engine behaviour)")

STATES = ("input_verified_complete", "truncation_detected", "input_completeness_unverified")


@dataclass(frozen=True)
class SerializationProfile:
    """What the approved capability probe established about how the engine builds the prompt."""

    probe_run_id: str
    schema_format_supported: bool
    explicit_system_replaces_default: bool
    schema_format_inserts_prompt_text: bool
    template_digest: str = TEMPLATE_DIGEST
    # S3A-1: prompt_eval_count already includes prompt_eval_cached_count (INPUT_TOTAL_BASIS).
    # Inferred from the probe; P-10 recomputes it from the evidence like the flags above.
    input_total_includes_cached: bool | None = None
    # Identity of the evidence and of what was probed. P-10 compares all of them with the
    # committed probe record and with the pinned engine and model (V-3); left empty, P-10 fails.
    evidence_sha256: str | None = None
    engine_version: str | None = None
    model: str | None = None
    model_digest: str | None = None


# Stage 3B (approved by Judy, 20 Dec 2026; L1-U3, C1): the result of the stage-3A capability
# probe run 20261220T081323Z-e52fcd, recomputed from its raw calls. The record is committed
# byte for byte at evals/capability/<probe_run_id>.json; P-10 re-checks every field below
# against it before any official run. input_total_includes_cached is inferred (S3A-1).
ESTABLISHED_PROFILE: SerializationProfile | None = SerializationProfile(
    probe_run_id="probe-20261220T081323Z-e52fcd",
    schema_format_supported=True,
    explicit_system_replaces_default=True,
    schema_format_inserts_prompt_text=False,
    template_digest=TEMPLATE_DIGEST,
    input_total_includes_cached=True,
    evidence_sha256="676fd5c77cacab0f6b7925a6394b6cbc52be421576d5a4f6c410227ba2b564eb",
    engine_version="0.40.23",
    model="qwen2.5-coder:3b",
    model_digest="f72c60cabf6237b07f6e632b2c48d533cef25eda2efbd34bed21c5e9c01e6225",
)


def format_mode(profile: SerializationProfile | None) -> str | None:
    """L1-U3: schema mode when the probe established it; ``json`` only if it established schema mode is unavailable."""
    if profile is None:
        return None
    return "schema" if profile.schema_format_supported else "json"


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def input_tokens(telemetry: dict[str, Any] | None) -> tuple[int | None, int | None]:
    """``(total, cached)`` input tokens from engine telemetry; the total already includes the cached part (S3A-1).

    A missing cached count is read as 0. Returns ``(None, None)`` when the total is missing or
    not a count, or when the cached part is not a count or exceeds the total (inconsistent).
    """
    telemetry = telemetry or {}
    total = _count(telemetry.get("prompt_eval_count"))
    raw_cached = telemetry.get("prompt_eval_cached_count")
    cached = 0 if raw_cached is None else _count(raw_cached)
    if total is None or cached is None or cached > total:
        return None, None
    return total, cached


def _input_total(call: dict[str, Any] | None) -> int | None:
    return input_tokens((call or {}).get("telemetry"))[0]


def _cached(call: dict[str, Any] | None) -> int | None:
    return input_tokens((call or {}).get("telemetry"))[1]


def _total_includes_cached(totals: list[int | None], cached: list[int | None]) -> bool | None:
    """S3A-1, inferred: calls B and C repeat the prompt the previous call sent, and each reports
    cached = total - 1 (the reused prefix, with the last token re-evaluated). Both showing that
    pattern supports "the total includes the cached part". Anything else leaves it not
    established (``None``); the probe can never show ``False``.
    """
    if any(t is None for t in totals) or any(c is None for c in cached):
        return None
    return True if all(c > 0 and c == t - 1 for t, c in zip(totals, cached, strict=True)) else None


def probe_findings(calls: dict[str, Any]) -> dict[str, Any]:
    """What the three probe calls show, computed from their raw records (the probe and P-10 both use this).

    A finding is ``None`` when its calls did not both answer with telemetry: not established.
    """
    a_call = calls.get("A_no_system_schema")
    names = ("A_no_system_schema", "B_default_system_schema", "C_default_system_no_format")
    a, b, c = (_input_total(calls.get(n)) for n in names)
    cached = {k: _cached(calls.get(n)) for k, n in zip("ABC", names, strict=True)}
    supported: bool | None = None
    if isinstance(a_call, dict) and isinstance(a_call.get("content"), str):
        try:
            parsed = parse_json_object(a_call["content"])
            supported = set(parsed) == {"word"} and isinstance(parsed["word"], str)
        except AIResponseError:
            supported = False
    return {
        "schema_format_supported": supported,
        "explicit_system_replaces_default": None if a is None or b is None else a == b,
        "schema_format_inserts_prompt_text": None if b is None or c is None else b != c,
        "input_total_includes_cached": _total_includes_cached([b, c], [cached["B"], cached["C"]]),
        "input_token_totals": {"A": a, "B": b, "C": c},
        "cached_input_tokens": cached,
        "input_total_basis": INPUT_TOTAL_BASIS,
        "method": ("A has no system message, so the engine adds the default; B sends the default text explicitly; "
                   "equal totals mean an explicit system message replaces the default. B and C differ only in the "
                   "schema format; equal totals mean the schema adds no prompt text. A total for A below B's may "
                   "instead mean the engine adds no default at all: read the raw per-call telemetry."),
        "status": "FINDINGS ONLY: not pinned. Pinning needs a reviewed commit with Judy's approval.",
    }


def wrapper_bytes(messages: list[dict[str, Any]]) -> int:
    total = len(CHATML_ASSISTANT_PREFIX.encode("utf-8"))
    for message in messages:
        prefix = CHATML_SYSTEM_PREFIX if message["role"] == "system" else CHATML_USER_PREFIX
        total += len(prefix.encode("utf-8")) + len(CHATML_END.encode("utf-8"))
    return total


def default_system_allowance() -> int:
    return len((CHATML_SYSTEM_PREFIX + DEFAULT_SYSTEM_TEXT + "\n" + CHATML_END).encode("utf-8"))


def byte_bound(messages: list[dict[str, Any]]) -> int:
    """Upper bound on the tokens the engine evaluates for ``messages`` (see module docstring)."""
    content = sum(len(str(m["content"]).encode("utf-8")) for m in messages)
    return content + wrapper_bytes(messages) + default_system_allowance() + BOUNDARY_TOKEN_MARGIN


def classify_input(messages: list[dict[str, Any]], telemetry: dict[str, Any] | None,
                   profile: SerializationProfile | None = None,
                   num_ctx: int = int(OPTIONS["num_ctx"]), num_predict: int = int(OPTIONS["num_predict"]),
                   uses_schema_format: bool = True) -> dict[str, Any]:
    budget = num_ctx - num_predict
    bound = byte_bound(messages)
    reasons: list[str] = []
    telemetry = telemetry or {}
    reported = _count(telemetry.get("prompt_eval_count"))
    total, _ = input_tokens(telemetry)
    if reported is not None and reported >= budget:
        state = "truncation_detected"
        reasons.append(f"engine reported {reported} input tokens; usable context is {budget}")
    elif reported is not None and total is None:
        state = "input_completeness_unverified"
        reasons.append("inconsistent token telemetry: the cached count is not part of the reported total")
    elif profile is None:
        state = "input_completeness_unverified"
        reasons.append("serialization path not established (capability probe not run or not approved)")
    elif profile.template_digest != TEMPLATE_DIGEST:
        state = "input_completeness_unverified"
        reasons.append("serialization profile is for a different template")
    elif uses_schema_format and profile.schema_format_inserts_prompt_text:
        state = "input_completeness_unverified"
        reasons.append("the engine inserts schema text into the prompt; its size is not bounded")
    elif bound > budget:
        state = "input_completeness_unverified"
        reasons.append(f"byte bound {bound} exceeds the usable context {budget}; completeness not provable")
    else:
        state = "input_verified_complete"
        reasons.append(f"byte bound {bound} <= usable context {budget}")
    return {"state": state, "byte_bound": bound, "usable_context_tokens": budget, "reasons": reasons}


def annotator(profile: SerializationProfile | None = ESTABLISHED_PROFILE, uses_schema_format: bool = True):
    """Per-call hook for ``LocalProvider``: adds ``input_completeness`` to the call's params."""

    def annotate(messages: list[dict[str, Any]], result: Any) -> dict[str, Any]:
        telemetry = result.telemetry if result is not None else None
        return {"input_completeness": classify_input(messages, telemetry, profile,
                                                     uses_schema_format=uses_schema_format)}

    return annotate
