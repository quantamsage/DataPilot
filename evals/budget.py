"""Spending guard for paid evaluation runs (design §3.9, decision D3).

* A paid run names an approval id from ``evals/BUDGET.md``. The approval must be
  marked APPROVED (only Judy changes that), and the run's ``--cap`` may not exceed
  the approved cap. There is no default cap.
* Before every API call the guard **reserves** that call's worst-case cost
  (``evals.pricing.reservation``). If the spend so far plus the reservation would
  exceed the cap, the call is never sent and the run stops.
* After the call the reservation is **settled** at the estimated cost from the
  response's usage. When the cost cannot be estimated reliably (no usage, an
  unpriced model, an exception after sending) the full reservation stays charged.
* Every reservation is written to an append-only ledger *before* the call, and
  spend is summed across all runs under the same approval. A crash between
  reserving and settling therefore leaves the reservation counted as spent.

**Not a billing guarantee.** Costs here are estimates from published prices and the
token counts the API reports; Anthropic's invoice is the authority. The guard
protects against runaway spending by this harness; it cannot see other use of the
same key, price changes, or billing rules it does not model. Set a spend limit in
the Anthropic Console as well.
"""

import json
import os
from contextlib import contextmanager
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from evals.pricing import CostEstimate

BUDGET_MD = Path(__file__).resolve().parent / "BUDGET.md"
_ROW = re.compile(r"^\|\s*(?P<id>[A-Z][A-Z0-9-]*)\s*\|\s*(?P<cap>[^|]*)\|\s*(?P<status>[^|]*)\|")


class BudgetError(Exception):
    """The run is not allowed to spend: missing approval, bad cap, corrupt ledger."""


class BudgetExceeded(BudgetError):
    """The next call could take spending over the cap, so it is not sent."""


@dataclass(frozen=True)
class Approval:
    id: str
    cap: Decimal
    status: str


def read_approvals(path: Path = BUDGET_MD) -> dict[str, Approval]:
    approvals: dict[str, Approval] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _ROW.match(line.strip())
        if not match:
            continue
        approval_id = match["id"]
        try:
            cap = Decimal(match["cap"].strip().lstrip("$"))
        except InvalidOperation as exc:
            raise BudgetError(f"BUDGET.md: approval {approval_id} has an unreadable cap {match['cap']!r}") from exc
        if not cap.is_finite() or cap <= 0:
            raise BudgetError(f"BUDGET.md: approval {approval_id} has an invalid cap")
        if approval_id in approvals:
            raise BudgetError(f"BUDGET.md: approval {approval_id} is listed twice")
        approvals[approval_id] = Approval(approval_id, cap, match["status"].strip())
    return approvals


def check_approval(approval_id: str, cap: Decimal, path: Path = BUDGET_MD) -> Approval:
    """The approval a paid run will spend under; raises unless it is usable."""
    if not cap.is_finite() or cap <= 0:
        raise BudgetError("--cap must be a positive amount in USD")
    approvals = read_approvals(path)
    approval = approvals.get(approval_id)
    if approval is None:
        raise BudgetError(f"no approval {approval_id!r} in evals/BUDGET.md")
    if approval.status != "APPROVED":
        raise BudgetError(f"approval {approval_id} is {approval.status}, not APPROVED; only Judy can approve spending")
    if cap > approval.cap:
        raise BudgetError(f"--cap {cap} exceeds the approved cap {approval.cap} for {approval_id}")
    return approval


@dataclass(frozen=True)
class Reservation:
    id: str
    amount: Decimal
    label: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Budget:
    """Reserve-then-settle spending against ``cap``, shared across runs via the ledger."""

    def __init__(self, approval_id: str, cap: Decimal, ledger_path: Path, run_id: str) -> None:
        if not cap.is_finite() or cap <= 0:
            raise BudgetError("cap must be finite and positive")
        self.approval_id = approval_id
        self.cap = cap
        self.ledger_path = ledger_path
        self.run_id = run_id
        self._open: dict[str, Reservation] = {}
        with self._locked():
            self.prior_charged = self._load_prior()
        self.charged = Decimal(0)
        self.unknown_cost_calls = 0

    @contextmanager
    def _locked(self):
        """Serialize ledger transactions across processes; OS releases on exit/crash."""
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        path = self.ledger_path.with_name(self.ledger_path.name + ".lock")
        with path.open("a+b") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise BudgetError("budget ledger is locked; refusing to spend") from exc
            try:
                yield
            finally:
                handle.seek(0)
                if os.name == "nt":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _load_prior(self) -> Decimal:
        if not self.ledger_path.exists():
            return Decimal(0)
        reserved = {}
        settled = {}
        for number, line in enumerate(self.ledger_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                rid, approval, run = (entry[k] for k in ("id", "approval", "run_id"))
                if not all(isinstance(v, str) and v for v in (rid, approval, run)):
                    raise ValueError("invalid identity")
                if entry["type"] == "reserve":
                    amount = Decimal(entry["amount"])
                    if rid in reserved or not amount.is_finite() or amount <= 0:
                        raise ValueError("invalid reservation")
                    reserved[rid] = (approval, run, amount)
                elif entry["type"] == "settle":
                    amount = Decimal(entry["charged"])
                    if (rid not in reserved or rid in settled or reserved[rid][:2] != (approval, run)
                            or not amount.is_finite() or amount < 0):
                        raise ValueError("invalid settlement")
                    settled[rid] = amount
                else:
                    raise ValueError(entry["type"])
            except (ValueError, KeyError, TypeError, InvalidOperation) as exc:
                raise BudgetError(f"budget ledger line {number} is unreadable or inconsistent; refusing to spend") from exc
        return sum((settled.get(rid, amount) for rid, (approval, _, amount) in reserved.items()
                    if approval == self.approval_id), Decimal(0))

    @property
    def outstanding(self) -> Decimal:
        return sum((r.amount for r in self._open.values()), Decimal(0))

    @property
    def total_committed(self) -> Decimal:
        return self.prior_charged + self.charged + self.outstanding

    @property
    def remaining(self) -> Decimal:
        return self.cap - self.total_committed

    def _write(self, entry: dict[str, str]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def reserve(self, amount: Decimal, label: str) -> Reservation:
        if not amount.is_finite() or amount <= 0:
            raise BudgetError("a reservation must be finite and positive")
        with self._locked():
            committed = self._load_prior()
            if committed + amount > self.cap:
                raise BudgetExceeded(f"stopping before {label}: committed ${committed:.4f} + worst case ${amount:.4f} would exceed the cap ${self.cap}")
            reservation = Reservation(uuid.uuid4().hex, amount, label)
            self._write({"type": "reserve", "id": reservation.id, "approval": self.approval_id, "run_id": self.run_id,
                         "amount": str(amount), "label": label, "at": _now()})
            self._open[reservation.id] = reservation
            return reservation

    def settle(self, reservation: Reservation, estimate: CostEstimate) -> Decimal:
        with self._locked():
            self._load_prior()
            if self._open.get(reservation.id) != reservation:
                raise BudgetError(f"reservation {reservation.id} is not open")
            charged = estimate.usd
            unknown = charged is None or not charged.is_finite() or charged < 0
            if unknown:
                charged = reservation.amount
            self._write({"type": "settle", "id": reservation.id, "approval": self.approval_id, "run_id": self.run_id,
                         "charged": str(charged), "estimated": str(estimate.usd), "reason": estimate.reason, "at": _now()})
            del self._open[reservation.id]
            self.charged += charged
            self.unknown_cost_calls += int(unknown)
            return charged

    def summary(self) -> dict[str, str | int]:
        return {
            "approval": self.approval_id,
            "cap_usd": str(self.cap),
            "spent_before_this_run_usd": str(self.prior_charged),
            "charged_this_run_usd": str(self.charged),
            "calls_with_unknown_cost": self.unknown_cost_calls,
            "note": "Estimates from published prices and reported usage, not billing data.",
        }
