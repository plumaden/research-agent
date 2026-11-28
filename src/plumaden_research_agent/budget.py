"""Hard spend limits, checked in code before anything is signed.

The model chooses *what* to buy; this decides *whether* it may. Amounts are in
base units (microALGO for ALGO, asset id "0").
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .x402 import PaymentRefusedError

MICROALGO_PER_ALGO = 1_000_000


def algo_to_micro(amount: float | str) -> int:
    """Convert an ALGO amount ("0.5") to microALGO, rounding down."""
    from decimal import Decimal

    return int(Decimal(str(amount)) * MICROALGO_PER_ALGO)


@dataclass
class Budget:
    """Total and per-purchase caps per asset.

    Spending is counted the moment a payment is approved for signing, and is
    never given back: if the server's answer is ambiguous the money may be
    gone, so the budget assumes it is.
    """

    total: Mapping[str, int]
    per_purchase: Mapping[str, int]
    dry_run: bool = False
    spent: dict[str, int] = field(default_factory=dict)
    purchases: list[dict[str, Any]] = field(default_factory=list)

    def remaining(self, asset: str) -> int:
        return int(self.total.get(asset, 0)) - self.spent.get(asset, 0)

    def approve(self, requirement: Mapping[str, Any]) -> None:
        """``X402Payer`` approve hook: reserve the amount or refuse before signing."""
        asset = str(requirement.get("asset"))
        amount = int(requirement["amount"])
        if asset not in self.total or asset not in self.per_purchase:
            raise PaymentRefusedError("asset_not_budgeted", f"No budget for asset {asset}")
        if amount > int(self.per_purchase[asset]):
            raise PaymentRefusedError(
                "over_per_purchase_cap",
                f"{amount} exceeds the per-purchase cap {self.per_purchase[asset]}",
            )
        if amount > self.remaining(asset):
            raise PaymentRefusedError(
                "over_budget", f"{amount} exceeds the remaining budget {self.remaining(asset)}"
            )
        if self.dry_run:
            raise PaymentRefusedError(
                "dry_run", f"Dry run: would pay {amount} of asset {asset} to {requirement['payTo']}"
            )
        self.spent[asset] = self.spent.get(asset, 0) + amount

    def summary(self) -> dict[str, Any]:
        return {
            "spent": dict(self.spent),
            "remaining": {asset: self.remaining(asset) for asset in self.total},
            "purchases": list(self.purchases),
        }
