"""``plumaden-research "question" --budget 2 --max-price 0.5``

Secrets come from the environment only, never the command line:

- ``PLUMADEN_AGENT_MNEMONIC``: 25-word mnemonic of a small, dedicated wallet.
  Without it the agent reads free posts only.
- ``PLUMADEN_API_KEY``: optional ``plm_`` key (scopes ``search``, ``purchase``),
  so the server's daily spend caps apply too.
- Your model provider's key, as LiteLLM expects it (e.g. ``GEMINI_API_KEY``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from algosdk.v2client import algod

from .agent import DEFAULT_MODEL, run_research
from .budget import Budget, algo_to_micro
from .client import PlumadenClient
from .x402 import NATIVE_ASSET, PaymentRefusedError, Signer, X402Payer

NETWORKS = {
    # name: (default algod URL, genesis hash)
    "testnet": (
        "https://testnet-api.algonode.cloud",
        "SGO1GKSzyE7IEPItTxCByw9x8FmnrCDexi9/cOUJOiI=",
    ),
    "mainnet": (
        "https://mainnet-api.algonode.cloud",
        "wGHE2Pwdvd7S12BL5FaOP20EGYesN73ktiC1qzkkit8=",
    ),
}


def algo_amount(value: str) -> str:
    """argparse type: a non-negative ALGO amount, kept as text for exact conversion."""
    from decimal import Decimal, InvalidOperation

    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"not an ALGO amount: {value!r}") from None
    if not amount.is_finite() or amount < 0:
        raise argparse.ArgumentTypeError(f"not a non-negative ALGO amount: {value!r}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="plumaden-research",
        description="Research a question from Plumaden articles, buying premium posts within a budget.",
    )
    parser.add_argument("question")
    parser.add_argument(
        "--base-url", default=os.environ.get("PLUMADEN_BASE_URL", "https://qa.plumaden.io")
    )
    parser.add_argument(
        "--budget", type=algo_amount, default="0", help="total ALGO the run may spend (default 0)"
    )
    parser.add_argument(
        "--max-price", type=algo_amount, default="0.5", help="most ALGO for any one post"
    )
    parser.add_argument("--model", default=os.environ.get("PLUMADEN_AGENT_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--network", choices=sorted(NETWORKS), default=os.environ.get("PLUMADEN_NETWORK", "testnet")
    )
    parser.add_argument("--algod-url", default=None)
    parser.add_argument("--dry-run", action="store_true", help="price purchases but sign nothing")
    parser.add_argument("--out", type=Path, help="write the report here (Markdown)")
    parser.add_argument("--log", type=Path, help="write sources and purchases here (JSON)")
    args = parser.parse_args(argv)
    # argparse checks `choices` against the command line only, not a default
    # taken from the environment.
    args.network = str(args.network).strip().lower()
    if args.network not in NETWORKS:
        parser.error(f"PLUMADEN_NETWORK must be one of {', '.join(sorted(NETWORKS))}")
    return args


def build_payer(args: argparse.Namespace, budget: Budget) -> X402Payer | None:
    words = os.environ.get("PLUMADEN_AGENT_MNEMONIC")
    if not words:
        return None
    if args.network == "mainnet" and os.environ.get("PLUMADEN_ALLOW_MAINNET") != "1":
        raise SystemExit("mainnet spends real money: set PLUMADEN_ALLOW_MAINNET=1 to confirm")
    default_url, genesis = NETWORKS[args.network]
    client = algod.AlgodClient("", args.algod_url or default_url)

    async def suggested_params():
        params = await asyncio.to_thread(client.suggested_params)
        if params.gh != genesis:
            raise PaymentRefusedError(
                "network_mismatch",
                f"algod at {args.algod_url or default_url} is not {args.network}",
            )
        return params

    return X402Payer(
        signer=Signer.from_mnemonic(words),
        suggested_params=suggested_params,
        max_amount=budget.per_purchase,
        approve=budget.approve,
    )


def run_log(result: Any, budget: Budget, client: PlumadenClient) -> dict[str, Any]:
    """Sources, purchases and spend, plus what is needed to replay a payment in doubt."""
    return {
        "sources": result.sources if result is not None else [],
        "purchases": list(budget.purchases),
        "spent_microalgo": dict(budget.spent),
        # Replaying exactly this signed payment with this Idempotency-Key is
        # never charged twice; signing a new one could be.
        "in_doubt": [
            {
                "slug": slug,
                "tx_id": pending.tx_id,
                "idempotency_key": pending.idempotency_key,
                "payment_signature": pending.payment_signature,
            }
            for slug, pending in client.in_doubt.items()
        ],
    }


async def main_async(args: argparse.Namespace) -> int:
    budget = Budget(
        total={NATIVE_ASSET: algo_to_micro(args.budget)},
        per_purchase={NATIVE_ASSET: algo_to_micro(args.max_price)},
        dry_run=args.dry_run,
    )
    payer = build_payer(args, budget)
    if payer is None:
        print("No PLUMADEN_AGENT_MNEMONIC set: reading free posts only.", file=sys.stderr)
    client = PlumadenClient(args.base_url, api_key=os.environ.get("PLUMADEN_API_KEY"), payer=payer)
    result = None
    try:
        result = await run_research(args.question, client, budget, model=args.model)
    finally:
        await client.aclose()
        # Written even when the run crashes: it is the record of what was
        # signed, and the only way to replay a payment left in doubt.
        if args.log:
            args.log.write_text(json.dumps(run_log(result, budget, client), indent=2) + "\n")

    report = result.report or "(the model returned no report)"
    if result.sources:
        report += "\n\n## Sources read\n\n" + "\n".join(
            f"- [{s['title']}]({s['url']}){' (bought)' if s['paid'] else ''}"
            for s in result.sources
        )
    if args.out:
        args.out.write_text(report + "\n")
    else:
        print(report)
    spent = result.spent.get(NATIVE_ASSET, 0) / 1_000_000
    print(f"\nSpent {spent:g} ALGO on {len(result.purchases)} purchase(s).", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(main_async(parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
