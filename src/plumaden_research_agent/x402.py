"""Pay x402 v2 paywalls on Algorand, including Plumaden's resource-binding note.

A Python port of ``@plumaden/x402-fetch`` (github.com/plumaden/x402-fetch). It is
framework-free on purpose: it depends on ``httpx`` and ``py-algorand-sdk`` only,
so it drops into any agent framework, or none.

Stock x402 clients sign the right amount to the right address, with a note of
their own. This one writes the note Plumaden asks for (``x402-payment-v2:`` +
``extra.resourceBinding``). It names what is being bought, so the payment can buy
nothing else. Everything needed comes from the 402's ``PAYMENT-REQUIRED`` header.

Money safety rules, the same as the JS client:

- at most one transaction is signed per purchase;
- a payment over the caller's per-asset cap, to an untrusted recipient or the
  zero address, with a fee over ``max_fee``, from a malformed challenge, or on
  a network other than the wallet's is refused *before* signing;
- after a network error the identical signed request (same Idempotency-Key) is
  re-sent once, which the server settles at most once;
- on a 5xx or an in-doubt answer (``IN_DOUBT_CODES``: ``payment_in_doubt``,
  ``purchase_in_flight``, ``settlement_failed``, ...) nothing new is signed: the
  caller gets the tx id and the signed header, and ``X402Payer.replay`` re-sends
  exactly that payment.
"""

from __future__ import annotations

import base64
import json
import re
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
from algosdk import encoding, transaction
from algosdk.atomic_transaction_composer import AccountTransactionSigner

X402_VERSION = 2
NOTE_PREFIX = "x402-payment-v2:"
NATIVE_ASSET = "0"

PAYMENT_REQUIRED_HEADER = "PAYMENT-REQUIRED"
PAYMENT_SIGNATURE_HEADER = "PAYMENT-SIGNATURE"
PAYMENT_RESPONSE_HEADER = "PAYMENT-RESPONSE"
RECEIPT_HEADER = "X-Payment-Response"

# Algorand's all-zero address: a payment there is burned. Never pay it, whatever
# a challenge says (dev fixtures use it as a placeholder payout address).
ZERO_ADDRESS = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAY5HFKQ"

# Server answers that mean "a payment may already be on-chain": never re-sign.
# ``settlement_failed`` means it *is* on-chain but unrecorded; replaying the same
# signed transaction retries the recording (docs: X402_PROTOCOL.md, error codes).
IN_DOUBT_CODES = frozenset(
    {
        "payment_in_doubt",
        "purchase_in_flight",
        "idempotency_in_flight",
        "settlement_failed",
        "reconciliation_miss",
    }
)

# The highest fee signed by default, in microALGO. Algorand's minimum is 1000; a
# higher suggested fee means congestion or a misbehaving algod.
DEFAULT_MAX_FEE = 10_000

# Algorand caps a transaction note at 1024 bytes.
MAX_NOTE_BYTES = 1024

# ASCII digits only: str.isdigit() also accepts "²" and other digits int() rejects.
_DIGITS = re.compile(r"[0-9]+")


class PaymentRefusedError(Exception):
    """Raised instead of paying when a payment would break the caller's limits.

    Nothing was signed, so nothing can have been charged.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class PaymentInDoubtError(Exception):
    """A signed payment may have settled. Do not sign a replacement.

    Replay ``payment_signature`` with ``idempotency_key``, or look up ``tx_id``
    on-chain.
    """

    def __init__(
        self,
        message: str,
        *,
        tx_id: str,
        payment_signature: str,
        idempotency_key: str,
        requirement: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.tx_id = tx_id
        self.payment_signature = payment_signature
        self.idempotency_key = idempotency_key
        self.requirement = requirement


def _b64_json(value: str) -> Any:
    return json.loads(base64.b64decode(value))


def _json_b64(value: Any) -> str:
    # Compact separators and raw UTF-8 (no \uXXXX escapes) match JSON.stringify
    # plus TextEncoder, so the header is byte-identical to the one the JS client
    # builds for the same payment, non-ASCII post titles included.
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return base64.b64encode(text.encode("utf-8")).decode()


def decode_payment_required(header_value: str) -> dict[str, Any]:
    """Decode a ``PAYMENT-REQUIRED`` header into the v2 PaymentRequired object."""
    try:
        decoded = _b64_json(header_value)
    except (ValueError, TypeError) as exc:
        raise PaymentRefusedError("unsupported_challenge", "PAYMENT-REQUIRED is not JSON") from exc
    if (
        not isinstance(decoded, dict)
        or decoded.get("x402Version") != X402_VERSION
        or not isinstance(decoded.get("accepts"), list)
    ):
        raise PaymentRefusedError(
            "unsupported_challenge", "PAYMENT-REQUIRED is not an x402 v2 PaymentRequired object"
        )
    return decoded


def decode_payment_response(header_value: str) -> dict[str, Any]:
    """Decode a ``PAYMENT-RESPONSE`` header (the spec SettlementResponse)."""
    return _b64_json(header_value)


# Algorand's network id is its genesis hash, cut to the 32 characters CAIP-2 allows.
# Servers wrote the whole hash until the official x402 packages refused that.
_NETWORK_ID_HASH_LENGTH = 32
_ALGORAND_NETWORK_ID = re.compile(r"(algorand:[A-Za-z0-9+/]{32})(?:[A-Za-z0-9+/]{11}=)?")


def network_for_genesis_hash(genesis_hash: str) -> str:
    """CAIP-2 network id for an algod genesis hash (base64)."""
    return f"algorand:{genesis_hash[:_NETWORK_ID_HASH_LENGTH]}"


def _cut_network_id(network: str) -> str:
    """The CAIP-2 form of a network id that a server may have written whole."""
    match = _ALGORAND_NETWORK_ID.fullmatch(network)
    return match[1] if match else network


def binding_note(requirement: Mapping[str, Any]) -> bytes | None:
    """The note Plumaden requires for this option, or None for a non-Plumaden server."""
    binding = (requirement.get("extra") or {}).get("resourceBinding")
    if not isinstance(binding, str) or not binding:
        return None
    return (NOTE_PREFIX + binding).encode()


def select_requirement(
    payment_required: Mapping[str, Any],
    *,
    network: str,
    max_amount: Mapping[str, int],
    prefer_assets: Sequence[str] = (),
) -> dict[str, Any]:
    """Pick the option to pay: a preferred asset within its cap, else the first affordable.

    ``max_amount`` is a per-payment cap in base units keyed by asset id ("0" is
    ALGO). An asset with no cap is never paid.
    """
    # The challenge is untrusted input: an entry this client cannot read safely
    # is treated as not offered, so a malformed 402 becomes a refusal.
    entries = [e for e in payment_required["accepts"] if _well_formed(e)]
    if not entries:
        raise PaymentRefusedError(
            "unsupported_challenge", "PAYMENT-REQUIRED offers no well-formed payment option"
        )
    wanted = _cut_network_id(network)
    offered = [
        e for e in entries if e["scheme"] == "exact" and _cut_network_id(e["network"]) == wanted
    ]
    if not offered:
        listed = ", ".join(f"{e['scheme']}@{e['network']}" for e in entries)
        raise PaymentRefusedError(
            "network_mismatch", f'No "exact" payment option on {network}; offered: {listed}'
        )
    affordable = [
        entry
        for entry in offered
        if str(entry.get("asset")) in max_amount
        and int(entry["amount"]) <= int(max_amount[str(entry.get("asset"))])
    ]
    if not affordable:
        listed = ", ".join(f"{e['amount']} of asset {e.get('asset')}" for e in offered)
        raise PaymentRefusedError(
            "over_cap", f"Every payment option exceeds max_amount (or has no cap): {listed}"
        )
    for asset in prefer_assets:
        for entry in affordable:
            if str(entry.get("asset")) == str(asset):
                return entry
    return affordable[0]


def _well_formed(entry: Any) -> bool:
    """An ``accepts`` entry with the string fields and whole-number amount we read."""
    if not isinstance(entry, dict):
        return False
    if not all(isinstance(entry.get(k), str) and entry[k] for k in ("scheme", "network", "payTo")):
        return False
    if not encoding.is_valid_address(entry["payTo"]):
        return False
    amount, asset = entry.get("amount"), entry.get("asset")
    if not isinstance(amount, (str, int)) or isinstance(amount, bool):
        return False
    if isinstance(asset, bool) or not isinstance(asset, (str, int)):
        return False
    if not _DIGITS.fullmatch(str(amount)) or not _DIGITS.fullmatch(str(asset)):
        return False
    extra = entry.get("extra")
    if extra is not None and not isinstance(extra, dict):
        return False
    note = binding_note(entry)
    return note is None or len(note) <= MAX_NOTE_BYTES


@dataclass(frozen=True)
class Signer:
    """An Algorand account: address plus base64 private key (``algosdk`` format)."""

    address: str
    private_key: str = field(repr=False)  # never printed in logs or tracebacks

    @classmethod
    def from_mnemonic(cls, words: str) -> Signer:
        from algosdk import account, mnemonic

        key = mnemonic.to_private_key(words)
        return cls(address=account.address_from_private_key(key), private_key=key)


def build_transaction(
    *,
    requirement: Mapping[str, Any],
    sender: str,
    suggested_params: transaction.SuggestedParams,
    max_fee: int = DEFAULT_MAX_FEE,
) -> transaction.Transaction:
    """The unsigned payment for one option; refuses a fee above ``max_fee``."""
    note = binding_note(requirement)
    amount = int(requirement["amount"])
    txn: transaction.Transaction
    if str(requirement.get("asset")) == NATIVE_ASSET:
        txn = transaction.PaymentTxn(
            sender, suggested_params, requirement["payTo"], amount, note=note
        )
    else:
        txn = transaction.AssetTransferTxn(
            sender,
            suggested_params,
            requirement["payTo"],
            amount,
            int(requirement["asset"]),
            note=note,
        )
    if txn.fee > max_fee:
        raise PaymentRefusedError(
            "fee_over_cap", f"Refusing to sign: fee {txn.fee} microALGO exceeds {max_fee}"
        )
    return txn


def create_payment_signature(
    *,
    payment_required: Mapping[str, Any],
    requirement: Mapping[str, Any],
    signer: Signer,
    suggested_params: transaction.SuggestedParams,
    max_fee: int = DEFAULT_MAX_FEE,
) -> tuple[str, str]:
    """Sign one payment option. Returns ``(PAYMENT-SIGNATURE value, tx id)``.

    Refuses (``fee_over_cap``) rather than sign a fee above ``max_fee`` microALGO.
    """
    txn = build_transaction(
        requirement=requirement,
        sender=signer.address,
        suggested_params=suggested_params,
        max_fee=max_fee,
    )
    signed = AccountTransactionSigner(signer.private_key).sign_transactions([txn], [0])[0]
    body: dict[str, Any] = {
        "x402Version": X402_VERSION,
        "scheme": requirement["scheme"],
        "network": requirement["network"],
    }
    if payment_required.get("resource"):
        body["resource"] = payment_required["resource"]
    body["accepted"] = dict(requirement)
    body["payload"] = {"paymentIndex": 0, "paymentGroup": [encoding.msgpack_encode(signed)]}
    return _json_b64(body), txn.get_txid()


@dataclass
class PaidResponse:
    """The final HTTP response, plus what was paid (``tx_id`` is None if nothing was)."""

    response: httpx.Response
    tx_id: str | None = None
    requirement: dict[str, Any] | None = None
    settlement: dict[str, Any] | None = None
    receipt: dict[str, Any] | None = field(default=None)
    # The signed request that was sent, when one was: replaying it (same
    # signature and key) can never be charged twice.
    signed: PaymentInDoubtError | None = field(default=None, repr=False)

    @property
    def error_code(self) -> str | None:
        return _error_code(self.response)


# Called with the chosen option just before signing. Raise to refuse the payment
# (e.g. a budget check); return normally to allow it.
ApproveHook = Callable[[dict[str, Any]], Awaitable[None] | None]


class X402Payer:
    """Make requests that pay an x402 v2 challenge (within caps) and retry once.

    ``suggested_params`` returns algod's suggested params; the wallet's network
    is taken from their genesis hash, so a mainnet challenge is never paid from
    a testnet wallet, or the reverse.
    """

    def __init__(
        self,
        *,
        signer: Signer,
        suggested_params: Callable[[], Awaitable[transaction.SuggestedParams]],
        max_amount: Mapping[str, int],
        prefer_assets: Sequence[str] = (),
        trusted_pay_to: Sequence[str] | None = None,
        approve: ApproveHook | None = None,
        max_fee: int = DEFAULT_MAX_FEE,
    ) -> None:
        if not max_amount:
            raise TypeError("max_amount is required: a per-payment cap per asset id")
        self.signer = signer
        self.suggested_params = suggested_params
        self.max_amount = {str(k): int(v) for k, v in max_amount.items()}
        self.prefer_assets = list(prefer_assets)
        self.trusted_pay_to = list(trusted_pay_to) if trusted_pay_to is not None else None
        self.approve = approve
        self.max_fee = int(max_fee)

    async def get(
        self, client: httpx.AsyncClient, url: str, *, headers: Mapping[str, str] | None = None
    ) -> PaidResponse:
        first = await client.get(url, headers=headers)
        challenge = first.headers.get(PAYMENT_REQUIRED_HEADER)
        if first.status_code != 402 or not challenge:
            return PaidResponse(first)  # free, already entitled, or not x402 v2

        payment_required = decode_payment_required(challenge)
        params = await self.suggested_params()
        requirement = select_requirement(
            payment_required,
            network=network_for_genesis_hash(params.gh),
            max_amount=self.max_amount,
            prefer_assets=self.prefer_assets,
        )
        if requirement["payTo"] == ZERO_ADDRESS:
            raise PaymentRefusedError("zero_address", "Refusing to pay the zero address")
        if self.trusted_pay_to is not None and requirement["payTo"] not in self.trusted_pay_to:
            raise PaymentRefusedError(
                "untrusted_pay_to", f"Refusing to pay {requirement['payTo']}: not trusted"
            )
        # Build (and fee-check) the transaction before the approve hook, so a
        # transaction that could never be signed doesn't consume budget.
        build_transaction(
            requirement=requirement,
            sender=self.signer.address,
            suggested_params=params,
            max_fee=self.max_fee,
        )
        if self.approve is not None:
            approved = self.approve(requirement)
            if approved is not None:
                await approved

        signature, tx_id = create_payment_signature(
            payment_required=payment_required,
            requirement=requirement,
            signer=self.signer,
            suggested_params=params,
            max_fee=self.max_fee,
        )
        pending = PaymentInDoubtError(
            "not sent yet",
            tx_id=tx_id,
            payment_signature=signature,
            idempotency_key=str(uuid.uuid4()),
            requirement=requirement,
        )
        return await self.replay(client, url, pending, headers=headers)

    async def replay(
        self,
        client: httpx.AsyncClient,
        url: str,
        pending: PaymentInDoubtError,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> PaidResponse:
        """Send (or re-send) one signed payment with its own Idempotency-Key.

        This is the only safe answer to ``PaymentInDoubtError``: the server
        settles a given signed transaction and key at most once, so replaying
        recovers the purchase without risking a second charge. Nothing is
        signed and the approve hook is not called again.
        """
        paid_headers = {
            **(headers or {}),
            PAYMENT_SIGNATURE_HEADER: pending.payment_signature,
            "Idempotency-Key": pending.idempotency_key,
        }

        def in_doubt(message: str) -> PaymentInDoubtError:
            return PaymentInDoubtError(
                message,
                tx_id=pending.tx_id,
                payment_signature=pending.payment_signature,
                idempotency_key=pending.idempotency_key,
                requirement=pending.requirement,
            )

        try:
            response = await client.get(url, headers=paid_headers)
        except httpx.TransportError:
            try:
                # Same signed txn and key: the server settles it at most once.
                response = await client.get(url, headers=paid_headers)
            except httpx.TransportError as exc:
                raise in_doubt(f"network error after signing: {exc}") from exc

        code = _error_code(response)
        if code in IN_DOUBT_CODES or response.status_code >= 500:
            raise in_doubt(f"server reported {code or response.status_code}")

        result = PaidResponse(
            response, tx_id=pending.tx_id, requirement=pending.requirement, signed=pending
        )
        if settlement := response.headers.get(PAYMENT_RESPONSE_HEADER):
            try:
                result.settlement = decode_payment_response(settlement)
            except (ValueError, TypeError):
                pass
        if receipt := response.headers.get(RECEIPT_HEADER):
            try:
                result.receipt = json.loads(receipt)
            except ValueError:
                pass
        return result


def _error_code(response: httpx.Response) -> str | None:
    if response.status_code < 400:
        return None
    try:
        body = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    code = body.get("code") or body.get("errorCode")
    return code if isinstance(code, str) else None
