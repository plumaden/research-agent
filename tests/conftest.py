"""Shared fixtures. Keys and params mirror test/helpers.js in github.com/plumaden/x402-fetch."""

from __future__ import annotations

import base64
import json

import nacl.signing
import pytest
from algosdk import encoding, transaction

from plumaden_research_agent.x402 import Signer

TESTNET_GENESIS = "SGO1GKSzyE7IEPItTxCByw9x8FmnrCDexi9/cOUJOiI="
# The whole hash, as servers wrote it until the end of 2026, and the id CAIP-2 allows.
TESTNET = f"algorand:{TESTNET_GENESIS}"
TESTNET_CAIP2 = "algorand:SGO1GKSzyE7IEPItTxCByw9x8FmnrCDe"
MAINNET_CAIP2 = "algorand:wGHE2Pwdvd7S12BL5FaOP20EGYesN73k"
MAINNET_GENESIS = "wGHE2Pwdvd7S12BL5FaOP20EGYesN73ktiC1qzkkit8="
USDC_TESTNET = "10458941"
BINDING = "0123456789abcdef0123456789abcdef"


def signer_from_seed(byte: int) -> Signer:
    key = nacl.signing.SigningKey(bytes([byte]) * 32)
    private = base64.b64encode(bytes(key) + bytes(key.verify_key)).decode()
    return Signer(address=encoding.encode_address(bytes(key.verify_key)), private_key=private)


BUYER = signer_from_seed(7)
SELLER = signer_from_seed(9).address


def suggested_params(genesis: str = TESTNET_GENESIS) -> transaction.SuggestedParams:
    return transaction.SuggestedParams(
        fee=0,
        first=50_000_000,
        last=50_001_000,
        gh=genesis,
        gen="testnet-v1.0",
        flat_fee=False,
        min_fee=1000,
    )


def payment_required(**overrides):
    body = {
        "x402Version": 2,
        "error": "Payment required",
        "resource": {
            "url": "https://plumaden.example/api/v1/posts/premium/",
            "description": "Access to: Premium",
            "mimeType": "application/json",
        },
        "accepts": [
            {
                "scheme": "exact",
                "network": TESTNET,
                "amount": "5000000",
                "payTo": SELLER,
                "asset": "0",
                "maxTimeoutSeconds": 60,
                "extra": {"resourceBinding": BINDING},
            },
            {
                "scheme": "exact",
                "network": TESTNET,
                "amount": "1500000",
                "payTo": SELLER,
                "asset": USDC_TESTNET,
                "maxTimeoutSeconds": 60,
                "extra": {"resourceBinding": BINDING},
            },
        ],
    }
    body.update(overrides)
    return body


def to_header(value) -> str:
    return base64.b64encode(json.dumps(value).encode()).decode()


@pytest.fixture
def params_provider():
    async def provide():
        return suggested_params()

    return provide
