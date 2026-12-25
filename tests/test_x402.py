import base64
import json
from pathlib import Path

import httpx
import pytest
from algosdk import encoding

from plumaden_research_agent.budget import Budget
from plumaden_research_agent.x402 import (
    PAYMENT_SIGNATURE_HEADER,
    ZERO_ADDRESS,
    PaymentInDoubtError,
    PaymentRefusedError,
    X402Payer,
    binding_note,
    create_payment_signature,
    decode_payment_required,
    network_for_genesis_hash,
    select_requirement,
)

from .conftest import (
    BINDING,
    BUYER,
    MAINNET_CAIP2,
    MAINNET_GENESIS,
    SELLER,
    TESTNET,
    TESTNET_CAIP2,
    TESTNET_GENESIS,
    USDC_TESTNET,
    payment_required,
    suggested_params,
    to_header,
)

URL = "https://plumaden.example/api/v1/posts/premium/"
JS_FIXTURE = Path(__file__).resolve().parent / "fixtures/js-signed-payment.json"


def decode_signature(header: str):
    body = json.loads(base64.b64decode(header))
    signed = encoding.msgpack_decode(body["payload"]["paymentGroup"][0])
    return body, signed.transaction


def test_decode_rejects_a_non_v2_challenge():
    with pytest.raises(PaymentRefusedError) as exc:
        decode_payment_required(to_header({"x402Version": 1, "accepts": []}))
    assert exc.value.code == "unsupported_challenge"


def test_binding_note_is_written_and_absent_without_a_binding():
    assert binding_note({"extra": {"resourceBinding": BINDING}}) == (
        b"x402-payment-v2:" + BINDING.encode()
    )
    assert binding_note({"extra": {}}) is None


def test_select_prefers_an_asset_within_its_cap():
    challenge = payment_required()
    caps = {"0": 10_000_000, USDC_TESTNET: 2_000_000}
    assert select_requirement(challenge, network=TESTNET, max_amount=caps)["asset"] == "0"
    picked = select_requirement(
        challenge, network=TESTNET, max_amount=caps, prefer_assets=[USDC_TESTNET]
    )
    assert picked["asset"] == USDC_TESTNET


@pytest.mark.parametrize(
    ("network", "caps", "code"),
    [
        (f"algorand:{MAINNET_GENESIS}", {"0": 10_000_000}, "network_mismatch"),
        (TESTNET, {"0": 4_999_999}, "over_cap"),
        (TESTNET, {"31566704": 10**9}, "over_cap"),  # an asset nobody offers
    ],
)
def test_select_refuses(network, caps, code):
    with pytest.raises(PaymentRefusedError) as exc:
        select_requirement(payment_required(), network=network, max_amount=caps)
    assert exc.value.code == code


def offered_on(network: str) -> dict:
    challenge = payment_required()
    challenge["accepts"] = [{**entry, "network": network} for entry in challenge["accepts"]]
    return challenge


def test_the_network_id_is_the_first_32_characters_of_the_genesis_hash():
    assert network_for_genesis_hash(TESTNET_GENESIS) == TESTNET_CAIP2


@pytest.mark.parametrize("wanted", [TESTNET_CAIP2, TESTNET])
@pytest.mark.parametrize("offered", [TESTNET_CAIP2, TESTNET])
def test_select_reads_a_network_id_written_either_way(offered, wanted):
    picked = select_requirement(offered_on(offered), network=wanted, max_amount={"0": 10_000_000})
    assert picked["network"] == offered


def test_signature_pays_the_offer_with_the_binding_note():
    challenge = payment_required()
    header, tx_id = create_payment_signature(
        payment_required=challenge,
        requirement=challenge["accepts"][0],
        signer=BUYER,
        suggested_params=suggested_params(),
    )
    body, txn = decode_signature(header)
    assert body["x402Version"] == 2
    assert body["accepted"] == challenge["accepts"][0]
    assert body["resource"] == challenge["resource"]
    assert txn.sender == BUYER.address
    assert txn.receiver == SELLER
    assert txn.amt == 5_000_000
    assert txn.note == b"x402-payment-v2:" + BINDING.encode()
    assert txn.get_txid() == tx_id


def test_an_asa_offer_signs_an_asset_transfer():
    challenge = payment_required()
    header, _ = create_payment_signature(
        payment_required=challenge,
        requirement=challenge["accepts"][1],
        signer=BUYER,
        suggested_params=suggested_params(),
    )
    _, txn = decode_signature(header)
    assert txn.index == int(USDC_TESTNET)
    assert txn.amount == 1_500_000


def test_signs_exactly_what_the_js_client_signs():
    # Same keys, params and challenge as the JS fixture: the signed payment,
    # and the whole header, must be identical.
    fixture = json.loads(JS_FIXTURE.read_text())
    challenge = payment_required()
    header, tx_id = create_payment_signature(
        payment_required=challenge,
        requirement=challenge["accepts"][0],
        signer=BUYER,
        suggested_params=suggested_params(),
    )
    assert tx_id == fixture["txId"]
    assert header == fixture["header"]


class Server:
    """A fake paywall: 402 until a PAYMENT-SIGNATURE arrives, then a scripted answer."""

    def __init__(self, paid_responses=None, challenge=None):
        self.requests: list[httpx.Request] = []
        self.paid_responses = list(paid_responses or [httpx.Response(200, json={"ok": True})])
        self.challenge = challenge or payment_required()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if PAYMENT_SIGNATURE_HEADER not in request.headers:
            return httpx.Response(
                402, headers={"PAYMENT-REQUIRED": to_header(self.challenge)}, json={}
            )
        answer = self.paid_responses.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    @property
    def paid(self):
        return [r for r in self.requests if PAYMENT_SIGNATURE_HEADER in r.headers]


def client_for(server) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(server))


def payer(params_provider, **kwargs):
    kwargs.setdefault("max_amount", {"0": 10_000_000})
    return X402Payer(signer=BUYER, suggested_params=params_provider, **kwargs)


@pytest.mark.asyncio
async def test_a_free_response_passes_through_unpaid(params_provider):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"free": True}))
    ) as client:
        result = await payer(params_provider).get(client, URL)
    assert result.tx_id is None
    assert result.response.json() == {"free": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("network", [TESTNET_CAIP2, TESTNET])
async def test_pays_in_the_form_the_server_writes(params_provider, network):
    server = Server(challenge=offered_on(network))
    async with client_for(server) as client:
        await payer(params_provider).get(client, URL)
    body, _ = decode_signature(server.paid[0].headers[PAYMENT_SIGNATURE_HEADER])
    assert body["network"] == body["accepted"]["network"] == network


@pytest.mark.asyncio
@pytest.mark.parametrize("network", [MAINNET_CAIP2, TESTNET_CAIP2[:-1], "algorand:"])
async def test_never_pays_another_network(params_provider, network):
    server = Server(challenge=offered_on(network))
    async with client_for(server) as client:
        with pytest.raises(PaymentRefusedError) as exc:
            await payer(params_provider).get(client, URL)
    assert exc.value.code == "network_mismatch"
    assert server.paid == []


@pytest.mark.asyncio
async def test_pays_once_and_returns_the_receipt(params_provider):
    receipt = {"success": True, "txId": "T", "accessToken": "tok"}
    server = Server(
        [
            httpx.Response(
                200, json={"ok": True}, headers={"X-Payment-Response": json.dumps(receipt)}
            )
        ]
    )
    async with client_for(server) as client:
        result = await payer(params_provider).get(client, URL)
    assert result.response.status_code == 200
    assert result.receipt == receipt
    assert len(server.paid) == 1
    assert server.paid[0].headers["Idempotency-Key"]
    _, txn = decode_signature(server.paid[0].headers[PAYMENT_SIGNATURE_HEADER])
    assert txn.get_txid() == result.tx_id


@pytest.mark.asyncio
async def test_a_network_error_resends_the_identical_signed_request(params_provider):
    server = Server([httpx.ConnectError("reset"), httpx.Response(200, json={"ok": True})])
    async with client_for(server) as client:
        result = await payer(params_provider).get(client, URL)
    assert result.response.status_code == 200
    first, second = server.paid
    assert first.headers[PAYMENT_SIGNATURE_HEADER] == second.headers[PAYMENT_SIGNATURE_HEADER]
    assert first.headers["Idempotency-Key"] == second.headers["Idempotency-Key"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(409, json={"x402Version": 2, "error": "x", "code": "payment_in_doubt"}),
        httpx.Response(409, json={"error": "x", "errorCode": "purchase_in_flight"}),
        httpx.Response(502, text="bad gateway"),
    ],
)
async def test_an_in_doubt_answer_is_never_re_signed(params_provider, answer):
    server = Server([answer])
    async with client_for(server) as client:
        with pytest.raises(PaymentInDoubtError) as exc:
            await payer(params_provider).get(client, URL)
    assert len(server.paid) == 1
    assert exc.value.payment_signature == server.paid[0].headers[PAYMENT_SIGNATURE_HEADER]
    assert exc.value.tx_id


@pytest.mark.asyncio
async def test_two_network_errors_raise_in_doubt_with_what_to_replay(params_provider):
    server = Server([httpx.ConnectError("a"), httpx.ConnectError("b")])
    async with client_for(server) as client:
        with pytest.raises(PaymentInDoubtError) as exc:
            await payer(params_provider).get(client, URL)
    assert exc.value.idempotency_key == server.paid[0].headers["Idempotency-Key"]


@pytest.mark.asyncio
async def test_an_untrusted_recipient_is_refused_before_signing(params_provider):
    server = Server()
    async with client_for(server) as client:
        with pytest.raises(PaymentRefusedError) as exc:
            await payer(params_provider, trusted_pay_to=[BUYER.address]).get(client, URL)
    assert exc.value.code == "untrusted_pay_to"
    assert server.paid == []


@pytest.mark.asyncio
async def test_the_zero_address_is_never_paid(params_provider):
    burn = payment_required()
    burn["accepts"][0]["payTo"] = ZERO_ADDRESS
    server = Server(challenge=burn)
    async with client_for(server) as client:
        with pytest.raises(PaymentRefusedError) as exc:
            await payer(params_provider).get(client, URL)
    assert exc.value.code == "zero_address"
    assert server.paid == []


@pytest.mark.asyncio
async def test_a_mainnet_challenge_is_never_paid_from_a_testnet_wallet(params_provider):
    mainnet = payment_required()
    for entry in mainnet["accepts"]:
        entry["network"] = f"algorand:{MAINNET_GENESIS}"
    server = Server(challenge=mainnet)
    async with client_for(server) as client:
        with pytest.raises(PaymentRefusedError) as exc:
            await payer(params_provider).get(client, URL)
    assert exc.value.code == "network_mismatch"
    assert server.paid == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budget", "code"),
    [
        (Budget(total={"0": 4_000_000}, per_purchase={"0": 10_000_000}), "over_budget"),
        (Budget(total={"0": 50_000_000}, per_purchase={"0": 1_000_000}), "over_per_purchase_cap"),
        (Budget(total={"0": 50_000_000}, per_purchase={"0": 10_000_000}, dry_run=True), "dry_run"),
    ],
)
async def test_the_budget_refuses_before_anything_is_signed(params_provider, budget, code):
    server = Server()
    async with client_for(server) as client:
        with pytest.raises(PaymentRefusedError) as exc:
            await payer(params_provider, approve=budget.approve).get(client, URL)
    assert exc.value.code == code
    assert server.paid == []
    assert budget.spent == {}


@pytest.mark.asyncio
async def test_budget_counts_a_signed_payment_even_when_the_answer_is_in_doubt(params_provider):
    budget = Budget(total={"0": 12_000_000}, per_purchase={"0": 10_000_000})
    server = Server([httpx.Response(502, text="x")])
    async with client_for(server) as client:
        with pytest.raises(PaymentInDoubtError):
            await payer(params_provider, approve=budget.approve).get(client, URL)
    assert budget.spent == {"0": 5_000_000}
    assert budget.remaining("0") == 7_000_000


NONASCII_FIXTURE = Path(__file__).resolve().parent / "fixtures/js-nonascii-payment.json"


def test_a_non_ascii_title_still_signs_byte_identically_to_js():
    # resource.description carries the post title, often non-ASCII: JSON.stringify
    # writes raw UTF-8, so \uXXXX escapes here would change the header.
    fixture = json.loads(NONASCII_FIXTURE.read_text())
    challenge = payment_required()
    challenge["resource"]["description"] = fixture["description"]
    header, tx_id = create_payment_signature(
        payment_required=challenge,
        requirement=challenge["accepts"][0],
        signer=BUYER,
        suggested_params=suggested_params(),
    )
    assert tx_id == fixture["txId"]
    assert header == fixture["header"]


def test_signer_repr_never_shows_the_private_key():
    assert BUYER.private_key not in repr(BUYER)
    assert BUYER.address in repr(BUYER)


def good_entry(**overrides):
    return {**payment_required()["accepts"][0], **overrides}


@pytest.mark.parametrize(
    "bad",
    [
        "not-a-dict",
        {k: v for k, v in good_entry().items() if k != "amount"},
        good_entry(amount="5 ALGO"),
        good_entry(amount=True),
        good_entry(payTo=None),
        good_entry(scheme=7),
        good_entry(asset="ALGO"),
        good_entry(extra="binding"),
    ],
)
def test_a_malformed_offer_is_refused_not_crashed_on(bad):
    with pytest.raises(PaymentRefusedError) as exc:
        select_requirement(
            payment_required(accepts=[bad]), network=TESTNET, max_amount={"0": 10**9}
        )
    assert exc.value.code == "unsupported_challenge"


def test_a_malformed_offer_beside_a_good_one_is_skipped():
    challenge = payment_required(accepts=[good_entry(amount=None), good_entry()])
    picked = select_requirement(challenge, network=TESTNET, max_amount={"0": 10**9})
    assert picked == good_entry()


@pytest.mark.asyncio
async def test_the_payer_turns_a_malformed_402_into_a_refusal(params_provider):
    server = Server(challenge=payment_required(accepts=[{"scheme": "exact"}]))
    async with client_for(server) as client:
        with pytest.raises(PaymentRefusedError) as exc:
            await payer(params_provider).get(client, URL)
    assert exc.value.code == "unsupported_challenge"
    assert server.paid == []


@pytest.mark.parametrize(
    "patch",
    [
        {"amount": "²"},  # str.isdigit() accepts it; int() does not
        {"amount": "1.5"},
        {"amount": "-1"},
        {"asset": "usdc"},
        {"payTo": "NOT-AN-ADDRESS"},
        {"extra": {"resourceBinding": "x" * 1100}},  # note over Algorand's 1024 bytes
    ],
)
def test_a_malformed_offer_is_refused_not_raised(patch):
    challenge = payment_required()
    challenge["accepts"] = [dict(challenge["accepts"][0], **patch)]
    with pytest.raises(PaymentRefusedError) as exc:
        select_requirement(challenge, network=TESTNET, max_amount={"0": 10**9})
    assert exc.value.code == "unsupported_challenge"


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["settlement_failed", "reconciliation_miss"])
async def test_settlement_failures_are_in_doubt_not_plain_answers(params_provider, code):
    server = Server([httpx.Response(402, json={"code": code})])
    async with client_for(server) as client:
        with pytest.raises(PaymentInDoubtError):
            await payer(params_provider).get(client, URL)
    assert len(server.paid) == 1


@pytest.mark.asyncio
async def test_a_fee_over_the_cap_is_refused_before_the_budget_is_touched():
    async def congested():
        params = suggested_params()
        params.fee = 1000  # per byte: ~250,000 microALGO for a payment
        return params

    budget = Budget(total={"0": 50_000_000}, per_purchase={"0": 10_000_000})
    server = Server()
    async with client_for(server) as client:
        with pytest.raises(PaymentRefusedError) as exc:
            await payer(congested, approve=budget.approve).get(client, URL)
    assert exc.value.code == "fee_over_cap"
    assert server.paid == []
    assert budget.spent == {}
