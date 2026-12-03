"""Run the real ADK 2 Runner with a scripted model against a fake Plumaden."""

import json

import httpx
import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from plumaden_research_agent.agent import run_research
from plumaden_research_agent.budget import Budget, algo_to_micro
from plumaden_research_agent.client import PlumadenClient
from plumaden_research_agent.x402 import PAYMENT_SIGNATURE_HEADER, X402Payer

from .conftest import BUYER, payment_required, to_header

BASE = "https://plumaden.example"


def posts():
    def challenge(slug, amount):
        body = payment_required()
        body["resource"]["url"] = f"{BASE}/api/v1/posts/{slug}/"
        body["accepts"] = [dict(body["accepts"][0], amount=str(amount))]
        return body

    return {
        "free-guide": {"premium": False, "text": "Free guide body."},
        "deep-dive": {
            "premium": True,
            "text": "Paid deep dive body.",
            "challenge": challenge("deep-dive", 300_000),
        },
        "pricey": {
            "premium": True,
            "text": "Never served.",
            "challenge": challenge("pricey", 2_000_000),
        },
    }


class FakePlumaden:
    def __init__(self):
        self.posts = posts()
        self.paid: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v1/search/":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "slug": slug,
                            "title": slug.replace("-", " ").title(),
                            "author": {"username": "writer"},
                            "is_premium": post["premium"],
                            "premium_amount": "0.3" if post["premium"] else None,
                            "premium_asset": "ALGO",
                            "teaser_html": f"<p>About {slug}</p>",
                        }
                        for slug, post in self.posts.items()
                    ]
                },
            )
        slug = path.removeprefix("/api/v1/posts/").strip("/")
        post = self.posts[slug]
        body = {
            "slug": slug,
            "title": slug.replace("-", " ").title(),
            "is_premium": post["premium"],
            "content_text": post["text"],
        }
        if not post["premium"]:
            return httpx.Response(200, json=body)
        if PAYMENT_SIGNATURE_HEADER in request.headers:
            self.paid.append(request)
            receipt = {"success": True, "accessToken": f"tok-{slug}"}
            return httpx.Response(
                200, json=body, headers={"X-Payment-Response": json.dumps(receipt)}
            )
        if request.headers.get("X-Payment-Receipt") == f"tok-{slug}":
            return httpx.Response(200, json=body)
        return httpx.Response(
            402, headers={"PAYMENT-REQUIRED": to_header(post["challenge"])}, json={}
        )


def call(name, **args):
    return types.Part(
        function_call=types.FunctionCall(id=f"c-{name}-{len(args)}", name=name, args=args)
    )


class ScriptedModel(BaseLlm):
    """Plays a fixed plan, one step per model call, then writes from what came back."""

    model: str = "scripted"
    plan: list = []

    async def generate_content_async(self, llm_request, stream=False):
        results = [
            p.function_response.response
            for c in llm_request.contents
            for p in c.parts or []
            if p.function_response
        ]
        step = len(results)
        if step < len(self.plan):
            yield LlmResponse(content=types.Content(role="model", parts=[self.plan[step]]))
            return
        yield LlmResponse(
            content=types.Content(
                role="model", parts=[types.Part.from_text(text="REPORT\n" + json.dumps(results))]
            )
        )


def setup(budget_algo="1", max_price_algo="0.5", dry_run=False, params=None):
    server = FakePlumaden()
    budget = Budget(
        total={"0": algo_to_micro(budget_algo)},
        per_purchase={"0": algo_to_micro(max_price_algo)},
        dry_run=dry_run,
    )
    payer = X402Payer(
        signer=BUYER,
        suggested_params=params,
        max_amount=budget.per_purchase,
        approve=budget.approve,
    )
    client = PlumadenClient(
        BASE, payer=payer, http=httpx.AsyncClient(transport=httpx.MockTransport(server))
    )
    return server, budget, client


PLAN = [
    call("search_plumaden", query="pricing"),
    call("read_post", slug="free-guide"),
    call("read_post", slug="deep-dive"),
    call("budget_status"),
    call("buy_post", slug="deep-dive"),
    call("buy_post", slug="pricey"),
    call("read_post", slug="deep-dive"),
]


@pytest.mark.asyncio
async def test_researches_buys_within_budget_and_refuses_the_rest(params_provider):
    server, budget, client = setup(params=params_provider)
    result = await run_research("q", client, budget, model=ScriptedModel(plan=PLAN))
    await client.aclose()

    tool_results = json.loads(result.report.removeprefix("REPORT\n"))
    search, free, locked, status, bought, refused, reread = tool_results
    assert {r["slug"] for r in search["results"]} == {"free-guide", "deep-dive", "pricey"}
    assert free["text"] == "Free guide body."
    assert locked["requires_purchase"] is True
    assert status["remaining"] == {"0": 1_000_000}
    assert bought["text"] == "Paid deep dive body."
    assert refused["refused"] == "over_cap"  # 2 ALGO is over the 0.5 per-post cap
    assert reread["text"] == "Paid deep dive body."  # re-opened by the receipt token

    assert len(server.paid) == 1
    assert result.spent == {"0": 300_000}
    assert [p["slug"] for p in result.purchases] == ["deep-dive"]
    assert result.purchases[0]["amount"] == 300_000
    assert [s["url"] for s in result.sources] == [
        f"{BASE}/posts/free-guide/",
        f"{BASE}/posts/deep-dive/",
    ]
    assert [s["paid"] for s in result.sources] == [False, True]


@pytest.mark.asyncio
async def test_a_dry_run_signs_nothing(params_provider):
    server, budget, client = setup(dry_run=True, params=params_provider)
    plan = [call("buy_post", slug="deep-dive")]
    result = await run_research("q", client, budget, model=ScriptedModel(plan=plan))
    await client.aclose()
    (refused,) = json.loads(result.report.removeprefix("REPORT\n"))
    assert refused["refused"] == "dry_run"
    assert server.paid == []
    assert result.spent == {}


@pytest.mark.asyncio
async def test_the_total_budget_holds_across_purchases(params_provider):
    server, budget, client = setup(budget_algo="0.5", params=params_provider)
    server.posts["second"] = dict(server.posts["deep-dive"])
    plan = [call("buy_post", slug="deep-dive"), call("buy_post", slug="second")]
    result = await run_research("q", client, budget, model=ScriptedModel(plan=plan))
    await client.aclose()
    first, second = json.loads(result.report.removeprefix("REPORT\n"))
    assert first["text"]
    assert second["refused"] == "over_budget"  # 0.3 + 0.3 > 0.5
    assert len(server.paid) == 1


@pytest.mark.asyncio
async def test_without_a_wallet_the_agent_is_told_and_carries_on():
    server = FakePlumaden()
    budget = Budget(total={"0": 0}, per_purchase={"0": 0})
    client = PlumadenClient(BASE, http=httpx.AsyncClient(transport=httpx.MockTransport(server)))
    plan = [call("buy_post", slug="deep-dive"), call("read_post", slug="free-guide")]
    result = await run_research("q", client, budget, model=ScriptedModel(plan=plan))
    await client.aclose()
    refused, free = json.loads(result.report.removeprefix("REPORT\n"))
    assert refused["refused"] == "no_wallet"
    assert free["text"] == "Free guide body."
    assert server.paid == []


class FlakyPlumaden(FakePlumaden):
    """Answers the first paid requests with scripted responses, then settles."""

    def __init__(self, answers):
        super().__init__()
        self.answers = list(answers)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if PAYMENT_SIGNATURE_HEADER in request.headers and self.answers:
            self.paid.append(request)
            return self.answers.pop(0)
        return super().__call__(request)


def in_doubt_answer():
    return httpx.Response(409, json={"x402Version": 2, "error": "x", "code": "payment_in_doubt"})


def flaky_setup(answers, params):
    server = FlakyPlumaden(answers)
    budget = Budget(total={"0": algo_to_micro("1")}, per_purchase={"0": algo_to_micro("0.5")})
    payer = X402Payer(
        signer=BUYER,
        suggested_params=params,
        max_amount=budget.per_purchase,
        approve=budget.approve,
    )
    client = PlumadenClient(
        BASE, payer=payer, http=httpx.AsyncClient(transport=httpx.MockTransport(server))
    )
    return server, budget, client


def signatures(server):
    return {
        (r.headers[PAYMENT_SIGNATURE_HEADER], r.headers["Idempotency-Key"]) for r in server.paid
    }


@pytest.mark.asyncio
async def test_an_in_doubt_purchase_is_recovered_by_replay_never_re_signed(params_provider):
    server, budget, client = flaky_setup([in_doubt_answer()], params_provider)
    plan = [call("buy_post", slug="deep-dive"), call("buy_post", slug="deep-dive")]
    result = await run_research("q", client, budget, model=ScriptedModel(plan=plan))
    await client.aclose()
    doubt, recovered = json.loads(result.report.removeprefix("REPORT\n"))
    assert doubt["refused"] == "payment_in_doubt"
    assert recovered["text"] == "Paid deep dive body."
    assert len(server.paid) == 2
    assert len(signatures(server)) == 1  # one signed payment, one key, sent twice
    assert result.spent == {"0": 300_000}  # counted once
    assert [(p["slug"], p["status"]) for p in result.purchases] == [("deep-dive", "paid")]
    assert client.in_doubt == {}


@pytest.mark.asyncio
async def test_repeated_doubt_keeps_replaying_the_same_payment(params_provider):
    server, budget, client = flaky_setup([in_doubt_answer()] * 3, params_provider)
    plan = [call("buy_post", slug="deep-dive")] * 3
    result = await run_research("q", client, budget, model=ScriptedModel(plan=plan))
    await client.aclose()
    outcomes = json.loads(result.report.removeprefix("REPORT\n"))
    assert [o["refused"] for o in outcomes] == ["payment_in_doubt"] * 3
    assert len(signatures(server)) == 1
    assert result.spent == {"0": 300_000}
    assert [(p["slug"], p["status"]) for p in result.purchases] == [("deep-dive", "in_doubt")]


@pytest.mark.asyncio
async def test_a_definite_refusal_on_replay_still_never_signs_a_new_payment(params_provider):
    rejected = httpx.Response(
        402, json={"x402Version": 2, "error": "no", "code": "settlement_failed"}
    )
    server, budget, client = flaky_setup([in_doubt_answer(), rejected], params_provider)
    plan = [call("buy_post", slug="deep-dive")] * 3
    await run_research("q", client, budget, model=ScriptedModel(plan=plan))
    await client.aclose()
    assert len(server.paid) == 3
    assert len(signatures(server)) == 1  # the third attempt replays, it does not re-sign


@pytest.mark.asyncio
async def test_a_refused_signed_payment_keeps_its_tx_id_and_is_never_re_signed(params_provider):
    rejected = httpx.Response(
        402, json={"x402Version": 2, "error": "no", "code": "invalid_resource_binding"}
    )
    server, budget, client = flaky_setup([rejected, rejected], params_provider)
    plan = [call("buy_post", slug="deep-dive"), call("buy_post", slug="deep-dive")]
    result = await run_research("q", client, budget, model=ScriptedModel(plan=plan))
    await client.aclose()
    first, second = json.loads(result.report.removeprefix("REPORT\n"))
    assert first["refused"] == second["refused"] == "invalid_resource_binding"
    (entry,) = result.purchases
    assert entry["status"] == "rejected"
    assert entry["tx_id"] == decode_tx_id(server.paid[0])
    assert result.spent == {"0": 300_000}  # signed, so it stays counted
    assert len(signatures(server)) == 1  # the retry replayed, it did not re-sign


@pytest.mark.asyncio
async def test_a_bought_post_is_never_paid_for_twice_even_without_a_receipt(params_provider):
    no_token = httpx.Response(
        200,
        json={"slug": "deep-dive", "title": "Deep Dive", "is_premium": True, "content_text": "x"},
    )
    server, budget, client = flaky_setup([no_token], params_provider)
    plan = [call("buy_post", slug="deep-dive"), call("buy_post", slug="deep-dive")]
    result = await run_research("q", client, budget, model=ScriptedModel(plan=plan))
    await client.aclose()
    assert len(server.paid) == 1
    assert result.spent == {"0": 300_000}
    assert [(p["slug"], p["status"]) for p in result.purchases] == [("deep-dive", "paid")]


def decode_tx_id(request):
    import base64

    from algosdk import encoding

    body = json.loads(base64.b64decode(request.headers[PAYMENT_SIGNATURE_HEADER]))
    return encoding.msgpack_decode(body["payload"]["paymentGroup"][0]).get_txid()


@pytest.mark.asyncio
async def test_concurrent_buys_of_one_post_sign_one_payment(params_provider):
    import asyncio

    async def slow_params():
        await asyncio.sleep(0.01)  # lets the second buy run while the first awaits algod
        return await params_provider()

    server, budget, client = setup(params=slow_params)
    first, second = await asyncio.gather(client.buy("deep-dive"), client.buy("deep-dive"))
    await client.aclose()
    assert first is second
    assert len(server.paid) == 1
    assert budget.spent == {"0": 300_000}


@pytest.mark.asyncio
async def test_an_unexpected_error_in_a_purchase_is_returned_not_raised(params_provider):
    async def broken():
        raise ValueError("algod sent nonsense")

    server, budget, client = setup(params=broken)
    plan = [call("buy_post", slug="deep-dive"), call("read_post", slug="free-guide")]
    result = await run_research("q", client, budget, model=ScriptedModel(plan=plan))
    await client.aclose()
    failed, read = json.loads(result.report.removeprefix("REPORT\n"))
    assert "algod sent nonsense" in failed["error"]
    assert read["text"] == "Free guide body."
    assert server.paid == []
