"""The research loop: an ADK 2 agent with four tools over Plumaden.

The model plans queries, picks posts and writes the report. Every rule about
money lives in tool code: ``buy_post`` goes through ``Budget.approve`` (total and
per-purchase caps, dry run) and ``X402Payer`` (network check, recipient check,
one signature per purchase). A refused purchase comes back to the model as a
tool result; it cannot talk its way past it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx
from google.adk.agents import Agent
from google.adk.agents.run_config import RunConfig
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .budget import Budget
from .client import Article, PlumadenClient, PurchaseRejectedError
from .x402 import PaymentInDoubtError, PaymentRefusedError

DEFAULT_MODEL = "gemini/gemini-3.5-flash"  # any LiteLLM model id works
MAX_ARTICLE_CHARS = 6000
MAX_LLM_CALLS = 30

INSTRUCTION = """\
You are a research assistant working on Plumaden, a marketplace of articles.
Answer the user's question using Plumaden articles as your sources.

1. Call search_plumaden with two to four focused queries.
2. Read the most relevant free posts with read_post.
3. A premium post costs money. Call buy_post only for a post whose teaser shows
   it is clearly relevant and adds something the free posts do not. Check
   budget_status first. If a purchase is refused, do not retry it; move on.
4. Write the answer in Markdown. Cite every claim with the post's URL, as
   [title](url). Use only what the tools returned; if the sources do not answer
   the question, say so plainly. Mention which posts were bought.
"""


@dataclass
class ResearchResult:
    report: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    purchases: list[dict[str, Any]] = field(default_factory=list)
    spent: dict[str, int] = field(default_factory=dict)


def build_agent(
    client: PlumadenClient,
    budget: Budget,
    *,
    model: str | BaseLlm = DEFAULT_MODEL,
    sources: list[dict[str, Any]] | None = None,
) -> Agent:
    """Build the agent. ``sources`` collects every article the tools returned."""
    seen = sources if sources is not None else []

    def remember(article: Article) -> dict[str, Any]:
        if all(s["url"] != article.url for s in seen):
            seen.append(
                {"title": article.title, "url": article.url, "paid": bool(article.paid_tx_id)}
            )
        return {
            "slug": article.slug,
            "title": article.title,
            "url": article.url,
            "text": article.text[:MAX_ARTICLE_CHARS],
            "truncated": len(article.text) > MAX_ARTICLE_CHARS,
        }

    async def search_plumaden(query: str) -> dict[str, Any]:
        """Search Plumaden articles. Returns titles, teasers, URLs and prices.

        Args:
            query: keywords or a natural-language topic.
        """
        try:
            return {"results": await client.search(query)}
        except httpx.HTTPError as exc:
            return {"error": f"search failed: {exc}"}

    async def read_post(slug: str) -> dict[str, Any]:
        """Read a post's full text. Premium posts not yet bought return requires_purchase.

        Args:
            slug: the post's slug, from search results.
        """
        try:
            result = await client.read(slug)
        except httpx.HTTPError as exc:
            return {"error": f"read failed: {exc}"}
        return result if isinstance(result, dict) else remember(result)

    async def buy_post(slug: str) -> dict[str, Any]:
        """Buy a premium post with the agent's wallet and return its full text.

        Spends real money within the run's budget; refusals are final.

        Args:
            slug: the post's slug, from search results.
        """
        if client.payer is None:
            return {
                "refused": "no_wallet",
                "reason": "This run has no wallet; it reads free posts only.",
            }
        try:
            article = await client.buy(slug)
        except PaymentRefusedError as exc:
            return {"refused": exc.code, "reason": str(exc)}
        except PaymentInDoubtError as exc:
            if not any(p["slug"] == slug for p in budget.purchases):
                budget.purchases.append({"slug": slug, "tx_id": exc.tx_id, "status": "in_doubt"})
            return {
                "refused": "payment_in_doubt",
                "reason": (
                    "The payment may have gone through. Calling buy_post again for this post"
                    " re-sends the same signed payment, which is never charged twice."
                ),
            }
        except PurchaseRejectedError as exc:
            if not any(p["slug"] == slug for p in budget.purchases):
                budget.purchases.append(
                    {"slug": slug, "tx_id": exc.tx_id, "status": "rejected", "code": exc.code}
                )
            return {"refused": exc.code, "reason": str(exc)}
        except httpx.HTTPError as exc:
            return {"error": f"purchase failed: {exc}"}
        except Exception as exc:  # untrusted server input must not crash the run
            return {"error": f"purchase failed: {type(exc).__name__}: {exc}"}
        if article.paid_tx_id:
            entry = {
                "slug": article.slug,
                "title": article.title,
                "url": article.url,
                "tx_id": article.paid_tx_id,
                "amount": article.paid_amount,
                "asset": article.paid_asset,
                "status": "paid",
            }
            # A recovered in-doubt purchase updates its entry rather than adding one.
            earlier = [p for p in budget.purchases if p["slug"] == slug]
            if earlier:
                earlier[0].update(entry)
            else:
                budget.purchases.append(entry)
        return remember(article)

    def budget_status() -> dict[str, Any]:
        """How much of the run's budget is spent and left, in base units (microALGO)."""
        return {**budget.summary(), "dry_run": budget.dry_run}

    if isinstance(model, str):
        from google.adk.models.lite_llm import LiteLlm

        model = LiteLlm(model=model)
    return Agent(
        name="plumaden_research",
        model=model,
        instruction=INSTRUCTION,
        tools=[search_plumaden, read_post, buy_post, budget_status],
    )


async def run_research(
    question: str,
    client: PlumadenClient,
    budget: Budget,
    *,
    model: str | BaseLlm = DEFAULT_MODEL,
) -> ResearchResult:
    sources: list[dict[str, Any]] = []
    agent = build_agent(client, budget, model=model, sources=sources)
    sessions = InMemorySessionService()
    session = await sessions.create_session(app_name="plumaden_research", user_id="local")
    runner = Runner(agent=agent, app_name="plumaden_research", session_service=sessions)
    report = ""
    async for event in runner.run_async(
        user_id="local",
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part.from_text(text=question)]),
        run_config=RunConfig(max_llm_calls=MAX_LLM_CALLS),
    ):
        if event.is_final_response() and event.content and event.content.parts:
            report = "".join(p.text or "" for p in event.content.parts if not p.thought)
    await runner.close()
    return ResearchResult(
        report=report.strip(),
        sources=sources,
        purchases=list(budget.purchases),
        spent=dict(budget.spent),
    )
