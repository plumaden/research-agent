"""Plumaden's public REST API, as the research agent uses it.

Search and read go over plain HTTP; a premium read that answers 402 is paid by
``X402Payer`` only when ``buy`` is asked for. With a ``plm_`` API key (scopes
``search`` and ``purchase``) the server also enforces the key's daily spend
caps. Without one, purchases are anonymous and the receipt token kept here
re-opens a bought post for the rest of the run.
"""

from __future__ import annotations

import asyncio
import html
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

from .x402 import PaidResponse, PaymentInDoubtError, X402Payer

USER_AGENT = "plumaden-research-agent/0.1"
_TAG = re.compile(r"<[^>]+>")


def html_to_text(value: str | None) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", value or ""))).strip()


class PurchaseRejectedError(Exception):
    """The server refused a payment that was signed and sent.

    The amount stays counted against the budget: the client cannot tell
    whether the transaction reached the chain. ``tx_id`` is what to look up.
    """

    def __init__(self, code: str, *, tx_id: str, status_code: int) -> None:
        super().__init__(f"payment refused by the server ({code}); tx {tx_id}")
        self.code = code
        self.tx_id = tx_id
        self.status_code = status_code


@dataclass
class Article:
    slug: str
    title: str
    url: str
    text: str
    is_premium: bool
    paid_tx_id: str | None = None
    paid_amount: int | None = None
    paid_asset: str | None = None


class PlumadenClient:
    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        payer: X402Payer | None = None,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.http = http or httpx.AsyncClient(timeout=httpx.Timeout(30.0))
        self.headers = headers
        self.payer = payer
        self.receipts: dict[str, str] = {}
        # Purchases whose outcome is unknown, by slug, kept for replay.
        self.in_doubt: dict[str, PaymentInDoubtError] = {}
        self.bought: dict[str, Article] = {}
        # One purchase per slug at a time: ADK runs parallel tool calls
        # concurrently, and two buys of one post must not both sign.
        self._buy_locks: dict[str, asyncio.Lock] = {}

    def post_url(self, slug: str) -> str:
        return f"{self.base_url}/posts/{quote(slug, safe='')}/"

    def _api(self, path: str) -> str:
        return f"{self.base_url}/api/v1/{path}"

    async def search(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        response = await self.http.get(
            self._api("search/"),
            params={"q": query, "page_size": max(1, min(limit, 20))},
            headers=self.headers,
        )
        response.raise_for_status()
        return [
            {
                "slug": post["slug"],
                "title": post["title"],
                "author": (post.get("author") or {}).get("username"),
                "is_premium": bool(post.get("is_premium")),
                "price": _price(post),
                "teaser": html_to_text(post.get("teaser_html"))[:400],
                "url": self.post_url(post["slug"]),
            }
            for post in response.json().get("results", [])
        ]

    def _post_headers(self, slug: str) -> dict[str, str]:
        headers = dict(self.headers)
        if token := self.receipts.get(slug):
            headers["X-Payment-Receipt"] = token
        return headers

    async def read(self, slug: str) -> Article | dict[str, Any]:
        """The full post if free or already bought; otherwise its price, unpaid."""
        url = self._api(f"posts/{quote(slug, safe='')}/")
        response = await self.http.get(url, headers=self._post_headers(slug))
        if response.status_code == 402:
            return {"slug": slug, "requires_purchase": True, "url": self.post_url(slug)}
        response.raise_for_status()
        return self._article(response.json())

    async def buy(self, slug: str) -> Article:
        """Read a post, paying its 402 through the payer (whose hooks may refuse).

        A post is paid for at most once per run: a bought post is served from
        memory, and a post whose payment is in doubt or was refused only ever
        replays that same signed payment.
        """
        if self.payer is None:
            raise RuntimeError("no wallet configured: this run cannot buy")
        lock = self._buy_locks.setdefault(slug, asyncio.Lock())
        async with lock:
            return await self._buy_locked(slug, self.payer)

    async def _buy_locked(self, slug: str, payer: X402Payer) -> Article:
        if (bought := self.bought.get(slug)) is not None:
            return bought
        url = self._api(f"posts/{quote(slug, safe='')}/")
        headers = self._post_headers(slug)
        paid: PaidResponse
        try:
            if (pending := self.in_doubt.get(slug)) is not None:
                # A payment for this post may already be on-chain: replay that
                # exact signed request and key, never sign a second payment.
                paid = await payer.replay(self.http, url, pending, headers=headers)
            else:
                paid = await payer.get(self.http, url, headers=headers)
        except PaymentInDoubtError as exc:
            self.in_doubt[slug] = exc
            raise
        if not paid.response.is_success:
            signed = paid.signed
            if signed is None:  # nothing was signed: a plain HTTP error
                paid.response.raise_for_status()
                raise httpx.HTTPStatusError(
                    f"HTTP {paid.response.status_code}",
                    request=paid.response.request,
                    response=paid.response,
                )
            # A signed payment was refused. Keep it for replay, so no fresh
            # payment is ever signed for this post, and surface its tx id.
            self.in_doubt[slug] = signed
            raise PurchaseRejectedError(
                paid.error_code or f"http_{paid.response.status_code}",
                tx_id=signed.tx_id,
                status_code=paid.response.status_code,
            )
        self.in_doubt.pop(slug, None)
        if paid.receipt and (token := paid.receipt.get("accessToken")):
            self.receipts[slug] = token
        article = self._article(paid.response.json())
        article.paid_tx_id = paid.tx_id
        if paid.requirement is not None:
            article.paid_amount = int(paid.requirement["amount"])
            article.paid_asset = str(paid.requirement.get("asset"))
        self.bought[slug] = article
        return article

    def _article(self, post: dict[str, Any]) -> Article:
        text = post.get("content_text") or html_to_text(post.get("content_html"))
        return Article(
            slug=post["slug"],
            title=post["title"],
            url=self.post_url(post["slug"]),
            text=text,
            is_premium=bool(post.get("is_premium")),
        )

    async def aclose(self) -> None:
        await self.http.aclose()


def _price(post: dict[str, Any]) -> str | None:
    if not post.get("is_premium") or post.get("premium_amount") in (None, ""):
        return None
    return f"{post['premium_amount']} {post.get('premium_asset') or 'ALGO'}"
