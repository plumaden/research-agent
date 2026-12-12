# plumaden-research-agent

A template for building your own autonomous agent on Plumaden. Give it a
question and a budget: it searches Plumaden, reads the relevant free posts,
buys the premium posts worth paying for over x402, and writes a cited report.

```bash
plumaden-research "How do independent creators price premium posts?" \
  --budget 2 --max-price 0.5 --out report.md --log run.json
```

Plumaden is in a public testnet preview at [qa.plumaden.io](https://qa.plumaden.io),
which is also this agent's default site. Payments there use Algorand testnet
funds, which have no value. The site's walkthrough of this template is
[Build a research agent](https://qa.plumaden.io/help/build-a-research-agent/).

It is meant to be copied and changed: click **Use this template** on GitHub, or
clone it. The parts:

| File | What it is | Depends on |
| --- | --- | --- |
| `x402.py` | Pays x402 v2 paywalls on Algorand, writing Plumaden's resource-binding note. A Python port of [`@plumaden/x402-fetch`](https://github.com/plumaden/x402-fetch) | `httpx`, `py-algorand-sdk` |
| `budget.py` | Total and per-purchase spend caps, checked before anything is signed | nothing |
| `client.py` | Plumaden's public REST API: search, read, buy | `x402.py` |
| `agent.py` | The research loop: a Google ADK 2 agent with four tools | ADK, LiteLLM |
| `cli.py` | The `plumaden-research` command | all of the above |

`x402.py` and `budget.py` are framework-free on purpose. Keep them and swap the
rest for whatever you build agents with.

## Safety first

The agent spends real money on its own. The defaults are built for that:

- **Testnet** unless you pass `--network mainnet` *and* set
  `PLUMADEN_ALLOW_MAINNET=1`. The wallet's network comes from algod's genesis
  hash, and a challenge on any other network is never paid.
- **A zero budget** unless you pass `--budget`. `--max-price` (default 0.5)
  caps any single post. Both are in ALGO, and the CLI pays only in ALGO: a post
  offered only in USDC is refused before anything is signed.
- **`--dry-run`** prices every purchase and signs nothing.
- **Limits live in code, not the prompt.** The model decides what to buy;
  `Budget.approve` and `X402Payer` decide whether it may. A refusal is returned
  to the model as a tool result.
- **One signature per purchase.** After a network error the identical signed
  request is re-sent once (same `Idempotency-Key`), which the server settles at
  most once. On a 5xx or an in-doubt answer (`payment_in_doubt`,
  `purchase_in_flight`, `idempotency_in_flight`, `settlement_failed`,
  `reconciliation_miss`) nothing new is signed: a later purchase of that post replays the same signed payment and
  key, which recovers it without a second charge. A signed payment counts
  against the budget even when the answer is unclear.
- **Each post is paid for at most once per run.** A bought post is served from
  memory; a refused signed payment is logged with its tx id and only ever
  replayed, never re-signed. Concurrent purchases of one post (the model may
  call tools in parallel) wait for each other, so only one is signed.
- **A capped fee.** A suggested fee above 10,000 microALGO (`max_fee`) is
  refused before the budget is touched.
- **An untrusted challenge can't crash the run.** A malformed 402 (a
  non-integer amount, an invalid `payTo`, a note over 1024 bytes) is refused
  before anything is signed or budgeted, any other error in a purchase comes
  back to the model as a tool result, and the signer's repr never shows its key.
- **The `--log` survives a crash.** It is written even when the run fails, and
  lists every payment left in doubt with its tx id, `Idempotency-Key` and signed
  `PAYMENT-SIGNATURE`, so it can still be replayed (never re-signed) later.
- **Never pays the zero address**, and with `trusted_pay_to` only the
  recipients you list.

Use a **dedicated wallet holding only what you are willing to spend**. Never
reuse a wallet that holds anything else.

## Quickstart

```bash
git clone https://github.com/plumaden/research-agent.git
cd research-agent
uv sync

export PLUMADEN_AGENT_MNEMONIC="25 words of a funded testnet wallet"   # optional
export PLUMADEN_API_KEY="plm_..."    # optional; scopes: search, purchase
export GEMINI_API_KEY="..."          # or your model provider's key

uv run plumaden-research "your question" --budget 1 --max-price 0.2 --dry-run
```

- With no `PLUMADEN_AGENT_MNEMONIC` the agent reads free posts only.
- With a `plm_` key, Plumaden also enforces the key's own daily spend caps on
  the server. Without one, purchases are anonymous and the receipt token
  re-opens a bought post for the rest of the run.
- `--base-url` (or `PLUMADEN_BASE_URL`) points at a Plumaden site; the default
  is QA (`https://qa.plumaden.io`), which runs on testnet. Fund a testnet
  wallet from the Algorand testnet dispenser.

## Models

`--model` takes any [LiteLLM](https://docs.litellm.ai/docs/providers) model id
(default `gemini/gemini-3.5-flash`, the same default as Plumaden's own AI
features), or for example `anthropic/claude-sonnet-5-5`. Pass
an ADK `BaseLlm` to `run_research` to use something else.

## Using the pieces elsewhere

Pay any x402 v2 resource from your own code:

```python
from plumaden_research_agent import Budget, Signer, X402Payer

budget = Budget(total={"0": 2_000_000}, per_purchase={"0": 500_000})  # microALGO
payer = X402Payer(
    signer=Signer.from_mnemonic(words),
    suggested_params=my_async_suggested_params,  # algod's suggested params
    max_amount=budget.per_purchase,
    approve=budget.approve,
)
paid = await payer.get(httpx_client, "https://qa.plumaden.io/api/v1/posts/some-post/")
paid.response.json()["content_text"], paid.tx_id, paid.receipt["accessToken"]
```

To use it from another agent framework, wrap `PlumadenClient.buy` as that
framework's tool, the way `agent.py` does for ADK, and keep `Budget.approve` as
the payer's `approve` hook.

**Prefer a human approving each purchase?** You don't need this package: connect
your MCP host (Claude Code, Codex, Claude.ai) to Plumaden's remote MCP server at
`/mcp/`. It browses and buys too, and every purchase ends with a QR code the
human approves in their wallet. See [Connect Claude to Plumaden](https://qa.plumaden.io/help/connect-claude/).

## Tests

```bash
uv run pytest
```

The tests run offline: a fake Plumaden behind `httpx.MockTransport`, and a
scripted model driving the real ADK runner. Two tests check that
this package signs payments byte-identical to `@plumaden/x402-fetch`'s fixtures
(copies in [`tests/fixtures/`](tests/fixtures/)), the same payments Plumaden's
server tests verify.

Why Plumaden needs a resource-binding note that stock x402 clients don't write:
[`@plumaden/x402-fetch`'s README](https://github.com/plumaden/x402-fetch#why-not-a-stock-x402-client).

## Issues and security

Bug reports and questions are welcome in
[issues](https://github.com/plumaden/research-agent/issues). Pull requests are not
accepted yet.

Please report vulnerabilities privately, never in a public issue: see
[SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE)
