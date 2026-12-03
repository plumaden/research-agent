import pytest
from algosdk import mnemonic

from plumaden_research_agent.budget import Budget, algo_to_micro
from plumaden_research_agent.cli import build_payer, parse_args

from .conftest import BUYER


def budget():
    return Budget(total={"0": algo_to_micro("2")}, per_purchase={"0": algo_to_micro("0.5")})


def test_defaults_are_testnet_and_a_zero_budget(monkeypatch):
    monkeypatch.delenv("PLUMADEN_NETWORK", raising=False)
    args = parse_args(["question"])
    assert args.network == "testnet"
    assert algo_to_micro(args.budget) == 0


def test_no_mnemonic_means_read_only(monkeypatch):
    monkeypatch.delenv("PLUMADEN_AGENT_MNEMONIC", raising=False)
    assert build_payer(parse_args(["q"]), budget()) is None


def test_mainnet_needs_an_explicit_opt_in(monkeypatch):
    monkeypatch.setenv("PLUMADEN_AGENT_MNEMONIC", mnemonic.from_private_key(BUYER.private_key))
    monkeypatch.delenv("PLUMADEN_ALLOW_MAINNET", raising=False)
    with pytest.raises(SystemExit, match="PLUMADEN_ALLOW_MAINNET"):
        build_payer(parse_args(["q", "--network", "mainnet"]), budget())


def test_the_payer_uses_the_wallet_and_the_budget(monkeypatch):
    monkeypatch.setenv("PLUMADEN_AGENT_MNEMONIC", mnemonic.from_private_key(BUYER.private_key))
    plan = budget()
    payer = build_payer(parse_args(["q"]), plan)
    assert payer.signer.address == BUYER.address
    assert payer.max_amount == {"0": 500_000}
    assert payer.approve == plan.approve


def test_algo_amounts_convert_exactly():
    assert algo_to_micro("0.1") == 100_000
    assert algo_to_micro("1.5") == 1_500_000
    assert algo_to_micro("0.0000019") == 1  # rounds down, never up


@pytest.mark.parametrize("bad", ["two", "-1", "nan", "inf"])
def test_a_bad_amount_is_an_argparse_error_not_a_traceback(bad, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(["q", "--budget", bad])
    assert exc.value.code == 2
    assert "ALGO amount" in capsys.readouterr().err


def test_the_network_from_the_environment_is_validated(monkeypatch, capsys):
    monkeypatch.setenv("PLUMADEN_NETWORK", "Mainnet")
    assert parse_args(["q"]).network == "mainnet"
    monkeypatch.setenv("PLUMADEN_NETWORK", "betanet")
    with pytest.raises(SystemExit) as exc:
        parse_args(["q"])
    assert exc.value.code == 2
    assert "PLUMADEN_NETWORK" in capsys.readouterr().err


def test_the_log_is_written_even_when_the_run_crashes(monkeypatch, tmp_path):
    import asyncio
    import json

    from plumaden_research_agent import cli
    from plumaden_research_agent.x402 import PaymentInDoubtError

    async def crash(question, client, budget, *, model):
        budget.spent["0"] = 300_000
        budget.purchases.append({"slug": "p", "tx_id": "TX", "status": "in_doubt"})
        client.in_doubt["p"] = PaymentInDoubtError(
            "x", tx_id="TX", payment_signature="SIG", idempotency_key="KEY"
        )
        raise RuntimeError("model provider down")

    monkeypatch.delenv("PLUMADEN_AGENT_MNEMONIC", raising=False)
    monkeypatch.setattr(cli, "run_research", crash)
    log = tmp_path / "log.json"
    with pytest.raises(RuntimeError):
        asyncio.run(cli.main_async(parse_args(["q", "--log", str(log)])))
    written = json.loads(log.read_text())
    assert written["spent_microalgo"] == {"0": 300_000}
    assert written["in_doubt"] == [
        {"slug": "p", "tx_id": "TX", "idempotency_key": "KEY", "payment_signature": "SIG"}
    ]
