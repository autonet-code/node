"""Log scans split a span the RPC refuses as too large, in the words each RPC
uses (Hedera's relay says "duration", not "range"), and start at the
contract's deployment block when none is configured."""
from types import SimpleNamespace

import pytest

from nodes.common import voice_state


class _Event:
    """get_logs that refuses spans over ``max_span`` blocks with ``message``
    and returns one marker per block otherwise."""

    def __init__(self, max_span, message):
        self.max_span, self.message, self.calls = max_span, message, []

    def get_logs(self, from_block, to_block):
        self.calls.append((from_block, to_block))
        if to_block - from_block + 1 > self.max_span:
            raise ValueError(self.message)
        return list(range(from_block, to_block + 1))


HEDERA_7_DAYS = ("{'code': -32004, 'message': 'The provided fromBlock and toBlock "
                 "contain timestamps that exceed the maximum allowed duration of 7 days'}")


@pytest.mark.parametrize("message", [
    HEDERA_7_DAYS,
    "Exceeded maximum block range: 1000",
    "query returned more than 10000 results",
])
def test_span_errors_split_in_order(message):
    event = _Event(max_span=10, message=message)
    out = voice_state._get_logs(event, None, "0x1", 100, 5)
    assert out == list(range(5, 101))


@pytest.mark.parametrize("message", [
    "429 Client Error: Too Many Requests",
    "execution reverted",
    "connection refused",
])
def test_other_errors_raise_without_splitting(message):
    event = _Event(max_span=0, message=message)
    with pytest.raises(ValueError):
        voice_state._get_logs(event, None, "0x1", 100, 5)
    assert event.calls == [(5, 100)]


def test_scan_start_prefers_the_configured_block(monkeypatch):
    from atn import on_chain

    def boom(*a, **k):
        raise AssertionError("searched despite a configured block")

    monkeypatch.setattr(voice_state, "_deployment_block", boom)
    assert on_chain._scan_start(SimpleNamespace(deploy_block=42), None, "0x1") == 42


def test_scan_start_finds_the_deployment_block_when_unset(monkeypatch):
    from atn import on_chain

    monkeypatch.setattr(voice_state, "_deployment_block", lambda w3, a: 43_900_000)
    assert on_chain._scan_start(SimpleNamespace(deploy_block=0), None, "0x1") == 43_900_000
    assert on_chain._scan_start(SimpleNamespace(), None, "0x1") == 43_900_000


def test_scan_start_falls_back_to_zero_when_the_search_fails(monkeypatch):
    from atn import on_chain

    def fail(*a, **k):
        raise RuntimeError("pruned history")

    monkeypatch.setattr(voice_state, "_deployment_block", fail)
    assert on_chain._scan_start(SimpleNamespace(deploy_block=None), None, "0x1") == 0
