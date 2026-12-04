"""Nonces for a daemon's own transactions.

One key often sends from two places at once (an agent pays for a service
while the chain-submission driver records its mint), and RPCs behind a proxy
or a load balancer report the pending count late. Reading the count at each
send then hands the same nonce out twice and one transaction fails with
"nonce too low". ``next_nonce`` serializes the read per address and never
hands out a nonce below the last one it gave, unless that one is stale (its
transaction never reached the chain), so a failed send cannot leave a gap
forever.

Chains without a mempool (Hedera) take a transaction only when its nonce is
the account's next one: a second send ahead of the first one's consensus is
refused with "nonce too high". There, ``next_nonce`` waits until the last
nonce it gave is visible on the chain before handing out the next, so one
key's sends go out one at a time.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Tuple

# A nonce handed out but not yet visible in the pending count is trusted for
# this long, and only while the chain lags it by a few; otherwise the chain's
# count wins (the send failed, or the chain was reset).
STALE_SECS = 30.0
MAX_LAG = 8

# Chain ids without a mempool: Hedera mainnet and testnet.
NO_MEMPOOL_CHAINS = frozenset({295, 296})
POLL_SECS = 0.5

_guard = threading.Lock()
_chain_ids: Dict[int, int] = {}
_locks: Dict[str, threading.Lock] = {}
_last: Dict[str, Tuple[int, float]] = {}


def _lock_for(address: str) -> threading.Lock:
    with _guard:
        lock = _locks.get(address)
        if lock is None:
            lock = _locks[address] = threading.Lock()
        return lock


def next_nonce(w3: Any, address: str) -> int:
    """The nonce for ``address``'s next transaction."""
    key = str(address).lower()
    with _lock_for(key):
        chain = int(w3.eth.get_transaction_count(address, "pending"))
        last = _last.get(key)
        if last is not None and _no_mempool(w3):
            # Wait for the previous send to reach consensus, then take the
            # chain's count; a send that never lands frees the nonce once
            # it is stale.
            while (last[0] >= chain
                   and time.monotonic() - last[1] < STALE_SECS):
                time.sleep(POLL_SECS)
                chain = int(w3.eth.get_transaction_count(address, "pending"))
            _last[key] = (chain, time.monotonic())
            return chain
        nonce = chain
        if (last is not None and time.monotonic() - last[1] < STALE_SECS
                and 0 <= last[0] - chain < MAX_LAG):
            nonce = last[0] + 1
        _last[key] = (nonce, time.monotonic())
        return nonce


def _no_mempool(w3: Any) -> bool:
    key = id(w3)
    cid = _chain_ids.get(key)
    if cid is None:
        try:
            cid = int(w3.eth.chain_id)
        except Exception:  # noqa: BLE001 - unknown chain: keep the run-ahead
            return False
        _chain_ids[key] = cid
    return cid in NO_MEMPOOL_CHAINS


def reset() -> None:
    """Forget every nonce handed out (tests that restart their chain)."""
    with _guard:
        _last.clear()
        _chain_ids.clear()
