#!/usr/bin/env python3
"""A service listed and bought on a live chain: three households on this
machine join a deployed jurisdiction (by default ethglobal2026 on Hedera
testnet) and run S0's services leg against it.

  h1 sells: its owner grants its external agent selling; the agent registers
     a tool and publishes a request service priced in the index token.
  h2 finds the service, opens credits with h1's operator and buys three
     requests on them.
  h3 buys one request with a direct payment.
  h2 and h3 review it.

Each household is set up as its owner would in the app (scripts/s0_local_run.py
``onboard``): the operator is funded with gas, bound to the owner and
delegated the owner's REP, and holds a fifth of the owner's index tokens.
The households reach each other through the jurisdiction's seed relay, read
from its Registry (``jurisdiction.autonet.bootstrap``).

h1's owner is the wallet whose key is in HEDERA_OWNER_ENV (it must hold gas
and index tokens; on ethglobal2026 it is the deployer, holding the REP). h2's
and h3's owners are fresh keys kept in the run directory, funded by h1's owner
with gas and a little of the index token.

Env: LIVE_RPC_URL (default Hedera testnet's public relay), LIVE_CHAIN_ID
(296), LIVE_JURISDICTION (dao's deployment record), LIVE_TOKEN (the index
token, default Hedera testnet USDC), LIVE_PRICE (base units per request,
default 10000 = 0.01 USDC), LIVE_RUN_DIR (default build/live_service_run),
HEDERA_OWNER_ENV (default C:/code/secrets/hedera_testnet_ecdsa.env, key
HEDERA_TESTNET_PRIVATE_KEY), LIVE_KEEP=1 leaves the daemons running.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import s0_local_run as s0  # noqa: E402

RPC_URL = os.environ.get("LIVE_RPC_URL", "https://testnet.hashio.io/api")
CHAIN_ID = int(os.environ.get("LIVE_CHAIN_ID", "296"))
JURISDICTION = Path(os.environ.get(
    "LIVE_JURISDICTION",
    r"C:/code/dao/trustless-contracts/deployments/autonet-jurisdiction-hedera.json"))
TOKEN = os.environ.get("LIVE_TOKEN", "0x0000000000000000000000000000000000068cda")
PRICE = int(os.environ.get("LIVE_PRICE", "10000"))
RUN = Path(os.environ.get("LIVE_RUN_DIR") or (s0.REPO / "build" / "live_service_run"))
OWNER_ENV = Path(os.environ.get("HEDERA_OWNER_ENV", r"C:/code/secrets/hedera_testnet_ecdsa.env"))
KEEP = os.environ.get("LIVE_KEEP", "") == "1"

# What h1's owner sends each fresh owner: gas for the owner and its operator
# (s0 funds each operator with s0.GAS_FUNDING), and index tokens worth this
# many requests (the operator receives a fifth of them).
FRESH_OWNER_GAS = 25 * 10**18
FRESH_OWNER_REQUESTS = 100


def _owner_key() -> str:
    for line in OWNER_ENV.read_text(encoding="utf-8").splitlines():
        if line.startswith("HEDERA_TESTNET_PRIVATE_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit(f"no HEDERA_TESTNET_PRIVATE_KEY in {OWNER_ENV}")


def _fresh_owner(name: str):
    """A testnet-only owner key for ``name``, kept in the run directory so a
    rerun reuses (and does not refund) it."""
    from eth_account import Account
    p = RUN / f"{name}_owner.key"
    if p.exists():
        return Account.from_key(p.read_text().strip())
    acct = Account.create()
    p.write_text(acct.key.hex())
    return acct


_s0_send = s0.send


def _send_retrying(w3, acct, call=None, **kw):
    """s0.send, retried: Hashio answers a refused transaction with HTTP 400
    (seen once with nothing wrong in it; the same transaction then went
    through). A retry only happens while the account's nonce has not moved,
    so a send is never doubled."""
    for attempt in range(4):
        before = w3.eth.get_transaction_count(acct.address)
        try:
            return _s0_send(w3, acct, call, **kw)
        except Exception as e:  # noqa: BLE001
            if attempt == 3 or w3.eth.get_transaction_count(acct.address) != before:
                raise
            s0.log(f"send from {acct.address[:10]} refused ({str(e)[:120]}); retrying")
            time.sleep(5)


def _configure_s0() -> None:
    s0.send = _send_retrying
    s0.RPC_URL = RPC_URL
    s0.CHAIN_ID = CHAIN_ID
    s0.MODEL_FROM_PEERS = set()
    s0.SESSIONS = {}
    s0.WS_PORT_BASE = 7911
    s0.P2P_PORT_BASE = 4211
    # One request costs PRICE base units of the token, whatever value it
    # stands for (services_leg asks for "one unit of value").
    s0.amount_for_value = lambda key, value: PRICE


async def amain() -> int:
    from eth_account import Account
    from web3 import Web3

    RUN.mkdir(parents=True, exist_ok=True)
    _configure_s0()
    rec = json.loads(JURISDICTION.read_text(encoding="utf-8"))
    j = {"dao": rec["dao"], "autonet": rec["autonet"]}
    registry = rec["dao"]["registry"]
    w3 = Web3(Web3.HTTPProvider(RPC_URL, request_kwargs={"timeout": 60}))
    assert int(w3.eth.chain_id) == CHAIN_ID, "wrong chain"
    token = w3.eth.contract(address=w3.to_checksum_address(TOKEN), abi=s0.ERC20_ABI)
    owners = [Account.from_key(_owner_key()), _fresh_owner("h2"), _fresh_owner("h3")]
    s0.log(f"jurisdiction {rec.get('jurisdiction')} on chain {CHAIN_ID}: registry {registry}")
    s0.log(f"owners: {[o.address for o in owners]}")

    # Fund the fresh owners from h1's owner, once.
    for o in owners[1:]:
        if int(w3.eth.get_balance(o.address)) < FRESH_OWNER_GAS // 2:
            s0.send(w3, owners[0], to=o.address, value=FRESH_OWNER_GAS)
        want = PRICE * FRESH_OWNER_REQUESTS
        have = int(token.functions.balanceOf(o.address).call())
        if have < want:
            s0.send(w3, owners[0], token.functions.transfer(o.address, want - have))
    for o in owners:
        s0.log(f"{o.address}: {w3.eth.get_balance(o.address) / 10**18:.2f} native, "
               f"{token.functions.balanceOf(o.address).call()} token base units")

    procs = s0.Procs()
    hs = [s0.Household(i, RUN, o) for i, o in enumerate(owners)]
    try:
        for h in hs:
            h.home.mkdir(parents=True, exist_ok=True)
            h.start(procs, registry)
        for h in hs:
            h.client = s0.DaemonClient(h.client_url(), h.name)
            await h.client.connect()
            s0.log(f"{h.name}: daemon up at {h.client_url()}")
        # register_operator needs the libp2p host (the operator registers
        # its peer id), which comes up after the daemon's WebSocket: it
        # first reads the seeds from the Registry over the public RPC.
        for h in hs:
            deadline = time.time() + 600
            while not ((await h.client.ok({"type": "autonet_status"})).get("p2p") or {}).get("peer_id"):
                if time.time() > deadline or not h.alive():
                    raise SystemExit(f"{h.name}: libp2p host never started (exit code {h.proc.poll()}): {h.log_tail()}")
                await asyncio.sleep(3)
            s0.log(f"{h.name}: libp2p host up")
        tokens = {"tt6": token}
        for h in hs:
            await s0.onboard(h, j, w3, tokens)
        # The token must be in the value index before it can price a service.
        reg = w3.eth.contract(address=w3.to_checksum_address(registry), abi=[{
            "name": "getRegistryValue", "type": "function", "stateMutability": "view",
            "inputs": [{"name": "key", "type": "string"}],
            "outputs": [{"name": "", "type": "string"}]}])
        key = f"jurisdiction.parity.{TOKEN.lower()}"
        deadline = time.time() + 1800
        while not reg.functions.getRegistryValue(key).call().strip("0 "):
            if time.time() > deadline:
                raise SystemExit(f"{key} never set")
            s0.log(f"waiting for {key} in the Registry")
            await asyncio.sleep(30)
        act = s0.Activity(RUN, hs, j, w3, tokens)
        await act.services_leg()
        s0.log(f"RESULT: {json.dumps(act.svc, default=str)}")
        ok = bool(act.svc.get("ok"))
        if KEEP:
            s0.log("LIVE_KEEP=1: daemons left running (Ctrl+C to stop)")
            while True:
                await asyncio.sleep(60)
        return 0 if ok else 1
    finally:
        if not KEEP:
            procs.stop()


def main() -> int:
    try:
        return asyncio.run(amain())
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
