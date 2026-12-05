"""Consumer side of the services market (docs/services_market.md).

The mechanics a buyer needs:

  1. ``new_request_id()``     a fresh bytes32 request id per call.
  2. ``pay_for_service()``    sign a ``Substrate.payForService`` payment
                              in the price list's token (a one-off request
                              paid directly) and return
                              ``{tx_hash, request_id}``.
  3. ``request_service()``    send a ``service_request`` carrying the
                              payment (the buyer's credits, or a direct
                              payment) to the provider and return the
                              reply: over libp2p to the provider's on-chain
                              peer id (direct, or one hop through a
                              connected relay), else over its on-chain wss
                              endpoint.
  4. ``read_service()`` / ``lookup_service_ask()`` the registry entry
                              (provider, active flag, optional price).

The provider signs every reply with the key of the address the buyer pays
(``reply_sig``), so a relay or whoever answers a wss URL can drop a
request but cannot make up its answer. The signature authenticates the
reply only; it is not a receipt (reviews count the payment on chain).

Everything here is key-agnostic: the caller supplies the signing key, the
household's operator key for the owner surface and external Agents.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from typing import Any

# The buyer signs each paid request with the key that paid for it, so the
# provider serves a payment only to its payer: a request id read off the
# chain is worthless without that key, and the signature binds the args.
REQUEST_AUTH_DOMAIN = "autonet:service_request:v1"


def request_auth_hash(request_id: str, spec_digest: str,
                      args: dict[str, Any], provider: str) -> bytes:
    """keccak over (domain, request id, spec digest, sha256 of the args'
    canonical JSON, provider address): what the payer signs."""
    import hashlib

    from eth_abi import encode
    from eth_utils import keccak, to_checksum_address

    rid_hex = str(request_id).lower().removeprefix("0x")
    if len(rid_hex) > 64:
        raise ValueError("request_id longer than 32 bytes")
    rid = bytes.fromhex(rid_hex.rjust(64, "0"))
    args_hash = hashlib.sha256(json.dumps(
        args, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode("utf-8")).digest()
    return keccak(encode(
        ["string", "bytes32", "string", "bytes32", "address"],
        [REQUEST_AUTH_DOMAIN, rid, str(spec_digest), args_hash,
         to_checksum_address(provider)]))


def sign_request(private_key: str, request_id: str, spec_digest: str,
                 args: dict[str, Any], provider: str) -> str:
    from eth_account import Account
    from eth_account.messages import encode_defunct

    msg = encode_defunct(primitive=request_auth_hash(
        request_id, spec_digest, args, provider))
    key = private_key if private_key.startswith("0x") else "0x" + private_key
    return "0x" + bytes(Account.sign_message(msg, key).signature).hex()


def recover_request_signer(signature: str, request_id: str, spec_digest: str,
                           args: dict[str, Any], provider: str) -> str:
    from eth_account import Account
    from eth_account.messages import encode_defunct

    msg = encode_defunct(primitive=request_auth_hash(
        request_id, spec_digest, args, provider))
    return Account.recover_message(msg, signature=signature)


REPLY_AUTH_DOMAIN = "autonet:service_reply:v2"


def result_hash(result: Any, error: Any) -> str:
    """sha256 of a reply's result and error in canonical JSON."""
    import hashlib
    return hashlib.sha256(json.dumps(
        {"result": result, "error": error}, sort_keys=True,
        separators=(",", ":"), ensure_ascii=False, default=str
    ).encode("utf-8")).hexdigest()


def _credit_text(reply: dict[str, Any]) -> str:
    credit = reply.get("credit")
    if not isinstance(credit, dict):
        return ""
    try:
        return (f"{int(credit.get('channel_id') or 0)}:"
                f"{int(credit.get('consumed') or 0)}:"
                f"{int(credit.get('cumulative') or 0)}")
    except (TypeError, ValueError):
        return ""


def reply_auth_hash(request_id: str, spec_digest: str, provider: str,
                    reply: dict[str, Any]) -> bytes:
    """keccak over (domain, request id, spec digest, provider, ok, the
    result's hash, the credits the provider reports): what it signs."""
    from eth_abi import encode
    from eth_utils import keccak, to_checksum_address

    rid_hex = str(request_id).lower().removeprefix("0x")
    rid = bytes.fromhex(rid_hex.rjust(64, "0")[:64]) if rid_hex else bytes(32)
    return keccak(encode(
        ["string", "bytes32", "string", "address", "bool", "string", "string"],
        [REPLY_AUTH_DOMAIN, rid, normalize_digest(spec_digest),
         to_checksum_address(provider), bool(reply.get("ok")),
         result_hash(reply.get("result"), reply.get("error")),
         _credit_text(reply)]))


def sign_reply(private_key: str, request_id: str, spec_digest: str,
               reply: dict[str, Any]) -> dict[str, Any]:
    """``reply`` with ``result`` and ``error`` in their JSON form (what the
    buyer will parse) and ``reply_sig`` over them."""
    from eth_account import Account
    from eth_account.messages import encode_defunct

    out = dict(reply)
    for key in ("result", "error"):
        if key in out:
            out[key] = json.loads(json.dumps(out[key], default=str))
    key = private_key if private_key.startswith("0x") else "0x" + private_key
    provider = Account.from_key(key).address
    msg = encode_defunct(primitive=reply_auth_hash(request_id, spec_digest, provider, out))
    out["reply_sig"] = "0x" + bytes(Account.sign_message(msg, key).signature).hex()
    return out


def reply_signer(reply: Any, request_id: str, spec_digest: str,
                 provider: str) -> str:
    """The address that signed ``reply`` naming ``provider``, or ""."""
    if not isinstance(reply, dict):
        return ""
    sig = str(reply.get("reply_sig") or "").strip()
    if not sig or not provider:
        return ""
    try:
        from eth_account import Account
        from eth_account.messages import encode_defunct
        msg = encode_defunct(primitive=reply_auth_hash(
            request_id, spec_digest, provider, reply))
        return str(Account.recover_message(msg, signature=sig))
    except Exception:  # noqa: BLE001 (a bad signature is just unsigned)
        return ""


def reply_from_provider(reply: Any, request_id: str, spec_digest: str,
                        provider: str) -> bool:
    """Whether ``reply`` is signed by ``provider``, the address paid."""
    signer = reply_signer(reply, request_id, spec_digest, provider)
    return bool(signer) and signer.lower() == str(provider or "").strip().lower()


log = logging.getLogger(__name__)

# Default wait for a provider daemon's reply to a service_request. Generous:
# a service may be a long inference or a slow tool.
DEFAULT_REQUEST_TIMEOUT = 300.0

# The daemon's libp2p host (AutonetHost), registered by the autonet bridge
# while it runs, so every caller of request_service gets the libp2p path
# without threading the host through. Tests pass ``p2p_host=`` instead.
_p2p_host: Any = None


def set_p2p_host(host: Any) -> None:
    global _p2p_host
    _p2p_host = host


# The daemon's service catalog (atn/service_catalog.py), when one runs: a
# service's registry number comes from it instead of a scan of every entry.
_catalog: Any = None


def set_catalog(catalog: Any) -> None:
    global _catalog
    _catalog = catalog


def clear_catalog(catalog: Any) -> None:
    global _catalog
    if _catalog is catalog:
        _catalog = None


def clear_p2p_host(host: Any) -> None:
    """Unregister ``host`` (only if it is still the registered one)."""
    global _p2p_host
    if _p2p_host is host:
        _p2p_host = None


def _running_host(host: Any) -> Any:
    host = host if host is not None else _p2p_host
    if host is None or getattr(host, "_trio_token", None) is None:
        return None
    return host


async def resolve_provider_peer_id(config: Any, provider_address: str,
                                   host: Any = None) -> str:
    """The provider agent's libp2p peer id, as bound on chain
    (``Substrate.getAgentPeerId``), base58. Falls back to the host's
    cached peer attribution; '' when neither knows it."""
    from nodes.common.peer_attribution import PeerAttribution

    from .on_chain import OnChainService

    try:
        svc = OnChainService(config)
        if svc.available:
            raw = await asyncio.to_thread(
                lambda: asyncio.run(svc.get_agent_peer_id(provider_address)))
            peer = PeerAttribution._decode_peer_id(raw or b"")
            if peer:
                return peer
    except Exception:  # noqa: BLE001 (a failed read falls through to the cache)
        log.debug("getAgentPeerId read failed for %s", provider_address,
                  exc_info=True)
    attribution = getattr(host, "_peer_attribution", None) if host else None
    if attribution is not None:
        try:
            rec = attribution.peer_for_agent(provider_address)
            if rec is not None:
                return rec.peer_id
        except Exception:  # noqa: BLE001
            pass
    return ""


# A libp2p service request waits in a thread for the host's trio loop, for
# as long as the provider takes (minutes for an inference). Those threads
# come from this pool, not from the default executor every asyncio.to_thread
# in the daemon shares (chain reads among them), and there are at most this
# many at once: one more is refused as undelivered rather than queued, since
# its wait would start only when a thread frees.
P2P_REQUEST_WORKERS = 16
_p2p_executor: Any = None
_p2p_slots = threading.BoundedSemaphore(P2P_REQUEST_WORKERS)
_p2p_executor_lock = threading.Lock()


def _p2p_pool() -> Any:
    global _p2p_executor
    with _p2p_executor_lock:
        if _p2p_executor is None:
            from concurrent.futures import ThreadPoolExecutor
            _p2p_executor = ThreadPoolExecutor(
                max_workers=P2P_REQUEST_WORKERS,
                thread_name_prefix="service-p2p")
        return _p2p_executor


async def p2p_request(host: Any, peer_id: str, frame: dict[str, Any],
                      timeout: float, accept: Any = None) -> dict[str, Any]:
    """Run ``host.request_service`` (trio, in the host's thread) from
    asyncio, blocking a thread of this module's own bounded pool.

    ``accept(reply)`` tells the host whether a relayed reply is the
    provider's own (see ``AutonetHost.request_service``).

    Raises ``ConnectionError`` when the request reached no path to the
    provider (or every request thread is busy), ``TimeoutError`` when it
    was delivered but not answered."""
    import trio

    token = getattr(host, "_trio_token", None)
    if token is None:
        raise ConnectionError("libp2p host not running")
    if not _p2p_slots.acquire(blocking=False):
        raise ConnectionError(
            f"{P2P_REQUEST_WORKERS} service requests are already in flight "
            "over libp2p")

    def call() -> dict:
        try:
            async def _do():
                return await host.request_service(
                    peer_id, frame, timeout=timeout, accept=accept)
            return trio.from_thread.run(_do, trio_token=token)
        finally:
            _p2p_slots.release()
    try:
        pending = asyncio.get_running_loop().run_in_executor(_p2p_pool(), call)
    except RuntimeError:
        # The pool refused the job (interpreter shutdown): it never ran, so
        # its slot is still held.
        _p2p_slots.release()
        raise ConnectionError("libp2p request pool is shut down") from None
    return await pending


# Requests a provider serves over libp2p at once. Each waits in a trio
# worker thread for the daemon's asyncio handler; they get their own
# limiter, not trio's default one the host's other to_thread calls share.
SERVE_P2P_WORKERS = 16


def host_service_handler(serve: Any, loop: asyncio.AbstractEventLoop,
                         timeout: float = 900.0,
                         workers: int = SERVE_P2P_WORKERS) -> Any:
    """Wrap an asyncio ``serve(msg) -> reply`` coroutine function (the
    daemon's shared ``service_request`` handler) as the trio handler
    ``AutonetHost.set_service_handler`` expects. The call runs on
    ``loop``; the trio side waits in a worker thread, at most ``workers``
    at once. A request past that is answered "busy" at once: it never
    reached the payment gate, so its payment is still unspent."""
    import trio

    limiter: list = []

    async def handle(msg: dict) -> dict:
        if not limiter:
            limiter.append(trio.CapacityLimiter(max(1, int(workers))))
        if limiter[0].available_tokens < 1:
            return {"msg_id": msg.get("msg_id"), "ok": False,
                    "error": "provider busy: too many requests in progress; "
                             "nothing was charged, try again"}

        def run() -> dict:
            return asyncio.run_coroutine_threadsafe(
                serve(msg), loop).result(timeout)
        try:
            return await trio.to_thread.run_sync(
                run, abandon_on_cancel=True, limiter=limiter[0])
        except Exception as exc:  # noqa: BLE001
            log.warning("service request over libp2p failed: %s", exc)
            return {"msg_id": msg.get("msg_id"), "ok": False,
                    "error": f"provider failed to serve the request: {exc}"}
    return handle


def new_request_id() -> str:
    """A fresh bytes32-shaped hex request id (two uuid4s = 32 bytes)."""
    return "0x" + (uuid.uuid4().bytes + uuid.uuid4().bytes).hex()


def normalize_digest(digest: str) -> str:
    """Lowercase, 0x-stripped form of a sha256/bytes32 hex digest.

    Chain reads return bytes32 as hex (with or without the ``0x``
    prefix depending on the web3 version); local spec digests are bare
    sha256 hex. Compare in this normalized space.
    """
    d = str(digest or "").strip().lower()
    return d[2:] if d.startswith("0x") else d


def payer_shortfall(w3: Any, key: str, tok: str, amt: int) -> str:
    """Why the key's account cannot pay ``amt`` of ``tok`` plus gas, or ''
    (also '' when it cannot tell: the transaction itself then answers)."""
    try:
        from eth_account import Account
        payer = Account.from_key(key).address
        erc20 = w3.eth.contract(address=w3.to_checksum_address(tok), abi=[{
            "name": "balanceOf", "type": "function", "stateMutability": "view",
            "inputs": [{"name": "a", "type": "address"}],
            "outputs": [{"name": "", "type": "uint256"}]}])
        have = int(erc20.functions.balanceOf(payer).call())
        gas = int(w3.eth.get_balance(payer))
        hedera = int(w3.eth.chain_id) in (295, 296)
    except Exception:                                   # noqa: BLE001
        return ""
    missing = []
    if have < amt:
        missing.append(f"{amt} base units of the token {tok} (it holds {have})")
    if gas == 0:
        missing.append("gas (it holds none of the chain's native token)")
    if not missing:
        return ""
    note = ""
    if hedera and gas == 0:
        note = (" On Hedera, send the HBAR first: the operator must associate "
                "the token (the daemon does it once it holds HBAR) before a "
                "transfer of the token to it can arrive.")
    return (f"the household's operator {payer} cannot pay: it needs "
            + " and ".join(missing) + ". Nothing was sent. Ask the owner to "
            "fund the operator from their wallet, then try again." + note)


async def pay_for_service(
    config: Any,
    private_key: str,
    recipient: str,
    amount: int,
    request_id: str = "",
    *,
    token: str,
) -> dict[str, Any]:
    """Sign + submit ``Substrate.payForService`` in ``token`` (the
    service's price list token; ``amount`` gross, in its base units), with
    an ``approve`` of the token first when the allowance falls short.

    Returns ``{tx_hash, request_id}`` on success, or ``{"error": ...}``.
    ``config`` is the ``AutonetConfig`` (``ATNConfig.rpb``).
    """
    from .on_chain import OnChainService
    from .service_prices import norm_token

    if not recipient:
        return {"error": "Missing recipient for payment"}
    if not norm_token(token):
        return {"error": "the payment names no token: the service's price list "
                         "must name the token it is paid in"}
    try:
        amount = int(amount)
    except (TypeError, ValueError):
        return {"error": "amount must be an integer (base units of the token)"}
    if amount <= 0:
        return {"error": "amount must be positive"}
    if not private_key:
        return {"error": "No signing key available for the payment"}

    request_id = str(request_id or "").strip() or new_request_id()

    svc = OnChainService(config)
    if not svc.available:
        return {"error": "Substrate not configured (missing substrate_address "
                         "or rpc_url)."}
    # Say plainly when the payer cannot pay: the chain's own refusal (a
    # revert, or an RPC's bare "400 Bad Request") tells an agent nothing.
    short = payer_shortfall(svc._get_web3(), private_key, norm_token(token), amount)
    if short:
        return {"error": short}
    result = await svc.pay_for_service(private_key, norm_token(token), recipient,
                                       amount, request_id)
    if not result.get("success"):
        return {"error": f"Payment failed: {result.get('error')}",
                "tx_hash": result.get("tx_hash")}
    return {
        "tx_hash": result.get("tx_hash"),
        "request_id": result.get("request_id") or request_id,
    }


async def request_service(
    config: Any,
    provider_address: str,
    spec_digest: str,
    args: dict[str, Any],
    *,
    tx_hash: str = "",
    request_id: str = "",
    client_address: str = "",
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
    endpoint: str = "",
    payer_key: str = "",
    p2p_host: Any = None,
    peer_id: str = "",
    voucher: dict[str, Any] | None = None,
    channel_id: int | None = None,
) -> dict[str, Any]:
    """Cross-daemon ``service_request``: send it to the provider, read the reply.

    Transport order (docs/services_market.md, "How requests travel"):

      1. libp2p, when this daemon's host is running and the provider's
         peer id is known (``peer_id``, else the on-chain
         ``getAgentPeerId``): direct if connected, else one hop through a
         connected relay. Works for providers with no public address, and
         the noise handshake proves the far end holds the peer id the
         provider bound on chain.
      2. The provider's on-chain wss endpoint, only if libp2p could not
         deliver the request. A request libp2p delivered is never resent
         (a paid request would be refused as a replay anyway), so a
         provider error or a reply timeout is final.

    ``channel_id`` pays from the buyer's credits with the provider (a
    payment channel), ``voucher`` (``{channel_id, cumulative_amount,
    signature}``) adds to them first; ``tx_hash`` is a direct payment
    instead. A paid request is signed by ``payer_key`` under
    ``request_id``.

    Returns ``{ok, result, error, endpoint, transport, delivered,
    authenticated}``; ``{"error": ..., "delivered": False}`` when the
    request never left this daemon or reached no path to the provider.
    ``delivered`` is True once the provider may have received it (a reply,
    a provider error, or a timeout after sending). ``authenticated`` says
    the reply carries the signature of ``provider_address`` (the address
    paid) over this request id and its content; a reply without it, from a
    relay or whoever answers the wss URL, is never ``ok``. An authentic
    reply on credits carries ``credit`` (``channel_id``, ``consumed``,
    ``cumulative``: the provider's count). ``endpoint`` may be passed in to
    skip the chain read (the provider caches it).
    """
    from .on_chain import OnChainService

    if not provider_address:
        return {"error": "Missing provider_address"}
    if not spec_digest:
        return {"error": "Missing spec_digest"}
    if not isinstance(args, dict):
        return {"error": "'args' must be an object"}
    paid = bool(voucher or tx_hash or channel_id is not None)
    if not request_id:
        # Unpaid (a free service, or no chain): the provider still needs an
        # id, and the reply's signature covers it.
        request_id = new_request_id()

    msg_id = uuid.uuid4().hex[:12]
    frame: dict[str, Any] = {
        "type": "service_request",
        "msg_id": msg_id,
        "spec_digest": spec_digest,
        "request_id": request_id,
        "args": args,
        "client": client_address,
        "client_address": client_address,
    }
    if voucher:
        # A new running total for the buyer's credits, sent with the request.
        frame["channel_id"] = int(voucher["channel_id"])
        frame["cumulative_amount"] = int(voucher["cumulative_amount"])
        frame["signature"] = str(voucher["signature"])
    elif channel_id is not None:
        frame["channel_id"] = int(channel_id)
    elif tx_hash:
        # A direct payment (payForService) for this one request.
        frame["tx_hash"] = tx_hash
    if paid and payer_key and request_id:
        # Signed by the payer, so only it can redeem the payment.
        frame["payer_signature"] = sign_request(
            payer_key, request_id, spec_digest, args, provider_address)

    def _authentic(reply: Any) -> bool:
        return reply_from_provider(reply, request_id, spec_digest,
                                   provider_address)

    def _reply(reply: Any, via: str, where: str) -> dict[str, Any]:
        reply = reply if isinstance(reply, dict) else {}
        out = {
            "ok": bool(reply.get("ok")),
            "result": reply.get("result"),
            "error": reply.get("error"),
            "endpoint": where if via == "wss" else endpoint,
            "transport": via,
            "delivered": True,
            "authenticated": True,
        }
        if not _authentic(reply):
            # Not the provider's word: not served, whatever it says.
            claimed = reply.get("error") or (
                "ok" if reply.get("ok") else "")
            log.warning("service reply over %s for %s is not signed by "
                        "provider %s", via, str(request_id)[:18],
                        provider_address[:10])
            out.update({
                "ok": False, "result": None, "authenticated": False,
                "error": (f"the reply is not signed by the provider "
                          f"{provider_address[:10]}, so it is not treated as "
                          "served" + (f" (unverified reply: {claimed})"
                                      if claimed else "")),
            })
        else:
            out["request_id"] = request_id
            if isinstance(reply.get("credit"), dict):
                out["credit"] = reply["credit"]
        return out

    # --- 1. libp2p ---------------------------------------------------------
    p2p_error = ""
    host = _running_host(p2p_host)
    if host is not None:
        peer = peer_id or await resolve_provider_peer_id(
            config, provider_address, host)
        if not peer:
            p2p_error = "no peer id on chain for the provider"
        else:
            try:
                reply = await p2p_request(host, peer, frame, timeout,
                                          accept=_authentic)
                return _reply(reply, "libp2p", peer)
            except TimeoutError as exc:
                return {"error": f"Provider did not reply within "
                                 f"{int(timeout)}s over libp2p ({exc}).",
                        "endpoint": endpoint, "transport": "libp2p",
                        "delivered": True}
            except ConnectionError as exc:
                p2p_error = str(exc)
            except Exception as exc:  # noqa: BLE001 (treated as undelivered)
                p2p_error = f"libp2p call failed: {exc}"
            log.info("service request to %s: libp2p could not deliver (%s); "
                     "trying the wss endpoint", provider_address[:10], p2p_error)

    # --- 2. wss endpoint ---------------------------------------------------
    if not endpoint:
        svc = OnChainService(config)
        if not svc.available:
            return {"error": "Substrate not configured — cannot resolve the "
                             "provider endpoint."
                             + (f" libp2p: {p2p_error}" if p2p_error else "")}
        endpoint = await svc.get_agent_endpoint(provider_address)
    if not endpoint:
        return {"error": f"Provider {provider_address[:10]} is unreachable: "
                         + (f"libp2p: {p2p_error}; " if p2p_error else
                            "libp2p not running here; ")
                         + "and it published no WS endpoint on chain."}

    try:
        import websockets
    except ImportError:
        return {"error": "websockets library not installed on this daemon."}

    sent = False
    try:
        async with websockets.connect(endpoint, open_timeout=10) as ws:
            await ws.send(json.dumps(frame))
            sent = True
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                remaining = deadline - time.monotonic()
                raw = await asyncio.wait_for(
                    ws.recv(), timeout=max(0.1, remaining))
                try:
                    reply = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    continue
                if reply.get("msg_id") == msg_id:
                    return _reply(reply, "wss", endpoint)
            return {"error": f"Provider did not reply within {int(timeout)}s.",
                    "endpoint": endpoint, "transport": "wss", "delivered": True}
    except Exception as exc:  # noqa: BLE001 — network failure is a normal outcome
        return {"error": f"Service request failed: {exc}"
                         + (f" (libp2p: {p2p_error})" if p2p_error else ""),
                "endpoint": endpoint, "transport": "wss", "delivered": sent}


async def read_service(config: Any, service_id: int) -> dict[str, Any]:
    """One ServiceRegistry entry by number: ``{service_id, provider,
    spec_digest, ask_amount, active}`` or ``{"error": ...}``. The chain is
    the only reference for a service's price, active flag and payee
    (Decision 2026-11-10)."""
    from .on_chain import ServiceMarketClient

    smc = ServiceMarketClient(config)
    if not smc.registry_available:
        return {"error": "ServiceRegistry not configured (missing "
                         "service_registry_address or rpc_url)."}
    try:
        s = await smc.get_service(int(service_id))
    except Exception as exc:  # noqa: BLE001
        return {"error": f"ServiceRegistry read failed: {exc}"}
    if s is None:
        return {"error": f"no on-chain service #{service_id}"}
    try:
        ask_amount = int(str(s.get("ask_amount") or "0"))
    except (TypeError, ValueError):
        ask_amount = 0
    return {"service_id": s.get("service_id"), "provider": s.get("provider"),
            "spec_digest": s.get("spec_digest"), "ask_amount": ask_amount,
            "active": bool(s.get("active"))}


async def lookup_service_ask(
    config: Any,
    provider_address: str,
    spec_digest: str,
) -> dict[str, Any]:
    """Read a registered service's on-chain ask by (provider, spec_digest).

    ``ServiceRegistry`` has no digest→id index, so this scans
    ``list_services`` and matches on both fields (a digest alone is not
    unique across providers). Returns
    ``{service_id, provider, ask_amount, active}`` or ``{"error": ...}``.
    """
    from .on_chain import ServiceMarketClient

    smc = ServiceMarketClient(config)
    if not smc.registry_available:
        return {"error": "ServiceRegistry not configured (missing "
                         "service_registry_address or rpc_url)."}
    target_digest = normalize_digest(spec_digest)
    target_provider = str(provider_address or "").strip().lower()
    # The catalog knows the entry's number: one read of that entry, fresh
    # from the chain, instead of a scan of every entry.
    cat = _catalog
    entry = (cat.entry_for(target_digest, target_provider)
             if cat is not None and getattr(cat, "synced", False) else None)
    if entry is not None:
        fresh = await read_service(config, entry["service_id"])
        if (not fresh.get("error")
                and normalize_digest(str(fresh.get("spec_digest") or ""))
                == target_digest
                and (not target_provider
                     or str(fresh.get("provider") or "").lower() == target_provider)):
            return {"service_id": fresh.get("service_id"),
                    "provider": fresh.get("provider"),
                    "ask_amount": int(fresh.get("ask_amount") or 0),
                    "active": bool(fresh.get("active"))}
    try:
        services = await smc.list_services()
    except Exception as exc:  # noqa: BLE001
        return {"error": f"ServiceRegistry read failed: {exc}"}
    for s in services:
        if normalize_digest(str(s.get("spec_digest") or "")) != target_digest:
            continue
        if target_provider and str(s.get("provider") or "").lower() != target_provider:
            continue
        try:
            ask_amount = int(str(s.get("ask_amount") or "0"))
        except (TypeError, ValueError):
            ask_amount = 0
        return {
            "service_id": s.get("service_id"),
            "provider": s.get("provider"),
            "ask_amount": ask_amount,
            "active": bool(s.get("active")),
        }
    return {"error": f"No service registered for digest "
                     f"{target_digest[:16]} under provider "
                     f"{target_provider[:10] or '(any)'}."}
