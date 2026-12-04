"""next_nonce: concurrent sends from one key never share a nonce."""
import threading

from nodes.common import tx_nonce


class _Eth:
    def __init__(self, count):
        self.count = count

    def get_transaction_count(self, address, block="latest"):
        assert block == "pending"
        return self.count


class _W3:
    def __init__(self, count):
        self.eth = _Eth(count)


A = "0x00000000000000000000000000000000000000aa"


def test_lagging_rpc_never_repeats_a_nonce():
    w3 = _W3(48)  # the RPC never sees the sends
    got = []
    threads = [threading.Thread(target=lambda: got.append(tx_nonce.next_nonce(w3, A)))
               for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(got) == [48, 49, 50, 51, 52]


def test_chain_ahead_wins():
    w3 = _W3(5)
    assert tx_nonce.next_nonce(w3, A) == 5
    w3.eth.count = 9
    assert tx_nonce.next_nonce(w3, A) == 9


def test_failed_send_does_not_leave_a_gap_forever(monkeypatch):
    w3 = _W3(3)
    assert tx_nonce.next_nonce(w3, A) == 3   # this send fails
    monkeypatch.setattr(tx_nonce, "STALE_SECS", 0.0)
    assert tx_nonce.next_nonce(w3, A) == 3   # stale: the chain's count again


def test_reset_chain_is_followed():
    w3 = _W3(40)
    assert tx_nonce.next_nonce(w3, A) == 40
    w3.eth.count = 0                          # a fresh chain
    assert tx_nonce.next_nonce(w3, A) == 0


class _HederaEth(_Eth):
    """No mempool: the count moves only when a send reaches consensus, here
    after ``lands_after`` reads."""

    chain_id = 296

    def __init__(self, count, lands_after):
        super().__init__(count)
        self.reads, self.lands_after = 0, lands_after

    def get_transaction_count(self, address, block="latest"):
        self.reads += 1
        if self.reads == self.lands_after:
            self.count += 1
        return super().get_transaction_count(address, block)


def test_no_mempool_chain_waits_for_the_previous_send(monkeypatch):
    tx_nonce.reset()
    monkeypatch.setattr(tx_nonce, "POLL_SECS", 0)
    w3 = _W3(7)
    w3.eth = _HederaEth(7, lands_after=4)
    assert tx_nonce.next_nonce(w3, A) == 7
    # The second send waits until nonce 7 is on the chain, then takes 8.
    assert tx_nonce.next_nonce(w3, A) == 8
    assert w3.eth.reads == 4


def test_no_mempool_chain_frees_a_nonce_that_never_lands(monkeypatch):
    tx_nonce.reset()
    monkeypatch.setattr(tx_nonce, "POLL_SECS", 0)
    monkeypatch.setattr(tx_nonce, "STALE_SECS", 0.05)
    w3 = _W3(7)
    w3.eth = _HederaEth(7, lands_after=10**9)
    assert tx_nonce.next_nonce(w3, A) == 7
    assert tx_nonce.next_nonce(w3, A) == 7
