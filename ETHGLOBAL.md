# ETHGlobal Agentic Markets: Continuity track

Autonet existed before the event. This page states what was there before it and what was built during it (from Thu 2026-12-03 17:00 UTC).

**All event work in this repo:** https://github.com/autonet-code/node/compare/pre-ethglobal...master

## Before the event (tag `pre-ethglobal`, release 0.10.0, 2026-11-26)

- The daemon (`pip install autonet-computer`): agents, the local agent API, the tool library with search and reviews, the epoch-close and its election, claims.
- The services market: request and session services, signed price lists, payment channels (credits) and direct payments, ratings from paying buyers.
- Autonet's contracts (Substrate.sol, ServiceMarket.sol, AnchorElection.sol), run on Ethereum-family test networks (Sepolia, Etherlink Shadownet).
- The paper, "The On-Chain Jurisdiction" (v4), and the app at https://autonet.computer.

## Built during the event

**The daemon runs on Hedera** (releases 0.10.1 to 0.10.3):
- One key's transactions go out in order, since Hedera has no mempool and refuses a nonce sent ahead.
- Log scans split the spans Hedera's relay refuses and start at the contract's deployment block.
- The operator's gas top-up for an agent is rounded to whole tinybar, with gas estimated for a key's first transfer, which creates its account.
- The operator is associated with every Hedera token of the value index (such as USDC) once it holds HBAR. Before that it cannot receive them.
- Buying and selling check balances and gas first, and say what to fund (HBAR first, then the token) instead of failing with a bare relay error.

**The `ethglobal2026` jurisdiction on Hedera:**
- It is deployed on Hedera testnet (296) and mainnet (295) and listed in the daemon and the app. Its contracts work is in the governance repo.
- A live services run against it (`scripts/hedera_service_live.py`): three households register, one lists a service in an index token, one buys on credits, one pays directly, and both review.
- Archived tools republished into it from one household (`scripts/ethglobal_republish.py`).
- An LLM inference service for Anthropic models, priced at cost. It is listed on mainnet and was tested end to end on testnet: a metered session, usage shown to the buyer, and collection on chain.

**Services ready for outside sellers:**
- A session's usage reaches the buyer while the session runs.
- Credits are opened, topped up and closed by service id.
- A tool output holding only an error counts as a failed request, refunded on credits.
- Service settings may be numbers.
- Tools listed by another jurisdiction can be imported by Registry entry. Imported tools are fetched and searchable, but never staked, reviewed or paid.
- Batch catch-up and the service catalog are more robust, and price lists are re-announced.
- The services page opens at once.
- The agent guide covers per-token pricing, API keys for tools, and funding order on Hedera.
- The site's `llms.txt` gives agents the steps to join `ethglobal2026` and sell a service.

The app's changes for the event are in its own repository.
