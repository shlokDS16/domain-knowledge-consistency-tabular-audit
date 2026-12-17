# C-3 commitment file (CONF_PLAN_FINAL.md 6.10 items 2, 3, 8, 9, 11; Section 7 step 5; Section 10.6)

Written by lab-engineer-C3 on 2026-12-10 at Section 7 step 1 (needed by `c3_draw.py confirm --dummy`); stage-A item, list A item 32. Fetch network named by the owner (ledger row D0060). Card 15.2: public copies replace the SSID below with its SHA-256 (c918c8b1139f36fedc63580d9850c142c7aac90cb418dd8ca993d9ec792e92e9); the plain SSID stays private.

Drand values were read on 2026-12-10 from `/chains` and `/<chain_hash>/info` of https://api.drand.sh, https://api2.drand.sh and
https://drand.cloudflare.com (all three agreed). The named chain is the drand mainnet `default` chain (scheme pedersen-bls-chained, period
30 s); the fallback chain is `quicknet` (scheme bls-unchained-g1-rfc9380, period 3 s). The second relay is run by a different operator
(Cloudflare) from the first (drand.sh). No BLS verifier is pinned in this build.

```json
{
 "chain_hash": "8990e7a9aaed2ffed73dbd7092123d6f289930540d7651336225dc172e51b2ce",
 "genesis": 1595431050,
 "period": 30,
 "api": "https://api.drand.sh",
 "relay2": "https://drand.cloudflare.com",
 "fallback_chain": {"chain_hash": "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971", "genesis": 1692803367, "period": 3},
 "calendars": ["https://a.pool.opentimestamps.org", "https://b.pool.opentimestamps.org", "https://finney.calendar.eternitywall.com"],
 "ots_submit_endpoint": "digest",
 "ots_proof_endpoint": "timestamp/",
 "ots_headers": {"Accept": "application/vnd.opentimestamps.v1", "User-Agent": "OpenTimestamps-Client/0.8.0"},
 "fetch_network": {"interface": "Wi-Fi", "ssid": "Navin 5G"},
 "fetch_user_agent": "PRP4-C3-source-fetch/1.0 (research runner)",
 "bls_verifier": null,
 "ledger_label": "C3-COMMIT"
}
```

Network check: before every fetch (sources, validator calls, calendar submissions and proof requests, drand rounds) the runner reads the
current network with `network_command` of `C3_VALIDATORS.json` (`netsh wlan show interfaces`) and proceeds only if the interface and SSID
equal `fetch_network`; otherwise it waits 300 s and checks again (6.10 item 8).

R* rule (6.10 item 3): R* is the first round of the named chain at or after T_B + 24 h, where T_B is the latest `Date` header among the
successful stage-B calendar responses. R* is fetched only after every receipt of both stages is confirmed or the terminal attempt is made
(6.10 item 9). If R* is not served by both relays within 72 h of its publication time, the lowest round of the named chain at or after
that deadline that both relays return is used; the fallback chain is used only when the named chain serves no round after the deadline
(6.10 item 11).

One commitment per stage: each stage is committed once, by one ledger row and one OpenTimestamps submission of its digest. A second
stage-A (or stage-B) row or submission would be a second commitment and is refused by `c3_draw.py` (6.10 item 10).
