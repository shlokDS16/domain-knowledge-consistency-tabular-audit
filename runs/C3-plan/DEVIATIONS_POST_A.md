# C-3 deviations recorded after stage A (DEVIATIONS.md is a stage-A file and stays unchanged; these go to R24 with DV1-DV2)

## DV3 (2026-12-11, controller PRP4-S36, from red-team M3 in research/revamp/audits/REDTEAM_C3_YIELD0.md)

- **What:** `fetch_source` recorded 3 of the 6 source fetches as outcome "ok" (HTTP 200). The pages were publisher script walls (a bot
  challenge, an app shell and a redirect stub), and their extracted texts are 72, 178 and 312 bytes. The card treats a source whose
  text cannot be checked as "source unavailable".
- **Effect:** the per-part passage-failure shares in `C3_SIGN_SUMMARY.json` (V2: not_in_source 11 of 11) are misreported. Under the card
  rule, some of these would be "source unavailable". K_pass is not affected: V1 answered "none" for every feature, and all 11 V2
  passages also fail the alias and same-sentence rules under a perfect fetch (red-team re-run: 9 no_alias, 2 not_same_sentence).
- **Handling:** no stage-A file is changed and no code is amended (R-C2 does not cover c3_validate.py). The paper reports the corrected
  classification beside the recorded one (R24).

## DV4 (2026-12-11, controller PRP4-S36, red-team M2): design foreseeability

- The pre-lock canary (stage A, `canary/pre_lock/`) showed both validators answering "none" for an obvious direction. No end-to-end
  non-pool pilot of validator, passage, fetch and alias check tested the yield assumptions before the lock. The design review, the
  controller included, did not act on this. Reported in R24 with the K_pass = 0 finding.

## DV5 (2026-12-17, controller PRP4-S37): public copies of stage A made six days after the card's date

- Card 6.10 item 9 asked for the public copies the same day as stage A (2026-12-11). They were made on 2026-12-17 on the owner's instruction, by the
  controller from the owner's accounts: public gist https://gist.github.com/shlokDS16/300c24e484f2dd6e19b7a91cc70d2793 (06:49 UTC), Internet Archive
  copy https://web.archive.org/web/20261217064955/https://gist.github.com/shlokDS16/300c24e484f2dd6e19b7a91cc70d2793 (06:49:55 UTC; the page contains the
  stage-A digest 431fdb0d...), e-mail to the supervising author (06:54:56 UTC). Content = runs/C3-plan/public_copy_A_gist.txt (SHA-256 prefix 4d74ac8c58ce53e9, identical to the gist's raw file).
- Effect: none on the commitment. The stage-A digest was timestamped by three OpenTimestamps calendars on 2026-12-11 at 01:20:32 UTC; the public copies add
  a second dated place for it, later than planned. The owner confirmed R22 points 1 and 2 in chat on 2026-12-17.
