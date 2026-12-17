# OWNER CARD (PRP4-S21, 2026-11-24): kNN/NaN defect in the in-support grid; how to record it

Status: RULED 2026-11-24 ~17:50 IST: option C (OI-036, D0025). Consequential: goes to a Codex debate after Codex returns (after 2026-11-25 23:58 IST);
debate folder named in research/debates/index.jsonl (slug `knn-nan-defect`). Nothing is rerun, repaired or dropped until the owner rules.
Evidence: research/revamp/audits/VERIFY_KNN_NAN_S21.md (independent gate-auditor, Sonnet; VERDICT: CONFIRMED), built on
research/revamp/reports/SECONDARY_AND_NAN_S20.md (lab-engineer). Every number below is quoted from VERIFY_KNN_NAN_S21.md.

## What is true (plain words)
1. When a table has a missing value in any other numeric column, the code's neighbour search breaks: every probe row gets the
   same 50 neighbours, the first 50 training rows in file order. So on those tables the "local in-support grid" of the plan
   (plan line 135) is really one shared grid. Affected in tier A: 196 (weight, displacement), 46929, 46950, 982; tier B: 38,
   46920 (Departure), 46940. The other nine tier-A tables have no missing column and are untouched (VERIFY s2, s5 caveat).
2. The plan promised median imputation for kNN and linear models (plan line 185); the code has none (only the lattice worker
   imputes). Same root cause: A10 is NaN or fails on these tables and A19 fails (VERIFY s6). A10/A19 are not in H1, H1c, H2b.
3. The same neighbour function feeds the node repairs A2, A5, A8 (read from code, not measured; VERIFY s3 last point).
4. Separate gap found on the way: the plan says the H1 verdict must hold under grid sensitivities (i) marginal grid and
   (ii) density rule, "otherwise it is stated as grid-dependent" (plan line 135). Neither was run for A1 (VERIFY s4).
5. Descriptive check, not pre-registered: dropping the four tier-A tables together (m = 9) leaves H1 SUPPORT and H1c DIFFERS
   with the same Holm decisions (VERIFY s5). The pre-registered leave-one-table-out members are already in analysis.json.
   A joint four-table exclusion is outside the closed sensitivity set and plan line 186 forbids adding sensitivities after
   the freeze, so it can only appear as a labelled post-hoc deviation analysis, never as a "sensitivity".

## Options (the frozen confirmatory result is kept and reported in every option)
- A. Disclose only. Keep the frozen H1/H1c/H2b result as the confirmatory record; record the defect as a deviation and a
  limitation; report the pre-registered leave-one-out members as robustness and the four-table exclusion as a labelled post-hoc
  row. No GPU. Cost to the paper: the plan-promised imputation stays unimplemented, the corrected values of the four tables are
  unknown, and with (i)/(ii) missing the H1 wording must say grid robustness was not tested.
- B. Disclose and correct. As A, plus a dated amendment that adds training-fold median imputation to the neighbour distance (and
  to A10/A19, as plan line 185 says), then reruns only the affected units (A1, A3 and the node repairs on the seven tables above).
  The corrected results are reported beside the frozen ones, labelled as a post-result deviation. Needs a GPU block (TFM reruns);
  the GPU is held by FR-SB until Wed 2026-11-25 23:00 IST.
- C. (Recommended) B plus the two grid sensitivities (i) and (ii) for A1 that the plan already requires, in the same GPU block.
  This completes the pre-registration rather than adding to it, and lets the H1 sentence be the plan's own wording.

Why C first: B and C move the code toward what the plan promised, not away from it; both results are shown, so no outcome is
switched; and the descriptive check (point 5) suggests the verdict words are unlikely to move, so the cost is GPU time and one
amendment record, not risk to the claim. A is the cheapest and honest, but leaves a referee two easy points (unimplemented
imputation, missing pre-registered sensitivity). Codex reviews whichever the owner picks before any code changes.

## Not part of this decision (S20 concerns still unverified; next for the controller)
41-point vs 21-point grid agreement above the plan's limit; A22 non-zero E1 VPR on some tables (plan makes zero a stop
condition); R1 worse than A4 on all tables. Each gets its own independent check before GATE EXPERIMENTS.

## Owner ruling
2026-11-24 ~17:50 IST, Shlok in chat to PRP4-S21: "Option C". Recorded as OI-036 and decision D0025.
