# AM-15 step 1: new-table search protocol (PRP4-S31, 2026-12-08). Fixed and hashed BEFORE any search or download.

Purpose: find NEW tables for a pre-registered non-inferiority (NI) extension of H2b (D0048 option B). No data file is opened
or downloaded in this step; only metadata pages and sign-source documents are read.

## Margin (fixed here, with its pre-data source)
NI margin = 1 % relative loss: repaired TabPFN-3.5 (best repaired arm) is non-inferior to the best native monotone tree if
the upper bound of the exact one-sided 95 % HL interval of the log loss ratio over new tables is below log(1.01).
Source: the frozen plan defined "harm = relative loss rise > 1 %" before any held-out result existed
(research/revamp/topic/C02_HELDOUT_PLAN.md l.142, E3; freeze 2026-11-19, research/revamp/decisions/C02_FREEZE.md).
The plan's 0.5 % and 2 % harm sensitivities are reported as NI sensitivities, never as the primary.
Power at this margin (runs/S31-am15-power/out.json, stat_power.md): 19 new tables for 80 %, 26 for 90 % (normal model).

## Inclusion rule (all must hold; checked from metadata and the source document only)
I1. Public tabular dataset, classification or regression, with a stated licence that allows research use and publication of
    aggregate results.
I2. Not one of the 31 sign-file ids (research/revamp/topic/C02_SIGN_FILE.csv) and not the same source as any of them or as
    any excluded duplicate (same-source rule, C02_HELDOUT_PLAN.md l.12, e.g. credit-g 46918 = 31 is ONE source).
I3. At least 200 rows and at least one numeric or ordinal feature with a documented monotone direction.
I4. The direction is stated in a readable source of class D (domain paper, guideline, textbook, official data dictionary) or
    class B (a monotonic-learning benchmark paper declaring the constraint), quoted verbatim with page or section. Class
    follows C02_SIGN_SOURCES.md "Controller ruling applied (2026-11-18): source_class column". Anonymised features
    (e.g. A1..A15) and directions inferred by the searcher do not qualify.
I5. At most one table per underlying record source; at most 4 tables from one application domain (credit, medical risk,
    housing, engineering, ...) so the new set is not one domain.
Blindness: the search reads no model-performance result for any candidate and records none; candidates are listed in the
order found, and no candidate is dropped for a reason other than I1-I5 (each drop is logged with its reason).

## Search space (fixed)
S1 monotonic-learning papers and their benchmark lists: lattice models (Gupta et al. 2016 JMLR), certified / constrained /
   expressive monotonic networks (2011.10219, 2307.07512, Runje and Shankaranarayana 2023), counterexample-guided (2006.08852),
   Dervovic et al. 2406.13427, arXiv 2512.17945, monotone GBDT papers; S2 OpenML and UCI dataset pages whose documentation
   states a direction; S3 clinical risk-score and engineering-law sources for public datasets (e.g. guideline risk factors,
   Abrams' water-cement law). Each query and page visited is logged.

## Stop rule
- At least 19 qualifying tables after a citation-validator confirms every quote: proceed to AM-15 proper (owner GPU yes).
- 12 to 18: stop and report to the owner (power below 80 %; table in stat_power.md).
- Fewer than 12: route B ends; nothing is run; the paper reports the frozen H2b verdict only.

## Outputs
research/revamp/design/am15_search/candidates.csv (table, source id/url, licence, rows, task, feature, sign, quote, locator,
class, domain, I1-I5 status), search_log.md (queries, pages, drops with reasons). Validation: citation-validator report
research/revamp/design/am15_search/VALIDATION.md (proposer is never validator).
