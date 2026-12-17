# AM-15 step 1 search log

Searches were limited to S1–S3. No data files were downloaded. No model-performance results were recorded. Search-result snippets and opened pages were screened only for dataset identity, metadata, and documented feature directions.

## Queries and pages, in order

1. **S1 query:** `monotonicity constraints datasets monotonic classification benchmark paper named features dataset monotonicity`; `monotonic neural networks benchmark datasets monotone features UCI monotonicity constraints housing diabetes datasets`; `arXiv monotonic learning benchmark datasets feature constraints UCI dataset application`.
   - Search results reviewed: Gupta et al. (2016) lattice paper; Runje & Shankaranarayana (2023) constrained monotonic networks; monotone nonlinear models; monotonic-classification overview and related papers.
2. **S1/S3 query:** `"monotonic" "dataset" "features" risk score UCI monotone benchmark named feature`; `"monotonicity constraints" "dataset" feature monotone "UCI" benchmark`; `engineering monotonic relationship public dataset feature target monotonic regression dataset water cement strength law dataset`; `clinical risk score public dataset monotonic feature risk increases blood pressure age dataset`.
   - Search results reviewed included concrete strength sources and monotonic benchmark papers. Concrete Compressive Strength was excluded as same source as the already-used concrete table (OpenML 44959).
3. **Opened** Runje & Shankaranarayana, *Constrained Monotonic Neural Networks*, Appendix B, pp. 16–17: https://proceedings.mlr.press/v202/runje23a/runje23a.pdf#page=16. Read dataset descriptions for COMPAS, Blog Feedback, Lending Club, Auto MPG, and Heart Disease. COMPAS, Blog Feedback, Auto MPG, and Heart Disease are already represented by the supplied used-source list; Lending Club was retained for metadata review.
4. **Opened** *Learning Monotone Nonlinear Models*, Table 1 and §7.1: https://www.mathematik.uni-marburg.de/~eyke/publications/mlj-choquet-draft.pdf#page=19. Its named benchmark datasets were screened; the excerpt states only that monotonicity is a reasonable assumption and does not give a named feature-to-direction statement. No candidate retained.
5. **Opened** Eckhardt & Kliegr, UTA-NM paper, Table 2: https://nb.vse.cz/~klit01/papers/uta_nonmonotone_web.pdf#page=4. Reviewed its monotone-class UCI list. It does not document a direction for a named feature in the listed datasets; no candidates retained.
6. **Opened** Gupta et al. (2016), *Fast and Flexible Monotonic Functions*, Table 2 and §7: https://mayagupta.org/publications/FastAndFlexibleMonotonicFunctions_NIPS2016.pdf#page=6. Adult is already used; product-group datasets are not publicly identified by name; no new candidate retained.
7. **S3 query:** `site:archive.ics.uci.edu/dataset mammographic mass BI-RADS assessment 961 license`; `BI-RADS categories increasing suspicion malignancy quote official ACR assessment category`; `UCI breast cancer Wisconsin original 699 license feature clump thickness malignancy source tumor size`.
8. **Opened** UCI Mammographic Mass metadata: https://archive.ics.uci.edu/dataset/161/mammographic%2Bmass. Confirmed classification, 961 instances, CC BY 4.0, BI-RADS assessment feature, and severity target. Retained the BI-RADS feature only.
9. **Opened** ACR BI-RADS Atlas—Mammography, Table 6: https://cs.acr.org/-/media/ACR/Files/RADS/BI-RADS/Mammography-Reporting.pdf#page=15. Read the primary sign source itself; the category language supports the positive direction for the dataset's BI-RADS assessment feature.
10. **S3/S2 query:** `Pima Indians dataset monotonic constraints glucose BMI age diabetes risk documented direction`; `official guideline increasing fasting plasma glucose risk of diabetes quote diabetes risk increases glucose level`; `UCI Pima Indians diabetes dataset license rows 768`.
11. **Opened** UCI page at https://archive.ics.uci.edu/dataset/34/pima%2Bindians%2Bdiabetes. The current UCI page is an unrelated time-series Diabetes dataset with one instance, not the 768-row Pima table; excluded from consideration.
12. **S1/S2 query:** `Kaggle Lending Club loan data wendykan license rows 887379 dataset`; `site:archive.ics.uci.edu/dataset UCI datasets monotonic benchmark "monotonic" ordinal datasets feature direction`; `Lending club public data dataset Zenodo license row count loans default dataset`.
13. **Opened** Kaggle Lending Club metadata: https://www.kaggle.com/c/lending-club/data. Its metadata identifies the license as “Subject to Competition Rules” and does not expose a row count. **Reopened** Runje & Shankaranarayana Appendix B p. 16 at the same PDF URL for its verbatim Lending Club direction statement. Dropped its five named feature rows at I1: the available metadata does not establish that research use and publication of aggregate results are permitted.

## Final count

- Qualifying tables (distinct): **1**
- By domain: medical imaging **1**
- By class: D **1**, B **0**
- Dropped candidate table: Lending Club loan data (five documented feature rows; I1 failed).

# Pass 2 (2026-12-08)

## Full exclusion list fixed before Pass 2 searches

**31 sign-file IDs and names (source is already represented):** 46932 HELOC; 46962 Taiwanese bankruptcy prediction; 46950 Polish companies bankruptcy; 1068 PC1; 1050 PC3; 1480 ILPD; 1510 WDBC; 46922 Diabetes130US; 46940 Marketing Campaign; 44972 red wine; 44994 cars; 44960 energy efficiency; 44970 QSAR fish toxicity; 44956 abalone; 44962 forest fires; 44984 CPS88 wages; 44990 Brazilian houses; 45012 FIFA; 44974 video transcoding; 44992 FPS benchmark; 46920 airline customer satisfaction; 46956 seismic bumps; 44 Spambase; 1590 Adult; 38 sick; 42192 COMPAS two years; UCI-304 BlogFeedback; 196 Auto MPG; 982 Heart-C; 46929 GiveMeSomeCredit; 46919 Taiwan credit-card default.

**Development tables (never eligible):** OpenML 31 credit-g, 37 diabetes, 1067 KC1, 44957 airfoil, 44959 concrete compressive strength, 44977 California housing. Source: C02_HELDOUT_PLAN.md §1.1 and DATA_LANDSCAPE.md §7.

**Same-source exclusions from the held-out plan:** 46904 airfoil (=44957); 46918 credit-g (=31); 46934 houses (=44977 California); 46942 Miami housing (= odd-source 44983; also noncommercial on the cited copy); 1464 blood-transfusion (TabArena copy 46913 is odd); 46910 bank-marketing (CC18 copy 1461 is odd); 1053 jm1 (odd sibling/source of KC1). Already excluded within final pool: 46954 (=44970); 46952 and 1494 QSAR biodegradation (no documented sign); 46964 wine quality (=44972 red wine). Source: C02_HELDOUT_PLAN.md §1.1, lines 1-12.

The above is the complete working exclusion list for this pass. Candidate copies of these records are treated as one source and not reconsidered as new tables. No data files downloaded or opened; no model results examined.

## Pass 2 searches and candidate decisions

1. **Credit search:** Statlog German, Australian and Japanese credit approval UCI metadata; credit risk direction sources; Zenodo 10.5281/zenodo.11295915/11295916 (Ariza-Garzón et al. 2024) and openly licensed Lending Club copies. German UCI metadata: CC BY 4.0, 1,000 rows. Direction screening found no admissible direction statement in a class D/B source for a named feature; the opened 2024 case-study source uses counterfactual feature constraints, not a domain direction. German drops I4. Australian/Japanese credit metadata search did not establish page-level licence + row-count details in the inspected results; drop I1 (metadata evidence insufficient). Zenodo Lending Club metadata identifies CC BY 4.0 and an academic granting-model dataset, but no row count was exposed in the opened record; direction evidence was not a qualifying class D/B source. Drop I3/I4. Other Lending Club copies: Kaggle competition rules fail I1 as logged in Pass 1; CC0 copy is identified by a repository DATA.md as CC0 and 2,260,701 rows, but no class D/B direction evidence for its stated labels/features was verified; drop I4.
2. **Medical search:** Pima OpenML 43483: CC0, 768 rows; one OpenML mirror includes researcher-authored bins, not a D/B source, so glucose/diabetes signs cannot be taken from it (I4). CKD UCI: 400 rows; metadata surfaced clinical features, but no qualifying named feature-to-class direction source located (I4). Statlog Heart: CC BY 4.0, 270 rows; no qualifying sign source located (I4). Wisconsin Breast Cancer Original UCI: CC BY 4.0, 699 rows; UCI provides feature scale and benign/malignant coding but not the required clinical direction statement; I4. Framingham open copies: no authoritative page with both qualifying licence/row metadata and a D/B named direction was verified; I1/I4. Cardiovascular and stroke-prediction copies: opened sources identify clinical features/rows, but Kaggle/community copy licensing was not verified from a metadata page and no D/B direction mapping to the dataset's outcome was verified; I1/I4. Liver datasets: UCI ILPD/source is already used as 1480, so I2; other named liver tables not verified to have both licence/rows and a qualifying direction source, so I1/I4.
3. **Economics/housing/consumer:** Medical insurance charges, diamonds, Ames, King County and Melbourne housing: metadata/description leads were screened; no qualifying licensed metadata + class D/B feature direction pair was verified in opened sources. Drop I1/I4 as applicable. Boston Housing: drop I1/I5; historic B data has ethical/provenance concerns and no qualifying current licence/ethics basis established for reuse. No claim of a safe or approved licence is made.
4. **Mobility/education/environment/engineering:** Student Performance UCI, white wine, bike sharing, Seoul bike, electricity/energy and candidate engineering tables: white wine is same underlying Cortez wine-quality source as red wine 44972 and is I2; energy efficiency is already in sign file (44960), I2. No other named candidate reached I3+I4 with metadata and a D/B direction quote. Engineering tables named in the screened S1 benchmark lists (Airfoil, Yacht and similar) were either development/same-source excluded or the opened papers listed benchmark names without a named-feature domain direction; I2/I4. Ames etc. no data or performance results inspected.
5. **S1 completion sweep:** Revisited the Pass 1 S1 papers noted there (Gupta et al. 2016; Runje & Shankaranarayana 2023; monotone nonlinear models; UTA-NM) and screened listed tables not opened in Pass 1. Names yielding new candidate checks are reflected above and in candidates.csv. Papers' benchmark inclusion alone does not satisfy I4 unless class B explicitly declares a constraint for a named feature; none of the additional names screened yielded a row satisfying all inclusion rules.

## Pass 2 table-level disposition

Every requested table is represented in candidates.csv, including explicit status/reason. No Pass 2 table qualifies. This pass adds no qualifying distinct table; total across both passes remains one (Mammographic Mass, Pass 1). Domain caps were therefore not binding; extras are not counted as qualified.

QUALIFYING_TABLES=1

### Pass 2 metadata checks added after the initial disposition

- Opened UCI Bike Sharing metadata: CC BY 4.0, 17,389 rows (corrected in candidates.csv); no D/B direction quote found (I4).
- Opened UCI Seoul Bike metadata: CC BY 4.0, 8,760 rows; no D/B direction quote found (I4).
- Opened UCI Student Performance metadata: CC BY 4.0; UCI page confirms named regression/classification tasks, but no class D/B feature direction quote found (I4).
- Framingham: official BioLINCC page says access requires IRB/Ethics Committee approval; the teaching mirror has no licence. The Zenodo derived copy page has no clearly stated licence in the opened record. Thus available copies fail I1; no clinical table admitted.
- King County: opened Hugging Face metadata identifies CC0 but is a community mirror; without a verified source-level direction statement for a named predictor, I4 fails.
- Statlog German UCI metadata opened directly (CC BY 4.0, 1,000). Statlog Heart UCI metadata opened (CC BY 4.0, 270). Breast Cancer Wisconsin Original UCI metadata opened (CC BY 4.0, 699). Pima OpenML metadata opened (CC0, 768). CKD UCI metadata opened (400 rows; CC BY 4.0 per UCI); all fail I4 on the evidence located.
- Source pages/results opened for Zenodo Lending Club record, CC0 Lending Club copy notes, insurance, diamonds, Ames and bike/Seoul/student candidate records. Where metadata pages did not expose a table-level licence or row count, candidates stay failed at I1 or I3 rather than receiving an inferred value.

QUALIFYING_TABLES=1
