# C02 main analysis

Family ['H1', 'H1c', 'H2b'], m (non-zero) {'H1': 13, 'H1c': 13, 'H2b': 11}, attainable {'H1': True, 'H1c': True, 'H2b': True}, Holm thresholds [0.0167, 0.025, 0.05]
- H1: HL 0.3196 [0.2495, 0.3991] exact coverage 95.2%, p=0.0001221 (m=13, zeros dropped 0) -> SUPPORT (base SUPPORT; no flags)
  random_state SD of table VPR: 0.0291
  primary seed-0 median VPR 0.2962 beside default-ensemble median 0.3041
- H1c: HL 0.2045 [0.0940, 0.2982] exact coverage 95.2%, p=0.001221 (m=13, zeros dropped 0) -> DIFFERS (base DIFFERS; no flags)
- H2b: HL -0.0163 [-0.0439, 0.0102] exact coverage 95.8%, p=0.07373 (m=11, zeros dropped 0) -> INCONCLUSIVE, source-stratum-dependent, residual-violation (base INCONCLUSIVE; B-only median on the other side of the threshold; A2 table-level median E1b(a) 0.0184 above 0.01)
A2 table-level HL median E1b(a) rate: 0.0184 (residual-violation qualifier above 0.01; H2b wording only)
S3 H2b d by k stratum (descriptive, no interaction test):
  k=1: m=4, median -0.0497, HL -0.0452, below 0 on 3 of 4
  k=2: m=3, median -0.0109, HL -0.0061, below 0 on 2 of 3
  k>=3: m=4, median -0.0089, HL -0.0065, below 0 on 3 of 4

Sensitivities (descriptive except the closed set S):
  H1 without_46929: 0.3402 [0.2594, 0.4127] m=12 coverage 95.8%
  H1 without_UCI-304: 0.3196 [0.2495, 0.3991] m=13 coverage 95.2%
  H1 without_46919: 0.3234 [0.2347, 0.4121] m=12 coverage 95.8%
  H1 D_only: 0.3431 [0.1566, 0.5296] m=5 coverage 93.8%
  H1 B_only: 0.2961 [0.2149, 0.3882] m=8 coverage 96.1%
  H1 without_terms_restricted: 0.3441 [0.2661, 0.4291] m=10 coverage 95.1%
  H1 tol_1e-2: 0.2849 [0.2127, 0.3629] m=13 coverage 95.2%
  H1c without_46929: 0.2232 [0.1230, 0.3084] m=12 coverage 95.8%
  H1c without_UCI-304: 0.2045 [0.0940, 0.2982] m=13 coverage 95.2%
  H1c without_46919: 0.2028 [0.0792, 0.3084] m=12 coverage 95.8%
  H1c D_only: 0.2757 [0.0183, 0.4075] m=5 coverage 93.8%
  H1c B_only: 0.1513 [0.0147, 0.2937] m=8 coverage 96.1%
  H1c without_terms_restricted: 0.2424 [0.1230, 0.3834] m=10 coverage 95.1%
  H1c tol_1e-2: 0.1949 [0.1055, 0.2675] m=13 coverage 95.2%
  H2b without_46929: -0.0250 [-0.0465, 0.0023] m=10 coverage 95.1%
  H2b without_UCI-304: -0.0163 [-0.0439, 0.0102] m=11 coverage 95.8%
  H2b without_46919: -0.0213 [-0.0465, 0.0102] m=10 coverage 95.1%
  H2b D_only: -0.0407 [-0.0620, -0.0109] m=5 coverage 93.8%
  H2b B_only: 0.0023 [-0.0523, 0.0497] m=6 coverage 96.9%
  H2b without_terms_restricted: -0.0279 [-0.0572, 0.0103] m=8 coverage 96.1%
  H2b uncapped_only: -0.0439 [-0.0620, -0.0109] m=6 coverage 96.9%
  H2b minA4A6: -0.0224 [-0.0556, 0.0102] m=11 coverage 95.8%