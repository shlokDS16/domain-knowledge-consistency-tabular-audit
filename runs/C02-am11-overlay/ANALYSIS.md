# C02 main analysis

Family ['H1', 'H1c', 'H2b'], m (non-zero) {'H1': 13, 'H1c': 13, 'H2b': 11}, attainable {'H1': True, 'H1c': True, 'H2b': True}, Holm thresholds [0.0167, 0.025, 0.05]
- H1: HL 0.3420 [0.2718, 0.4127] exact coverage 95.2%, p=0.0001221 (m=13, zeros dropped 0) -> SUPPORT (base SUPPORT; no flags)
  random_state SD of table VPR: 0.0278
  primary seed-0 median VPR 0.3317 beside default-ensemble median 0.3041
- H1c: HL 0.2348 [0.1403, 0.3221] exact coverage 95.2%, p=0.0002441 (m=13, zeros dropped 0) -> DIFFERS (base DIFFERS; no flags)
- H2b: HL -0.0163 [-0.0439, 0.0194] exact coverage 95.8%, p=0.1392 (m=11, zeros dropped 0) -> INCONCLUSIVE, source-stratum-dependent, residual-violation, missingness-dependent (base INCONCLUSIVE; B-only median on the other side of the threshold; A2 table-level median E1b(a) 0.0195 above 0.01; adverse imputation discordant)
A2 table-level HL median E1b(a) rate: 0.0195 (residual-violation qualifier above 0.01; H2b wording only)
S3 H2b d by k stratum (descriptive, no interaction test):
  k=1: m=4, median -0.0497, HL -0.0452, below 0 on 3 of 4
  k=2: m=3, median -0.0109, HL -0.0068, below 0 on 2 of 3
  k>=3: m=4, median -0.0089, HL -0.0065, below 0 on 3 of 4

Sensitivities (descriptive except the closed set S):
  H1 without_46929: 0.3405 [0.2642, 0.4184] m=12 coverage 95.8%
  H1 without_UCI-304: 0.3420 [0.2718, 0.4127] m=13 coverage 95.2%
  H1 without_46919: 0.3436 [0.2716, 0.4260] m=12 coverage 95.8%
  H1 D_only: 0.3431 [0.1566, 0.5296] m=5 coverage 93.8%
  H1 B_only: 0.3341 [0.2497, 0.4184] m=8 coverage 96.1%
  H1 without_terms_restricted: 0.3486 [0.2661, 0.4310] m=10 coverage 95.1%
  H1 tol_1e-2: 0.3089 [0.2401, 0.3751] m=13 coverage 95.2%
  H1c without_46929: 0.2287 [0.1230, 0.3203] m=12 coverage 95.8%
  H1c without_UCI-304: 0.2348 [0.1403, 0.3221] m=13 coverage 95.2%
  H1c without_46919: 0.2363 [0.1256, 0.3797] m=12 coverage 95.8%
  H1c D_only: 0.2757 [0.0183, 0.4075] m=5 coverage 93.8%
  H1c B_only: 0.2203 [0.0937, 0.3339] m=8 coverage 96.1%
  H1c without_terms_restricted: 0.2417 [0.1230, 0.3873] m=10 coverage 95.1%
  H1c tol_1e-2: 0.2187 [0.1294, 0.2928] m=13 coverage 95.2%
  H2b without_46929: -0.0250 [-0.0479, 0.0023] m=10 coverage 95.1%
  H2b without_UCI-304: -0.0163 [-0.0439, 0.0194] m=11 coverage 95.8%
  H2b without_46919: -0.0213 [-0.0479, 0.0194] m=10 coverage 95.1%
  H2b D_only: -0.0407 [-0.0620, -0.0109] m=5 coverage 93.8%
  H2b B_only: 0.0066 [-0.0550, 0.0682] m=6 coverage 96.9%
  H2b without_terms_restricted: -0.0279 [-0.0585, 0.0103] m=8 coverage 96.1%
  H2b uncapped_only: -0.0439 [-0.0620, -0.0109] m=6 coverage 96.9%
  H2b minA4A6: -0.0214 [-0.0568, 0.0194] m=11 coverage 95.8%