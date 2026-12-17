# AM-15 part A proposal: from violation rate to wrong-way decision flips (PRP4-S31 controller, 2026-12-08)

## Why
Both PG10 deciders named the same significance gap in the audit, the paper's strongest result: E2 "The violation rate is a
pair-count on probe grids, with no demonstrated link to any downstream decision error, such as a mis-ranked credit applicant"
(PG10_E2_S28.md s2); E1 "This is a prevalence finding, not a harm finding" (PG10_E1_S28.md s2). Codex (debate
2026-12-08-PRP4-S31-am15-rule-check, claim 1) asked whether a better improvement than the rule check exists. Part A turns the
audit into a decision-level quantity with NO new model fit.

## Data (stored, frozen runs; no fit, no GPU)
runs/C02-main/results/<table>__s<seed>__tfm_grid.curves.npz (A1, unrepaired TabPFN-3.5) and <table>__s<seed>__gbdt_lgb.curves.npz
(A3, unconstrained LightGBM): per documented feature and outer fold, x and f arrays of 200 probe rows x 22 grid points (the H1/H1c
probe points). AM-11 overlay corrections apply where the overlay re-ran units (runs/C02-am11-overlay). Operating thresholds come from
labels of the fold's outer-TRAINING rows only (frozen fold code; data read, no fit).

## Quantity
For a probe row, its curve along the feature's grid ordered in the documented direction is a sequence of predicted outputs.
A wrong-way decision flip at threshold t: the curve crosses t against the documented direction between two adjacent admissible grid
points (e.g. a documented risk factor rises and the decision moves from "high risk" to "low risk"), with the frozen tolerance and
admissibility rules of H1 (kNN clipping, tolerance max(1e-3, 10 x jitter floor) of the row's range) applied unchanged.
Decision-flip rate (DFR) per table = share of probe rows with at least one wrong-way flip, averaged like VPR (feature, fold, seed).
Thresholds (fixed now): classification: (i) fold training prevalence of the positive class, (ii) 0.5; regression: (i) fold
training median of the target, (ii) training mean. Threshold (i) is primary.

## Estimands (exploratory, post-freeze; seen curves, never computed quantity)
A-1: HL median over tier-A tables of DFR(A1) with exact 95 % interval (descriptive; how often a documented violation changes a decision).
A-2: paired d = DFR(A1) - DFR(A3), HL with exact interval (does the TFM-vs-GBDT difference survive at the decision level?).
A-3: conversion ratio DFR / VPR per arm (share of violations that change a decision), descriptive.
Beside: threshold (ii); per-table values in the supplement; the grid sensitivity of H1c (E1 (i)) carried to A-2 if the stored
sensitivity curves allow it, otherwise stated as not available.
No verdict word that upgrades H1/H1c; the reading is "X % of probe rows would receive a different decision in the wrong direction".
