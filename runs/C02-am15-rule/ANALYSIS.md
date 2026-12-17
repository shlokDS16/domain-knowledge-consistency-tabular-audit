# AM-15 Part B cross-validated selection check

Status: exploratory, post-freeze. The validation-based choice is evaluated on its own outer fold.

Primary per-table regret: exact HL 0.00784544, one-sided 95% upper bound 0.0183006; a cost below 1% is not shown.
Beside: regret bounds at 0.5% and 2%, always-T and always-G versus the fixed oracle, selection accuracy, and bootstrap interval are in analysis.json.
The primary is recomputed at the 1e-2 descriptive reproduction tolerance in analysis.json when supplied.

## Secondary comparisons

R vs T and R vs G are secondary, Holm-adjusted over two, and add no new H2b finding.
