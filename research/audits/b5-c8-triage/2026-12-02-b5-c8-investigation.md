# B5 and C8 documentary investigation — completed 2026-12-02

## Recommendations

**B5 — retain needs investigation.** This is a possible risk overlay, and its drawdown reduction
may be useful. The printed overlay CAGR is 4.9 percentage points/year below the printed SPY CAGR
on the shorter requested window and 4.5 points below on the longer one; because the overlay has a
warm-up mask that the benchmark does not share, these differences are not proven same-date return
gaps. They are pretax, zero-cash-yield exploratory comparisons with simplified turnover cost, not
an executable same-dates taxable result. Both
windows were already examined. The actual first scoring dates, stored SPY price adjustment basis,
raw input rows, cash return and feasible fill are unresolved. Next: recover and pin the original
source rows and adjustment basis, then write a same-date bill/cash/SPY comparison specification
with dated data availability, execution, spreads, distributions and lot taxes. Owner choice:
whether the risk/drawdown trade-off is important enough to spend effort on this follow-up. Nothing
is queued.

**C8 — retain as a reusable method; strategy test readiness remains separate.** The $10,000
hand-worked example matched the separate `TaxLotBook` exactly for the given transactions when
assessments, tax payments, sales, distributions and terminal liquidation were called in date order:
$201 2024 tax, $90 2025 tax and $11,169 terminal cash. It does not validate the historical A23
`Book`, the whole TaxLotBook, or any past A23/A24 result. A24 remains NO-GO as a return improvement
against its historical static 1.3× comparator. An exact exposure-matched comparator is still
missing.
Next: before a selected A23/A24/B13 strategy brief, identify which engine it uses and independently
audit that engine's annual accounting/payment event order, then specify fill timing, costs,
distributions, tax assumptions and the achievable comparator. Owner choice: which, if any, of those
strategy candidates should receive a future brief. Nothing is queued.

## Evidence coverage

- [B5 evidence](2026-12-02-b5-evidence.md) inventories the script/output and checks their reported
  values, variance/calibration, lag, cap, cost and cash assumptions. Exact original database
  coverage and adjustment basis are unknown because the row snapshot and raw JSON do not exist in
  the saved artifact. Literature coverage is incomplete; the adjacent gg-library article does not
  substitute for the candidate's original papers.
- [C8 evidence](2026-12-02-c8-evidence.md) maps `Book` and `TaxLotBook`, their tests, data generation
  and event assumptions; includes the reproducible example and compares its isolated run against
  the expected arithmetic. It checks cited A23/A24 figures against the raw JSON. The example only
  checks `TaxLotBook`; it makes no validation claim about `Book` or historical performance.
- Historical windows are used, not fresh. B5's labeled windows are 2021-02-01–2026-04-30 and
  2011-03-01–2026-04-30. C8/A23's real SSO window is 2006-06-21–2026-09-29; its synthetic SSO
  window is 1993-02-01–2006-06-20. Future scoring can count only sessions beginning after a new
  rule registration.
- B5's saved exploratory result is not after tax and has zero cash yield. C8's modeled tax rates
  and financing/distribution sensitivities are assumptions, not observations of future rates.
  C8 A23/A24 leverage exceeds production's 1.0x and is not deployed performance.
- No database was queried or backtest run; no rule was registered, order sent or production state
  changed. Targeted checks passed: 49 TaxLotBook study tests through `scripts/run_tests.sh`, 115
  candidate-content/rewrite tests through the same wrapper, and `python3
  scripts/candidate_contents.py --check`. A 1 GiB test cap was used with the required 4 GiB free
  memory margin; the default 4 GiB cap preflight initially declined to start at 6,699 MiB free.
  The production paper trader and cron remain frozen.

## Decision and handoff

The two recommendations preserve the existing candidate dispositions and historical verdicts.
Reviewers should verify the code-to-claim mapping and figures; this builder's check is self-review,
not either of the two independent vendor reviews required before merge. The current decision is
only whether to pursue the named follow-ups. No paper-trading, deployment or account decision is
implied.

### Review clarification 2026-12-02

The historical A23/A24 drawdown and Sharpe figures are account-value metrics after annual
portfolio-funded tax payments and before terminal liquidation; they are not pretax, despite the
saved Sharpe field name. The +2.5-point financing sensitivity on the real-SSO dates (2006-06-21–
2026-09-29) returned 11.20% versus SPY at 10.40%, or +0.80 points per year, 0.20 points below the
old study's 1.00-point hurdle; this old study-specific bar is not a current requirement. The
historical A23 `Book` also adds trades and distributions from the first new-year bar to shared
accumulators before assessing the prior year. The resulting tax impact has not been measured.
B5's printed windows are requested bounds, not pinned scoring dates. These clarifications do not
rescore a candidate, change a historical verdict, or queue work.

### Further review clarification 2026-12-02

The historical `Book` and separate `TaxLotBook` differ in loss carryforward, income netting, wash
handling and how tax payments are funded. These are code-inspection findings, with no measured
effect on the historical results. The C8 proposal's blanket terminal long-term rate is not how
either book classifies actual lots. UPRO history and the proposed synthetic covariance-gap check
remain unresolved. See the [C8 evidence](2026-12-02-c8-evidence.md#additional-accounting-and-source-clarification-2026-12-02)
and [B5 provenance and exposure notes](2026-12-02-b5-evidence.md#additional-provenance-and-exposure-clarification-2026-12-02).
