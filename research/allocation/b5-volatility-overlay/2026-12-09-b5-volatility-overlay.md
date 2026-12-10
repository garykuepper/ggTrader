# B5 Volatility Overlay Fixture Review: SPY and BIL Accounting

**Classification** — Internal Quantitative Research & Engineering Strategy

**Date** — 2026-12-09

**Audience** — Allocation decision owner and research engineering

## 1. Executive Summary & Core Engine Audit

The B5 overlay did not beat SPY buy-and-hold on synthetic Case (h), from
**2027-07-29 through 2027-09-30** (`--eval-start 2027-07-29 --eval-end 2027-09-30`).
In Case (h), all trades used precommitted illustrative overlay weights (`50%`
and then `25%` SPY) on an invented price path rather than live computed
volatility signals; Case (f) tests the live signal-to-open calculation
separately. After execution costs incurred through the evaluation close and
known accrued tax, its pre-sale `scoring_mark` was **$147.17721870 lower**
($1,139.92255630 vs. $1,287.099775). After final sales, costs and all modeled
tax, its `settled_terminal_cash` was **$84.641081735 lower** ($1,097.02486079
vs. $1,181.665942525). The settled gap is smaller because `scoring_mark` deducts
only realized accrued tax (`$0` on unrealized gains held by SPY and the
monthly mix), whereas terminal liquidation realizes and taxes all remaining
gains before arriving at settled cash. All three arms settled on 2028-01-10,
before the **2028-06-30T23:59:59-04:00** cutoff.
[Raw results, `result.arms`](_b5_volatility_overlay_results.json).

Mean SPY exposure, the average share of gross closing account value held in
SPY, was 22.85% in the overlay and 72.68% in the monthly 75/25 SPY/BIL mix.
Their difference was **−49.83 percentage points**, outside the 5-point tolerance.
This set `descriptive_only = true`, so the monthly comparison describes what
happened with different stock exposure. The fixture establishes the accounting
and execution behavior on invented data. The after-tax trade-off on actual
future prices remains unknown.
[Raw results, `result.exposure_mismatch_pp`](_b5_volatility_overlay_results.json).

All arms started with $1,000 of invented cash on the same 45 New York Stock
Exchange sessions. The overlay used supplied weights of 50% and then 25% SPY
with the rest targeted to BIL, the Treasury-bill fund. Case (f) tests the weight
calculation separately. The version 26 journal records fills, distributions and
tax. The production paper trader and cron stay stopped. The research exposure
cap is 1.0x, matching the production setting of one dollar of gross market
exposure per dollar of account equity.
[Hand cases (f) and (h)](../../audits/b5-c8-accounting/evidence/2026-12-09-b5-v26-hand-cases.md),
[Accounting acceptance](../../audits/b5-c8-accounting/evidence/2026-12-09-b5-task-5-acceptance-v2.md).

## 2. Quantitative Performance Context

The cash values below use the pinned hand-case precision, with the runner's
unrounded values retained in the raw JSON. All three 2027-09-30 marks are
provisional because final dividend tax character was pending. The mark is
account value at the last close before selling remaining shares. Settled cash
includes liquidation costs and all modeled tax through completion. Turnover
is the value of trades including terminal sales, divided by starting wealth.
[Raw results, `result.arms`](_b5_volatility_overlay_results.json).

| Arm | 2027-07-29 mark | 2027-09-30 pre-sale mark | Settled cash | Total costs | Total tax | Turnover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B5 overlay | $999.14978750 | $1,139.92255630 | $1,097.02486079 | $2.531967 | $56.44317221 | 2.532x |
| Monthly 75/25 SPY/BIL | $999.099775 | $1,238.04976250 | $1,150.42443465 | $2.119945 | $86.45562035 | 2.120x |
| SPY buy-and-hold | $999.099775 | $1,287.099775 | $1,181.665942525 | $2.06993250 | $104.264124975 | 2.070x |

Drawdown is the largest fall from a prior high in marked wealth, counting
starting cash as the first high. The Sharpe ratio divides average daily
return by its variability and scales it to a 252-session year. Annualized
returns scale this 45-session path to a year. These figures describe the
constructed path. No held-out market performance or market gate pass rate
was measured. [Raw results, `result.arms.*.metrics`](_b5_volatility_overlay_results.json).

| Arm | Return to pre-sale mark | Annualized mark return | Sharpe (252) | Max drawdown | Mean SPY exposure |
| --- | ---: | ---: | ---: | ---: | ---: |
| B5 overlay | 13.99% | 108.21% | 3.4211 | −0.67% | 22.85% |
| Monthly 75/25 SPY/BIL | 23.80% | 230.62% | 3.4362 | −0.09% | 72.68% |
| SPY buy-and-hold | 28.71% | 310.99% | 3.2932 | −0.09% | 90.26% |

The overlay also finished **$98.12720620** below the monthly mix in the
pre-sale mark and **$53.39957386** below in settled cash. It had the largest
drawdown on this fixture and paid the least tax. In each arm, starting cash
plus trading profit before costs and gross distributions, minus costs and
taxes, equals terminal cash within the fixture's $0.000000001 absolute
tolerance. All arms ended with zero unpaid tax.
[Hand case (h), terminal cash identity](../../audits/b5-c8-accounting/evidence/2026-12-09-b5-v26-hand-cases.md#h-three-arm-reconciliation-on-one-session-path).

The capped run used Git `ec59fd90ead03a829f1bd156c086536cb48f67e4`.
The raw results SHA-256, a fingerprint of the file's bytes, is
`4f944b1e7b985c98593fb8726b8713874b34da04942727c3b5de5bee67004004`.
[Raw CLI output](_b5_volatility_overlay_results.json).

## 3. Actionable Research Directions

### Rank 1: Complete the prospective test specification offline

**Mechanism.** Divide the expanding median of available 21-session SPY daily
return variance estimates (how widely returns move around their average) by the
latest estimate, cap SPY weight at `1.0` (`100%`), and target the remainder
(`1 - w_SPY`) to `BIL` (the short-term Treasury-bill fund), leaving `0.5%`
uninvested as a cash reserve.

```text
w_SPY(t) = min(1.0, median(var_1..var_k) / var_k),   k >= 252 (273 daily closes)
```

**Why it differs from rejected work.** Earlier historical backtests (the prior
five-construction ledger) used backward-adjusted prices or ignored real-time
cutoff availability, cash-settlement lags, and short-term vs. qualified tax
character; this prospective design freezes inputs at real **20:30 ET** /
**09:00 ET** capture cutoffs under Option A-B5 (`Massive` daily market-data
vendor plus `State Street` issuer supplements for `SPY` and `BIL`).

**WFO / prospective evaluation framework.** Fixed-rule forward evaluation (no
parameter sweep or numerical pass bar) comparing `B5 overlay`, `monthly 75/25
SPY/BIL`, and `SPY buy-and-hold` over identical NYSE (New York Stock Exchange)
sessions through **2027-09-30** (`2028-06-30 23:59:59 America/New_York`
settlement cutoff). Prerequisite owner gates: verify Massive + State Street
coverage, resolve the opening cash balance ($100,000 brief proposal vs. $1,000
current replay constant), and freeze the 273-close `SPY` calibration prefix.

**Payoff / Effort / Failure.** Expected payoff magnitude: **unvalidated** (any
drawdown protection and its after-tax cost vs. `monthly 75/25` or `SPY` have
not been measured on actual prices). Effort: **S** (source verification plus
opening-cash reconciliation in `code/b5_volatility_overlay.py` and dated
registration commit). Primary risk: exposure mismatch exceeds 5 percentage points
(making comparisons descriptive only), or delayed Massive two-year historical
coverage prevents starting before `2027-09-30`.
[Proposed brief](2026-12-03-b5-volatility-overlay-brief.md),
[Registration proposal](2026-12-09-prospective-registration-proposal.md).

## 4. Completed & Closed Research Arcs (Do NOT Re-Propose)

The scoped fixture-accounting question is closed by the v26 acceptance. The
three-arm fixture demonstrates the reconciliation and records the exposure
tolerance failure and SPY underperformance above. Earlier historical inverse
variance and inverse volatility remain in the five-construction ledger with
their original results.
[Accounting acceptance](../../audits/b5-c8-accounting/evidence/2026-12-09-b5-task-5-acceptance-v2.md),
[Five-construction ledger](2026-12-03-b5-volatility-overlay-brief.md#1-question-and-arms).

## 5. Operational Roadmap: Recommended First Action

**Review the dated registration proposal and resolve the opening balance before
any activation.** The authenticated SPY/BIL pilot, capture deployment and
frozen registration each have separate owner decisions. Verify the regular
NYSE open and close, complete dated price and action coverage, and the
273-close SPY calibration before setting the first prospective decision.
[Registration proposal](2026-12-09-prospective-registration-proposal.md).

## 6. Contrarian Evaluation & Parked Research

**Contrarian question: Why continue a volatility overlay that underperformed
SPY on the synthetic fixture, lags in rising markets, and holds ~50 percentage
points less equity exposure than a monthly 75/25 mix?**

Honest argument against continuing: scaling out of SPY whenever recent return
variance rises above its historical median incurs extra turnover, short-term
realized tax drag, and foregone equity compounding during volatile recoveries;
on Case (h), the overlay even had a slightly worse drawdown (`-0.67%` vs.
`-0.09%`) alongside lower pre-sale and settled wealth. Resolution: leave
prospective scoring stopped until the owner explicitly reviews the registration
proposal; if authorized, run **one bounded prospective evaluation through
2027-09-30** (`2028-06-30` settlement cutoff) on verified Option A-B5 data, and
retain any exposure mismatch, failed check, or underperformance plainly before
closing or continuing. [Raw results](_b5_volatility_overlay_results.json).

### Parked Direction: Treasury-bill rate proxy

Both Treasury-bill proxy constructions using the DTB3 short-term bill yield,
with and without the separate 5-basis-point transfer assumption, remain
deferred and unrun. A new decision and verified dated source coverage would
be needed to activate those cases.
[Proxy proposal](2026-12-03-b5-volatility-overlay-amendment.md).
