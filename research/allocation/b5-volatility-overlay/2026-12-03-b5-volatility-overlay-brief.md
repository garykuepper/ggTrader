# Proposed brief: B5 volatility overlay

**Draft registration, amended 2026-12-09. No prospective scoring window is registered yet.**
The owner approved the offline SPY/BIL build under Option A-B5 (`Massive` daily market-data
vendor plus `State Street` issuer supplements). The December 9 acceptance covers v26 accounting
on offline fixtures. Verified source coverage and separate approvals for live capture, collector
deployment and prospective registration remain pending. A historical diagnostic requires separate
evidence and a dated brief.
[B5DataSpec v1](../../audits/b5-c8-programme/2026-12-03-prospective-capture-contract.md#b5-spy-and-bil-source-contract),
[Source decision](../../audits/b5-c8-programme/2026-12-09-b5-spy-bil-source-decision.md),
[Fixture accounting acceptance](../../audits/b5-c8-accounting/evidence/2026-12-09-b5-task-5-acceptance-v2.md)
(superseded 2026-12-03 hand cases retained under `evidence/` for history; current v26 checkpoints live in [2026-12-09-b5-v26-hand-cases.md](../../audits/b5-c8-accounting/evidence/2026-12-09-b5-v26-hand-cases.md)).

## 0. Offline Case (h) dates and shared modeling parameters

The dates in this section identify the invented fixture. The prospective start remains open.
[Prospective registration proposal](2026-12-09-prospective-registration-proposal.md)

- eval_start: 2027-07-29
- eval_end: 2027-09-30
- max_leverage: 1.0
- benchmark: SPY buy-and-hold and monthly 75% SPY / 25% BIL, with identical dates and costs across the three arms
- costs: 5 bps per side fees plus 5 bps per side slippage
- family_size: 5
- seed: none
## 1. Question and arms

**Question.** Does daily capped inverse-variance sizing of SPY with the balance in the BIL
Treasury-bill ETF reduce losses enough to justify any sacrifice in after-tax growth against SPY
and a fixed 75% SPY / 25% BIL mix? Start with illustrative wealth of $100,000 in fresh cash and
no seeded lots. Use the same start, end, funding, taxes and transaction assumptions in all arms,
with maximum gross exposure 1.0 and no margin or shorting.

**Rule and warm-up.** On each trading day, use 21 consecutive split- and distribution-aware
SPY close-to-close total returns. Calculate sample variance with `ddof=1` and annualize by
252. Divide the expanding median of available variance estimates, including today's and with
at least 252 valid estimates, by today's estimate. Cap the result at 1. Zero or missing
variance blocks the decision. Before registration, freeze the 273 consecutive SPY closes
ending at the last session whose 20:30 Eastern cutoff precedes registration. Verify closes
and action evidence available before registration. Pin the NYSE calendar, first and last dates,
data SHA-256 and ledger head. From registration forward, each scored session must satisfy
`scheduled close <= verified release <= decision cutoff` using the actual exchange close,
including early closes. Append later estimates as of their applicable cutoffs and retain the
previous decisions. [Synthetic signal checks](evidence/2026-12-03-b5-signal-hand-cases.md)

**Five-construction family ledger.** The benchmark arms do not count as candidate rules.

| Construction | Disposition |
|---|---|
| Historical inverse variance | Retained historical construction |
| Historical inverse volatility | Retained exploratory construction |
| B5 inverse variance with SPY and BIL | Selected for offline completion under Option A-B5 |
| B5 inverse variance with ALFRED/DTB3 cash proxy | Deferred and unrun |
| B5 inverse variance with ALFRED/DTB3 cash proxy and 5 bps transfer friction | Deferred and unrun |

The [dated rate-proxy proposal](2026-12-03-b5-volatility-overlay-amendment.md) preserves
the proposed accrual and friction rules for the two deferred constructions. Reconcile the
family ledger before registration and amend the brief before adding a rule or sensitivity.

**Comparators and exposure.** The fixed mix enters at the first open and rebalances from each
month's last trading close at the next regular open. The 75% starting target rounds between
the 72% and 77% mean exposures from the historical explorations. Report each arm's mean
daily SPY exposure as its close SPY market value divided by total account value, including
cash. Report overlay minus fixed mix in percentage points. An absolute difference above
5 percentage points makes the comparison descriptive. Keep the target fixed throughout
scoring. SPY buy-and-hold enters on the same first open and keeps receipts in cash,
apart from sales needed for modeled tax. Uninvested cash earns zero across the arms.

**Execution.** Use 20:30 `America/New_York` on the prior session for SPY returns and raw
closing references. If required prior-close evidence arrives late, use the same prior
session's reference at the precommitted 09:00 Eastern fallback on the next session.
`open_decision_at = 09:00 ET` freezes whole-share ceilings and funding sales, with
entitlement, split, receipt and classification evidence available by then. Express every
affected lot and raw reference in post-split units before rounding. Fractional lot
entitlements and cash-in-lieu stop the session. `close_decision_at = 20:30 ET` on the execution
session verifies the raw 09:30 open for the frozen trades and the raw close for marks.
Process receipts and classifications observed after the morning cutoff after the opening
fills. Carry newly unpaid tax to the next regular open.

Set investable equity to `0.995 × max(0, gross marked equity − unpaid_tax)` and reserve
to `0.005 × max(0, gross marked equity − unpaid_tax)`. Include receivables in gross marked
equity and wait for receipt evidence before spending them. Freeze target reductions first. If prior-close
projected proceeds and spendable cash cannot cover tax plus reserve, freeze additional
whole-share sales of BIL, then SPY. Stop when even selling the portfolio would leave the
amount uncovered. At the open, if frozen proceeds and cash cannot cover tax, stop before
committing any trade. If they cover tax but fall short of tax plus reserve, pay tax and
cancel all buys. Otherwise pay tax and buy SPY then BIL up to the frozen ceilings and
cash above the reserve. A ticker sold at the open is ineligible for an opening buy, and
unfilled shares are canceled. The offline comparison uses eligible sale proceeds for this
sequence. Validate that the applicable cash-account settlement and order model permits
it before registration. [Precommitted v26 checks](../../audits/b5-c8-accounting/evidence/2026-12-09-b5-v26-hand-cases.md)

**Costs and distributions.** Apply 5 basis points per side in fees and 5 in slippage
to actual trades, including tax funding and terminal sales. Raw notional `N` costs a buyer
`N × (1 + 0.0005)^2` and yields a seller `N × (1 - 0.0005)^2`. Use unadjusted prices
and apply dated splits and distributions once. Use the separate point-in-time total-return
series for the signal. Shares held immediately before ex-date trading earn a gross
receivable. Exact observed receipt and issuer tax evidence govern cash and classification.
BIL prices and distributions embody Treasury-bill returns and fund expenses. Verify dated
State Street classification for both funds and stop on unmodeled components or missing
required evidence. Pre-register the correction protocol.

**Tax and terminal settlement.** Use illustrative federal-only rates of 37% for ordinary
income and short-term gains and 20% for qualified dividends and long-term gains, with
0% state tax and 0% net investment income tax. Sell highest-basis lots first, breaking
ties by earliest acquisition and stable lot ID. Long-term requires more than one year.
Use same-symbol 30-day wash handling with basis and holding-period adjustments.
Assess December 31 before the closing mark, retaining lots and any provisional wash
windows. Fund unpaid tax at the next open. A funding sale belongs to the year it executes,
including any loss or wash. Morning classifications revise the assessment before that
opening payment. Later classifications and wash adjustments can create a balance for
the next open. Accept the settlement convention, including capital loss carryovers, before
registration. Freeze the evaluation-end after-tax mark before selling at the raw close.
Continue settlement through June 30, 2028, 23:59:59 Eastern, clearing earned receivables,
classification revisions, washes and tax. Report the evaluation-end `scoring_mark` and
`settled_terminal_cash` separately.

**Output and dates.** Before prospective scoring, pin `eval_start`, `eval_end`, registration timestamp and timezone, eligibility rules and verified source hashes. Begin scoring on the first regular-session open whose preceding decision cutoff is strictly after both owner-approved registration and verified ledger initialization. Report actual start and end and use identical scoring sessions in all arms. The owner will review drawdown and after-tax return together without a numerical pass bar. Save provenance-bearing raw JSON beside the report. Report annualized return, risk-adjusted return, maximum drawdown, terminal wealth, turnover, tax, costs, exposure mismatch, failed checks and halts for all arms, on identical dates. The owner chose 2027-09-30 as the proposed forward end for both studies. Registration must still fix the end and timestamp separately, and the start must be prospective with any extension requiring a separate decision. If incomplete or underpowered, report inconclusive.

## 7. Owner trade-off and blockers

A defensive allocation may soften losses while giving up some growth in rising markets, and daily repositioning can add costs and taxable gains. No saved result demonstrates how large the trade-off is after tax or against a fair fixed mix. On 2026-12-03 the owner chose to assess the drawdown and after-tax return trade-off without a numerical pass bar, for both B5 and the allocation comparison. The owner chose 2027-09-30 as the proposed forward end for both studies; materially consequential assumptions and separate registration approval remain open.

Verify the frozen SPY warm-up, raw SPY/BIL prices, action coverage and the timing of exact
revisions. Validate the opening sequence and v26 accounting on authorized captures, including
BIL tax-character boundaries. Complete the remaining registration gates in the
[approved completion design](../../../docs/superpowers/specs/2026-12-09-b5-completion-design.md)
before requesting separate, timestamped registration. Decline registration if verified
coverage cannot support the proposed end.
