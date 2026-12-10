# B5 SPY and BIL prospective registration proposal

**Draft timestamp** — 2026-12-09T20:02:28-08:00 (America/Los_Angeles)

**State** — Proposal awaiting approvals. The study has no registered start or score.

**Decision** — Compare a daily volatility-sized SPY holding with its balance in
BIL against monthly 75/25 SPY/BIL and SPY buy-and-hold. Assess after-tax growth
and drawdown, the largest fall from a prior peak, without a numerical pass bar.

**Option A-B5** (the $0/month `SPY`/`BIL` feed plan using `Massive`, the daily
market-data vendor on its Stocks Basic tier, and `State Street`, the fund
issuer publishing daily/tax distribution supplements for both funds) has an
owner-approved offline build. Authenticated capture, collector deployment and
registration each require separate authorization.
[Source decision](../../audits/b5-c8-programme/2026-12-09-b5-spy-bil-source-decision.md).

## Dates and decision cutoffs

| Milestone | Proposed rule |
| --- | --- |
| First scored session, `--eval-start` | The first eligible NYSE (New York Stock Exchange) open whose preceding decision cutoff is strictly after both the owner-approved timestamped registration and verified initialization of the authorized SPY/BIL ledger. Record the exact UTC approval, initialization and registration timestamps, the usable preceding cutoff and the first session date before the first open. |
| Last scored session, `--eval-end` | **2027-09-30**, inclusive, with the same scoring sessions in every arm. Preserve the pre-sale mark and provisional flag. Simulate final sales at the verified raw close once close semantics and the execution convention have been validated. |
| Terminal accounting cutoff | **2028-06-30 at 23:59:59 America/New_York**. Continue earned receipts, tax classifications, wash adjustments and payments through the cutoff. Publish settled cash only after reconciliation. Report unresolved results as provisional or inconclusive. A later cutoff requires an explicit amendment. |

If no valid start precedes the scoring end, leave the study unscored pending
a new dated decision. Reaching an open before **2027-09-30** requires verifying
a historical 273-close `SPY` calibration prefix from `Massive`'s two-year
history; collecting 273 closes solely from live daily runs would push the first
scored open to roughly **2028-01-07**, after the proposed `2027-09-30` end.
Later settlement provides no extra return observations and leaves earlier
orders and the scoring mark intact.
[Proposed brief](2026-12-03-b5-volatility-overlay-brief.md).

- **Prior close** — Use the scheduled exchange close and evidence available
  by **20:30 Eastern** for the return and raw sizing price of that session.
  If the prior price evidence is late, allow the same preceding session's
  close at the **09:00 Eastern** fallback on the next session. Score exchange
  early closes using their actual scheduled time. Every scored close must
  satisfy `scheduled close <= release <= applicable price cutoff`.
- **Opening decision** — At `open_decision_at = 09:00 Eastern`, freeze
  whole-share order ceilings and tax-funding sales for the 09:30 open.
  Use the previous close in current share units and entitlement, split,
  receipt and classification evidence available by 09:00.
- **Closing decision and price verification** — Keep
  `close_decision_at = 20:30 Eastern` on each scored session for evening
  evidence. Verify that session's raw 09:30 open for frozen fills and raw
  close for marks. Set `price_decision_at` separately for the next-session
  09:00 fallback when verified prices missed 20:30. The later price cutoff
  admits only price evidence. Evening actions remain bounded by 20:30, and
  morning actions and frozen share counts keep their 09:00 boundary. Post
  after-open receipts and classifications after opening fills and carry new
  unpaid tax to the next regular open. Use `America/New_York` for all cutoffs.
  [B5DataSpec v1](../../audits/b5-c8-programme/2026-12-03-prospective-capture-contract.md#b5-spy-and-bil-source-contract).

## Arms, costs and tax rules

Use identical fresh cash, with no inherited lots, for three unlevered arms.
The brief proposes $100,000 of illustrative cash per arm. The replay driver
defaults `--opening-wealth` to $1,000 and allows configuring any positive amount
per run, recording the chosen amount in provenance and summary metrics. The final
registration must specify the opening amount (`$100,000` vs `$1,000`) and pass
it explicitly to `--opening-wealth`. Cap exposure at 1.0x
with no borrowing or short selling.

| Arm | Sizing |
| --- | --- |
| B5 overlay | Divide the expanding median of available 21-session SPY return variances by the latest estimate, cap SPY at 100% and target the remainder to BIL. Variance measures how spread out returns are. Require at least 252 estimates and positive current variance. |
| Monthly 75/25 SPY/BIL | Enter at the first open and reset the fixed split using each month's last close for the next open. |
| SPY buy-and-hold | Enter at the same first open. Keep receipts in zero-yield cash except for sale-funded tax payments if needed. |

Before registration, freeze a verified **273-close SPY calibration prefix**,
the dated opening price history used to initialize the rule. Pin the NYSE
calendar including early closes, first and last dates, split- and
distribution-aware returns, SHA-256 of the inputs and the capture ledger head.
Use the last session whose 20:30 cutoff precedes registration as the anchor
and verify the entire prefix was available before registration. For scoring,
retain the exact evidence available at each decision, including fallback
timing, and preserve later corrections separately.

Charge **5 basis points in fees and 5 in slippage per side** on every executed
fill, funding sale and terminal sale. A basis point is 0.01 percentage points,
and slippage is the modeled difference from the reference price. On raw
notional `N`, buys cost `N × (1 + 0.0005)^2` and sales return
`N × (1 - 0.0005)^2`. Use v26 with `cost_required=True`,
`dynamic_actions=True`, and same-symbol wash matching. A wash defers a loss
when the same security is bought within the modeled 30-day window. Pin
`st_rate = 0.37` for short-term gains and ordinary income, and
`lt_rate = 0.20` for long-term gains and qualified dividends. These are
illustrative federal rates with zero modeled state or net investment income
tax. Sell the highest purchase cost per share first, breaking ties by earliest
acquisition and stable lot ID. [Accounting acceptance](../../audits/b5-c8-accounting/evidence/2026-12-09-b5-task-5-acceptance-v2.md).

## Frozen orders, netting and opening gaps

1. At the 09:00 decision, target whole shares with 99.5% of marked wealth
   after unpaid tax and reserve the other 0.5%. A receivable is earned but
   uncollected cash. It counts in value and becomes spendable only when
   receipt is evidenced. Adjust previous prices and holdings for verified
   splits before calculating share ceilings.
2. Freeze target reduction sales first. If projected cash and proceeds
   fall short of unpaid tax plus reserve at prior-close prices, freeze
   additional whole-share sales of BIL, then SPY. Stop before trading if
   selling the available holdings could not cover that amount.
3. At the 09:30 open, use verified raw opening prices for the frozen
   sales. If actual proceeds plus spendable cash fall short of tax, stop
   without changing the book. If cash covers tax but falls short of tax
   plus reserve, settle tax and cancel all buys at that open. With both
   covered, settle tax and buy SPY, then BIL, within both the frozen share
   ceilings and cash above the reserve.
4. Net each opening transition by excluding tickers sold in any opening
   sale from opening buys. Cancel all unfilled quantities. The model uses
   eligible same-open sale proceeds. Confirm that the cash-account
   settlement and modeled execution rules support that assumption before
   registration. [Opening hand case](../../audits/b5-c8-accounting/evidence/2026-12-09-b5-v26-hand-cases.md#e-frozen-funding-sale-cash-reserve-and-opening-gaps).

Assess tax on December 31 before marking that day's close. A later wash or
issuer classification can revise the assessment. Pay unpaid balances from cash
and any pre-frozen funding sales at the next eligible open. Earlier after-tax
marks and the pre-sale `scoring_mark` retain their known tax at the time they
were recorded. Final sales, receipts and taxes determine `settled_terminal_cash`.
[Proposed brief](2026-12-03-b5-volatility-overlay-brief.md).

## Data and journal pins required before activation

- Freeze B5DataSpec v1 with its Git revision and SHA-256, a fingerprint
  of the saved bytes. Record provider tier, permitted retention, endpoint
  settings, the calendar and the tested delivery times. Massive Basic's
  rolling two-year window supplies `adjusted=false` opens and closes, plus
  dividends and splits. Verify both funds' regular-session prices and
  split-effective dates against independent evidence.
- Reconcile State Street distributions, payable dates and dated Investment
  Company Institute (ICI) tax revisions for SPY and BIL. Preserve separate
  timestamps for entitlement, observed receipt and tax character. Require
  explicit coverage for each fund and stream, including intervals with no
  events. Reject missing actions, fractional split results, cash in lieu of
  fractional shares, and unmodeled nondividend or capital-gain distributions.
- Retain allowed raw bytes and their SHA-256, the source and revision
  identity, complete observation time and available publication time.
  Pin the capture manifest and each accepted ledger prefix with its
  record count and final record SHA-256. Use the verified SPY/BIL resolver
  and adapter with the morning, evening and price cutoffs fixed separately.
  Record late revisions without substituting them into past sizing.
- Retain the reviewed code, canonical opening and manifest hashes for all
  arms. The durable caller keeps the confirmed head and exact pending
  command and request ID separately from the journal so a retry preserves
  the outcome. Pin the settlement heads and verify reopening. Archive
  the registration, exact dates and raw results beside the report.
  [Accounting and fixture pins](../../audits/b5-c8-accounting/evidence/2026-12-09-b5-task-5-acceptance-v2.md).

Report both wealth values, annualized return, Sharpe ratio (average daily
return relative to variability), drawdown, trade volume relative to starting
wealth, costs, taxes and average SPY share of account value. An absolute mean
SPY exposure difference above five percentage points makes the overlay versus
monthly comparison descriptive. Retain underperformance against SPY, failed
checks and halts with dates and magnitudes. A short or calm window can leave
the allocation trade-off inconclusive. The DTB3 bill-rate proxy and its
transfer-cost variant stay deferred and unrun.
[Fixture report](2026-12-09-b5-volatility-overlay.md),
[Raw Case (h) JSON](_b5_volatility_overlay_results.json).

## Decisions requiring explicit owner approval

1. Authorize the authenticated Option A-B5 pilot and its retention terms before
   any live API capture. Verify timing, source coverage and reconciliation,
   including BIL and the frozen SPY prefix.
2. Authorize collector deployment and durable capture separately, with the
   exact schedule, storage and retention through settlement.
3. Separately approve the final prospective registration, exact dates, model
   assumptions and opening amount after the forward readiness checks and
   independent reviews. Freeze the timestamped registration in Git before
   the first eligible sizing decision. Start scoring only after all
   registration and initialization gates are recorded.
4. Authorize any paid alternative separately if Option A-B5 cannot meet its
   evidence requirements. The proposal budgets $0/month.

The production paper trader and its cron stay stopped. This proposal covers
research capture and scoring and sends no orders to Alpaca paper or live.
