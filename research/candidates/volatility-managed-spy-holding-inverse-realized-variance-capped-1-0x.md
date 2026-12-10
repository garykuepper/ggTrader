# B5. Volatility-managed SPY holding (inverse realized variance, capped 1.0x)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b5-volatility-managed-spy-holding-inverse-realized-variance-capped-10x).

## Details

- Mechanism: Set the SPY weight to min(1, c / σ²). Here σ² is realized variance, a measure of how widely prior returns varied over the last 21–63 days. Set c in advance and hold the remainder in Treasury bills.
  - The rule sizes the core index holding. It does not control entry.
- Sources: Alan Moreira and Tyler Muir, "Volatility-Managed Portfolios," Journal of Finance 72(4), 1611–1644 (2017), verified.
- Counter-evidence (verified): Cederburg, O'Doherty, Wang and Yan, "On the Performance of Volatility-Managed Portfolios," JFE 138(1), 95–117 (2020).
  - Result as recorded: across 103
    strategies, real-time versions "generally earn lower certainty equivalent
    returns and Sharpe ratios" than unmanaged portfolios. The market factor is
    the exception that tends to survive (Barroso & Detzel, as summarized by
    DeMiguel et al.).
  - Terms: Sharpe is return relative to volatility.
- Two reports proposed the rule. Their proposals are combined in this entry.
- Why it's plausible: High-volatility periods tend to persist. Expected returns do not rise in proportion, so risk-adjusted returns are lowest just after volatility spikes.
- Data requirements: Free. SPY is the only input.
- How it differs from what's already been tried: The VIX level gate for entry was rejected. Exposure sizing based on volatility was the part that worked.
  - The rule sizes the SPY core holding, now the benchmark.
  - The 1.0x cap removes the part of the paper's rule that can increase exposure above the unleveraged holding.
- Evidence status: Peer-reviewed, with mixed evidence.
- Rule correspondence: Close adaptation with a cap.
- Implementation class: Retail.
- Validation stage: Literature only.
- Result as recorded: Sanity check, with c set to the expanding
  median of past variance (no lookahead): Sharpe 1.02 vs 0.91 and MaxDD
  -10.1% vs -24.5% within the shorter requested bounds, with actual scoring dates unknown, at the cost of CAGR (10.2% vs 15.1%).
  The long window moved the same way.
- Terms: MaxDD is maximum drawdown, the largest peak-to-trough loss. CAGR is compound annual growth rate. The expanding median uses past variance observations as they accumulate. Lookahead is the use of information that was unavailable on the decision date. See the [batch table](../WEB_RESEARCH_CANDIDATES.md#2026-09-23-batch--treasury-calendar-flows-spy-sizing-overlays-crypto-exposure-control) for the two windows.
- The check bears directly on the owner's open decision about how much to hold in SPY.
- Additional sources (batch 2026-09-28): Two reports proposed the rule again.
  - Harvey, Hoyle, Korgaonkar, Rattray, Sargaison and Van Hemert, "The Impact of Volatility Targeting," Journal of Portfolio Management 45(1), 14–33 (2018).
  - Result as recorded: verified: Sharpe gains "only for 'risk assets', such as
    equity and credit," while tail reduction holds across all asset classes.
  - Terms: Tail reduction means a reduction in extreme outcomes.
  - Alankar, Maymin, Maymin, Scholes and Zhang, arXiv 2603.03213 (2026), verified. The report quoted the paper selectively.
  - Result as recorded: Vol-managed SPX
    Sharpe is 0.407 vs 0.335 over 2000–Jan 2026, "most of it in the 2000-2004
    dot-com decline." From 2003 onward the gain compresses to 0.017 (0.488
    vs 0.471). That fits the Cederburg result.
  - Expect the capped version to reduce drawdown. Do not count on improved Sharpe.

## Original status

Status: untriaged; shortlist.

## Candidate audit 2026-12-03

- Type: overlay
- Priority: high
- Disposition: blocked
- Next action: Verify the 273-close SPY calibration inputs, dated SPY/BIL prices and actions, and the bill proxy release manifest before accepting execution and accounting and seeking separate registration.

The 2026-12-02 audit classified this candidate as **needs investigation**, with the next action to recover and pin the original SPY rows and adjustment basis, then specify same-date bill/cash and SPY return, fill, cost and tax assumptions before proposing any fresh evaluation. The machine-readable record above reflects the later 2026-12-03 blocked disposition.

**Priority rationale.** Directly relevant to core exposure, easy inputs and measured drawdown trade-off; prior evidence is exploratory and omitted taxes and cash yield.

**1. Purpose (fact):** Limit SPY allocation to min(1, c/realized variance), holding the rest in bills; relates to B6/B12 and leverage-sleeve variant B13. [B5 detail, Mechanism](../candidates/volatility-managed-spy-holding-inverse-realized-variance-capped-1-0x.md#details).

**2. Evidence (fact):** Local non-walk-forward check used lagged 21-day variance, expanding median calibration, zero-yield cash and a cost of 1 bp per unit of absolute daily change in SPY exposure. For 2021-02-01 through 2026-04-30, annualized return was 10.2% vs SPY 15.1% (4.9 percentage points lower), Sharpe 1.02 vs 0.91, and maximum drawdown −10.1% vs −24.5%. For 2011-03-01 through 2026-04-30 annualized return was 9.3% vs 13.8% (4.5 points lower), Sharpe 0.94 vs 0.84, drawdown −13.8% vs −33.7%. The inverse-volatility exploratory variant returned 12.1% vs SPY 15.1% annualized over 2021-02-01–2026-04-30 and 11.0% vs 13.8% over 2011-03-01–2026-04-30. These are not after-tax results; cash yield and taxes are omitted, and the database Yahoo close price-adjustment basis and point-in-time data provenance are unverified. No gate or halt is stated; do not imply checks passed. [Output](../allocation/artifacts-2026-09-23-web-batch/sanity_checks_output.txt), [script, stats and vol-managed calculation](../allocation/artifacts-2026-09-23-web-batch/sanity_checks.py).

**3. Change (inference):** Better risk-adjusted results in this check suggest further inquiry, not proof of a superior taxable outcome. Cederburg counter-evidence and paper results are summarized in [B5 detail](../candidates/volatility-managed-spy-holding-inverse-realized-variance-capped-1-0x.md#details); verify papers directly.

**4. Feasibility (fact/unknown):** Script uses Yahoo database SPY closes and an explicit one-day lag; the adjustment basis of those closes is unverified. Calibration starts only after 252 observed 21-day variance values. Actual executable rebalance timing, distributions, historical bill yields, bid/ask and taxable turnover treatment are not proven. SPY continuity limits stock-selection dead-stock concerns; check ETF data and any replacement fund histories. Evaluate after costs and taxes against SPY on identical dates.

**5. Windows (fact/unknown):** Both listed windows are already read and overlap. The script requires 252 21-day variance values for its expanding median; their exact initialization dates and original papers' samples require data provenance and paper review. Later unseen observations and genuinely unused history must be identified before a held-out design.

**6. Open:** Set cash instrument, lookback, calibration, rebalance, trading frictions and tax lots in advance; document bill yield and identify fresh data. This recommendation does not queue a run.

### Follow-up 2026-12-02

The documentary follow-up retains **needs investigation**. The saved script/output confirm the
reported trade-off only on requested bounds: inverse-variance CAGR was 10.2% vs SPY 15.1%, with
max drawdown −10.1% vs −24.5%, on 2021-02-01–2026-04-30; 9.3% vs 13.8% and −13.8% vs −33.7% on
2011-03-01–2026-04-30. Both figures are pretax with zero cash yield and a 1 bp exposure-change
cost proxy. Actual scoring endpoints after warm-up, exact matched return dates, stored close
adjustment basis, and first usable calibration date cannot be recovered because the database
rows and raw JSON were not saved. A prior-close signal still needs a specified executable fill.
These windows are spent. Before proposing a test, pin source rows and split/distribution treatment,
dated bill/cash return availability, costs, fill timing, and taxable lot/distribution assumptions.
No test is queued. See the [investigation](../audits/b5-c8-triage/2026-12-02-b5-c8-investigation.md)
and [B5 evidence](../audits/b5-c8-triage/2026-12-02-b5-evidence.md).

### Clarification 2026-12-02

The dates printed by the exploratory output are requested evaluation bounds, not verified scoring
dates: the source rows were not saved, the calibration warm-up's exact end is unknown, and the SPY
benchmark does not share the overlay's warm-up mask. The 2026-12-02 candidate audit preserved those
printed bounds but did not establish a pinned same-date comparison. The reported return and
drawdown figures remain an exploratory pretax, zero-cash-yield trade-off; they do not show that B5
beat SPY after costs and taxes.

### Follow-up 2026-12-03

Triage is **blocked** for registration and scoring. The [evidence](../allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay.md) and [proposed brief](../allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-brief.md) retain the spent windows, unknown original rows and actual dates, and both considered variants. The proposed 75% SPY / 25% BIL comparator uses past exploratory exposure, but is not approved or proven exposure matched. At that point data availability, accounting acceptance and owner decisions remained unresolved. The proposed protocol below records the later owner choices. No test is queued.

### Proposed protocol 2026-12-03

The proposed daily capped inverse-variance rule compares separately with 75% SPY / 25% BIL and 75% SPY / 25% synthetic Treasury-bill accrual. The draft specifies calibration, next-open execution, costs, exposure reporting and a proxy transfer-cost sensitivity. The owner chose to review drawdown and after-tax return without a numerical pass bar, with 2027-09-30 as the proposed forward end. The separate registration still requires verified source coverage, accepted opening execution and accounting, and approved prospective dates. [Proposed brief](../allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-brief.md).

### Follow-up 2026-12-09 (offline build complete, prospective approval pending)

The offline Option A-B5 build (`Massive` Stocks Basic + `State Street` `SPY`/`BIL` supplements; synthetic `DTB3` Treasury-bill proxy explicitly deferred) completed `v26` journal acceptance (`research/audits/b5-c8-accounting/evidence/2026-12-09-b5-task-5-acceptance-v2.md`) and three-arm Case (h) reconciliation (`--eval-start 2027-07-29 --eval-end 2027-09-30`, settled `2028-01-10`). On that constructed offline path with precommitted weights, B5 finished `$147.17721870` below SPY at `scoring_mark` and `$84.641081735` below SPY in `settled_terminal_cash`, with `descriptive_only = true` (`-49.83 pp` mean SPY exposure gap vs. monthly 75/25). Authenticated Option A-B5 capture, opening-cash selection (`$100,000` brief vs. `$1,000` replay constant), verification of a Massive two-year 273-close `SPY` calibration prefix, and timestamped registration (`2027-09-30` scoring end, `2028-06-30` terminal cutoff) await explicit owner approval; no live or scored run has started.
[Fixture report](../allocation/b5-volatility-overlay/2026-12-09-b5-volatility-overlay.md), [Prospective proposal](../allocation/b5-volatility-overlay/2026-12-09-prospective-registration-proposal.md).
