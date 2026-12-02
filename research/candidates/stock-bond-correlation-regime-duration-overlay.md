# B8. Stock–bond correlation-regime duration overlay

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b8-stockbond-correlation-regime-duration-overlay).

## Details

- Mechanism: Move the defensive allocation from longer-duration bonds to Treasury bills when stocks and Treasuries move together, as in 2022.
  - When stocks and Treasuries clearly move in opposite directions, allow bonds with duration, or sensitivity to interest-rate changes, to cushion the portfolio.
- Sources: Steve Laipply and Ananth Madhavan, "Can Bonds Still Diversify Multi-Asset Portfolios? Income versus Duration in Distinct Correlation Regimes," Journal of Portfolio Management 52(5), 77–95 (2026), verified (DOI 10.3905/jpm.2026.1.813).
  - McMillan (2026) studies stock–bond correlation in the G7.
  - Neither source tests the exact switching rule.
- Why it's plausible: Long bonds can offset losses from shocks to growth. They do not hedge inflation or interest-rate shocks.
- Data requirements: Free. Use SPY, IEF or TLT, and SHY or BIL.
- How it differs from what's already been tried: The rule uses correlation. It does not use the yield-curve slope from the closed A5 study or the parked hidden Markov model (HMM).
  - The rule applies only after a duration sleeve exists, as proposed in A10 or A11 or in the verdict snapshot at Tier 1 #1.
- Evidence status: Peer-reviewed.
- Rule correspondence: Close adaptation.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged.

## Candidate audit 2026-12-02

- Type: overlay
- Priority: medium
- Disposition: needs investigation
- Next action: Document historical fund coverage and define a fixed correlation rule against the selected future 80/20 parity book.

**Priority rationale.** Could manage the Treasury component of the selected future parity book, but evidence for this correlation switch is absent and no shadow start is authorized.

**1. Purpose (fact):** Shift a defensive sleeve from IEF/TLT into bills when stock and Treasury returns move together; permit duration when their relationship is sufficiently negative. Relevant to A10/A11 and distinct from A5 yield-curve slope. [B8 detail](../candidates/stock-bond-correlation-regime-duration-overlay.md#details).

**2. Evidence (recorded claim):** Laipply/Madhavan and McMillan study stock–bond correlation; neither tests this switch. A related 252-day trailing trend rule moved TLT into BIL and differs from correlation switching. The A10 month-end duration study also differs: its walk-forward run halted in folds 8–12 and winner stability was 5/17; the 1 bp 80/20 overlay had worse drawdown than SPY (−24.9% vs −24.5%) and 14.6% vs 14.7% annualized return over 2021-01-31–2026-04-30, before tax. Its WFO OOS period is reported only to the month, 2022-01–2026-04: at 5 bp it returned 3.1% annualized vs SPY 13.2%, Sharpe 0.61 vs 0.79, and drawdown −7.4% vs −22.1%; taxes are not stated. The halt, failed winner-stability check and failed overlay drawdown check constrain interpretation. [A10 report §2](../allocation/month-end-treasury/2026-09-24-month-end-treasury-sleeve-nogo.md), [cross-asset report §2](../allocation/cross-asset-sleeve/2026-09-28-cross-asset-sleeve.md). [B8 detail](../candidates/stock-bond-correlation-regime-duration-overlay.md#details).

**3. Change (inference):** The static 80/20 shadow-only book includes TLT/GLD/PDBC; the owner selected it for future parity, but the governing rule and clock remain unresolved and no start is authorized. This establishes a relevant proposed duration sleeve, not validation of B8. [Verdict roster §1](../RESEARCH_SNAPSHOT.md), [cross-asset report](../allocation/cross-asset-sleeve/2026-09-28-cross-asset-sleeve.md).

**4. Feasibility (unknown):** SPY, IEF/TLT, SHY/BIL histories are described as free; verify inception/closures, fund distributions, decision-time data and replacement assumptions. Include cash yield, spreads, turnover, taxes and same-date SPY and unswitched-sleeve return and drawdown; compare after tax. Dead-stock constituent selection is not the hypothesis, but fund survival matters.

**5. Windows (unknown):** Source samples and prior local allocation windows need paper and ledger review. The 2022 episode mentioned in the card is used illustrative information, not untouched confirmation.

**6. Open:** Define lookback, correlation thresholds, hysteresis, signals and next tradable price; first establish source data adequacy and the selected book’s unresolved parity rules.
