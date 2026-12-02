# B6. VIX/VIX3M term-structure sizing of the index holding

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b6-vixvix3m-term-structure-sizing-of-the-index-holding).

## Details

- Mechanism: Reduce the SPY weight on VIX curve inversion, with VIX divided by VIX3M above about 0.95. Restore the weight quickly when the curve normalizes.
  - Terms: The curve compares expected market volatility across horizons. Inversion means near-term volatility is high relative to longer-term volatility.
  - Do not use the rule as an exit or short signal, per the report's evidence.
  - Result as recorded: backwardation has
    predicted *positive* subsequent S&P returns (a contrarian result, per
    Macrosynergy's 2018 summary).
  - Terms: Backwardation is the inverted curve.
- Sources: David P. Simon and Jim Campasano, "The VIX Futures Basis: Evidence and Trading Strategies," Journal of Derivatives 21(3), 54–69 (2014).
- Result as recorded: verified. It supports the basis as a VIX-futures risk premium, not
  SPY timing.
- Terms: The futures basis is the gap between the futures price and the index.
- Six Figure Investing supplies the practitioner thresholds.
- Why it's plausible: Curve inversion marks forced deleveraging, when market participants have to reduce leveraged positions.
- Data requirements: Free daily ^VIX and ^VIX3M. VXV history starts in 2007-12.
- How it differs from what's already been tried: The rule adjusts position size based on the shape of the VIX curve. The rejected gate blocked entry based on the VIX level.
  - The rule remains close to that rejected family.
  - The direction of the published evidence argues against cutting risk when the curve inverts.
- Evidence status: Peer-reviewed mechanism. Practitioner rule.
- Rule correspondence: Mechanism only.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; low; B5 covers the same need with better evidence.

## Candidate audit 2026-12-02

- Type: overlay
- Priority: low
- Disposition: needs investigation
- Next action: Check free historical VIX3M publication timing and examine whether a distinct risk hypothesis remains after B5.

**Priority rationale.** Overlaps B5, and the recorded contrary evidence associates inversion with subsequent positive equity returns.

**1. Purpose (fact):** Reduce SPY size when VIX/VIX3M is high, then restore it; relates to B5 and B12. [B6 detail, Mechanism](../candidates/vix-vix3m-term-structure-sizing-of-the-index-holding.md#details).

**2. Evidence (recorded claim):** Simon and Campasano address the futures basis, not SPY timing; a practitioner summary reports positive subsequent S&P returns after inversion. The earlier rejected VIX-level entry gate differs from this proposed term-structure sizing rule; B12 is a credit scaler, also distinct. [B6 detail](../candidates/vix-vix3m-term-structure-sizing-of-the-index-holding.md#details), [B12 detail](../candidates/credit-financial-conditions-exposure-scaler-anfci-or-hy-oas.md#details). Card gives no local test of B6. [B6 detail](../candidates/vix-vix3m-term-structure-sizing-of-the-index-holding.md#details).

**3. Change (inference):** This counter-evidence and overlap make risk sizing, rather than a directional exit, the only plausible question currently stated; neither revises a prior verdict.

**4. Feasibility (unknown):** Card says free daily VIX/VIX3M, with VXV from 2007-12; verify actual history, calculation/release time, identifier changes and executable next-session prices. Define costs, taxes, cash return and matched SPY return/drawdown; SPY fund continuity rather than stock membership is relevant.

**5. Windows (unknown):** Paper sample and related local tests' dates require source and ledger review. Identify unused observations and distinguish reused exploration.

**6. Open:** Threshold, trim size, timing and restoration are unspecified; check coverage and decide whether this adds a distinct question beyond B5 before a test design.
