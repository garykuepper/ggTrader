# A9. Direct CIP/cross-currency basis trading

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a9-direct-cipcross-currency-basis-trading).

## Details

- Prior draft: Item 1, Tier 1, rated "High" confidence and ranked #1 overall.
  - The review reframed the idea and lowered its priority for a retail exchange-traded fund (ETF) workflow. Read the revised scope before ranking the idea.
- Mechanism: Trade deviations from covered interest parity (CIP) directly through currency forwards or swaps. The direct trade has no ETF carry tilt. The tilt is a separate proposal.
- Sources: Wenxin Du, Alexander Tepper & Adrien Verdelhan, *"Deviations from Covered Interest Rate Parity,"* *Journal of Finance* 73 (2018). The review verified the paper and treated it as foundational.
  - Mai Dao, Pierre-Olivier Gourinchas & Oleg Itskhoki, *"Breaking Parity,"* NBER WP 34443 (2025). The review verified the source, rated it highly and cited its independent confirmation of the balance-sheet-constraint mechanism.
- Reframing: The literature supports the covered interest parity deviation and its regulatory and balance-sheet cause.
  - The literature does not validate a tilt in a G10 carry ETF portfolio that uses the basis as a signal. The tilt is a separate, untested forecast.
  - Direct arbitrage requires spot trades, forwards or swaps, funding, collateral and room on the balance sheet. Currency ETFs do not supply those.
  - Separate the two candidates. Direct basis arbitrage is available only to institutions. A carry tilt in retail currency ETFs based on the spread remains unvalidated.
- Data requirements: FRED publishes free basis series for monitoring. Capturing the spread requires institutional access to derivatives.
- How it differs from what's already been tried: The trading mechanism arises from regulation and balance-sheet constraints. It does not rely on predicting price moves.
- Evidence status: The register rates both papers as peer-reviewed.
- Rule correspondence: Direct mechanism for (a), institutional arbitrage. Mechanism only for (b), the fund tilt.
- Implementation class: Institutional for (a). Unvalidated retail proxy for (b).
- Validation stage: Literature only.

## Original status

Status: untriaged; but demoted from the previous draft's #1 ranking,
do not rank this first for a retail/ETF-based workflow, this project's
default. FX ETFs do not directly implement the documented arbitrage. It
belongs near the top only for a desk with actual forwards/swaps/funding
access, which this project does not have.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: blocked
- Next action: Document available forwards, funding, collateral and free historical basis data before assessing direct implementation.

**Priority rationale.** Low priority because executable derivatives and funding access are unresolved.

**1–3. Original claim, local evidence and changes.** Covered-interest-parity basis capture trades spot with forwards or swaps; a retail ETF tilt is a separate unvalidated forecast, related to A1 and A6. [Detail](../candidates/direct-cip-cross-currency-basis-trading.md#details) cites Du, Tepper and Verdelhan (2018), and Dao et al. (2025), for deviations and balance-sheet explanations. No local return test or after-tax SPY comparison is identified. A documented deviation is not evidence of a tradable retail return.

**4–6. Feasibility, windows and open questions.** Direct arbitrage needs derivatives permissions, executable spot/forward quotes, funding, collateral and balance-sheet capacity; detail says these are unavailable to the project's retail ETF workflow. FRED monitoring series may not match executable timestamps or tenors; verify availability and free history. Quantify financing, spreads, roll and tax, and include historic instruments that disappear. Paper samples, local windows and retail proxy relation are unknown: inspect source and account/instrument documentation. Specify currencies, tenors and hedges only after access and time-stamped data are established.

**Evidence and unknowns.** The linked sources above identify the evidence and its locators. Missing dates, tax treatment, source details and data availability are unknown where stated; resolve each through the cited source, raw provenance or a dated data inventory before proposing a test.
