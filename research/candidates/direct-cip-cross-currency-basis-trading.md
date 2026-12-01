# A9. Direct CIP/cross-currency basis trading

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a9-direct-cipcross-currency-basis-trading).

## Details

- Prior draft: Item 1, Tier 1, rated "High" confidence and ranked #1 overall.
  - The review reframed the idea and lowered its priority for a retail exchange-traded fund (ETF) workflow. Read the revised scope before ranking the idea.
- Mechanism: Trade deviations from covered interest parity (CIP) directly through currency forwards or swaps. The cross-currency basis measures the difference between the costs of direct and currency-hedged borrowing. The direct trade has no ETF carry tilt. The tilt is a separate proposal.
- Sources: Wenxin Du, Alexander Tepper & Adrien Verdelhan, *"Deviations from Covered Interest Rate Parity,"* *Journal of Finance* 73 (2018). The review verified the paper and treated it as foundational.
  - Mai Dao, Pierre-Olivier Gourinchas & Oleg Itskhoki, *"Breaking Parity,"* NBER WP 34443 (2025). The review verified the source, rated it highly and cited its independent confirmation of the balance-sheet-constraint mechanism.
- Reframing: The literature supports the covered interest parity deviation and its regulatory and balance-sheet cause.
  - The literature does not validate a tilt in a G10 carry ETF portfolio that uses the basis as a signal. The tilt is a separate, untested forecast.
  - Direct arbitrage requires spot trades, forwards or swaps, funding, collateral and room on the balance sheet. Currency ETFs do not supply those.
  - Separate the two candidates. Direct basis arbitrage uses institutional instruments. A carry tilt in retail currency ETFs based on the spread remains unvalidated.
- Data requirements: FRED publishes free basis series for monitoring. Capturing the spread requires institutional access to derivatives.
- How it differs from what's already been tried: The trading mechanism arises from regulation and balance-sheet constraints. It does not rely on predicting price moves.
- Evidence status: The register rates both papers as peer-reviewed. The Dao, Gourinchas and Itskhoki citation in the register is an NBER working paper.
- Rule correspondence: Direct mechanism for (a), institutional arbitrage. Mechanism only for (b), the fund tilt.
- Implementation class: Institutional for (a). Unvalidated retail proxy for (b).
- Validation stage: Literature only.

## Original status

Status: untriaged; but demoted from the previous draft's #1 ranking,
do not rank this first for a retail/ETF-based workflow, this project's
default. FX ETFs do not directly implement the documented arbitrage. It
belongs near the top only for a desk with actual forwards/swaps/funding
access, which this project does not have.
