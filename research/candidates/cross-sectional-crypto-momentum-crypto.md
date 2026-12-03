# A22. Cross-sectional crypto momentum *(crypto — see scope note)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a22-cross-sectional-crypto-momentum-crypto--see-scope-note).

## Details

- Mechanism: Rank the 20 most liquid spot coins by returns over 1 to 4 weeks and hold the top 3 to 5. Hold the allocation only when Bitcoin (BTC) is above its 50-day average.
- Scope: The [batch scope note](../WEB_RESEARCH_CANDIDATES.md#2026-09-28-batch--commodity-positioning-the-dollar-factor-credit-stress-sizing-crypto-trend) says crypto remains parked by the owner. The proposal matters only if the owner opens a spot Bitcoin sleeve.
- Sources: Liu, Tsyvinski & Wu, *"Common Risk Factors in Cryptocurrency,"* *JF* 77(2), 1133–1177 (2022). The source was verified.
  - Market, size and momentum factors explain differences across coins.
- Counter-evidence: Han, Kang & Ryu (see A16) find that momentum ranked across coins is "almost non-existent" after realistic costs. Their finding was specific to cross-sectional momentum. Momentum based on each coin's own past returns held up better. The counter-evidence was verified.
- Data requirements: The data are free but may omit coins that later dropped out.
  - Reconstruct the set of liquid coins as it stood on each decision date. Alpaca's crypto list is narrow.
- How it differs from what's already been tried: The rule compares coins against one another in a new asset class.
- Result as recorded: The pre-lab crypto per-coin technical work
(2026-05/06) found no deployable edge after fees.
- Evidence status: The factor is peer reviewed. Evidence under realistic costs contradicts it.
- Rule correspondence: Close adaptation.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; low; A16 dominates it on the same evidence.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: blocked
- Next action: Keep the owner-parked crypto work blocked and document a survivorship-aware coin universe if that scope changes.

**Priority rationale.** Counter-evidence on costs and narrow supported coin coverage reduce the expected value of a complex reconstruction.

**1. What it is and what it is for.** Rank the 20 most liquid coins on one- to four-week returns, buy the top three to five only while BTC exceeds its 50-day average; compare A16's own-return momentum. [Detail](#details).
**2. Original claim and local evidence.** The detail records Liu et al. (2022) factor evidence and Han, Kang and Ryu's finding that cross-sectional momentum nearly vanishes after realistic costs. The related [2026-05-12 fee-sweep closure](../../docs/superpowers/closures/2026-05-12-wfo-textbook-reset-and-venue-migration.md) and [2026-06-08 per-coin edge search](../../docs/archive/edge_search_report_2026-06-08.md) document distinct technical rules, not a test of this rule; the reports identify run directories and snapshots, but the underlying artifacts and exact test endpoints remain unverified. The May sweep found 0 of 231 combinations passed all checks at Kraken taker cost; the June report found no robust edge and all passing portfolios lagged buy-and-hold BTC. No dates, after-tax SPY result or gate for this rule is stated; locate the original studies and raw outputs.
**3. What has changed.** Neither the adverse factor evidence nor owner parking proves this precise rule failed. The liquidity and survivorship gap makes a separate test premature.
**4. Test and use feasibility.** Reconstruct date-specific exchange, liquid coin set, identifiers and dead/delisted assets; verify historical bar coverage, execution timing, fees, spread, slippage and tax lots. Alpaca's restricted list may not support 20 assets. Nothing here establishes executable historical coverage.
**5. Windows and prior attempts.** Source and earlier local test endpoints are unknown despite the dated May and June reports linked above; retrieve papers and prior raw results. A fresh held-out range is not identified; only sessions after registration are forward scoring.
**6. Open questions.** Freeze return horizon, liquidity measure, number held, BTC trend definition, cadence and execution venue; verify feasibility if the owner reopens crypto. Compare BTC and SPY over identical dates after costs and taxes.

**Evidence and unknowns.** [Owner crypto pause](../../docs/next_steps.md#later). The links above identify the local evidence; source-paper details, missing dates, data availability and other unresolved facts are identified with ways to verify them in the numbered answers.
