# A6. ETF-implied FX expectations (hedge/unhedged flow signal)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a6-etf-implied-fx-expectations-hedgeunhedged-flow-signal).

## Details

- Prior draft: Item 9, Tier 2.
  - The reason to deprioritize the idea is now contested. Do not lower its priority on that basis. Keep it untriaged until a direct reread settles the issue.
- Mechanism: Infer investors' expected exchange-rate moves from their choices between hedged and unhedged share classes of the same international exchange-traded fund (ETF). Use those expectations to trade foreign exchange (FX) or choose how much currency exposure to hedge.
- Sources: Leonie Bräuer, *"Exchange Rate Expectations and Currency Demand"* (working paper, 2025 drafts).
- Contested interpretation: The register records two readings of the working paper.
  - The prior draft warned that the direction of the finding might be reversed. In that reading, survey expectations explain allocations to ETFs, and the paper may not show that ETF-implied expectations forecast returns better than surveys.
  - The independent review disputes that reading. It says the paper finds portfolio-implied expectations forecast later exchange rates more accurately than survey expectations, macroeconomic models and conventional currency-pricing factors.
  - The independent review says the paper asks two questions and supports both. The first is whether hedge choices relate to expected returns. The second is whether expectations inferred from those choices predict later exchange rates.
  - No third direct reading of the paper's own claims section has confirmed the reversal. The register flags it as contested until a direct re-read, rather than flipping the verdict a second time.
  - Do not rely on either reading before reading the paper's results directly.
- Why it's plausible: Hedge-ratio choices put money at risk. They may reveal beliefs more reliably than surveys.
- Data requirements: Feasible but tedious.
  - Match ETF pairs with the same underlying exposure and different hedge status. Assemble a consistent history of their assets under management (AUM).
  - The history must show assets, flows and holdings as they were known on each date. Assemble the history without omitting funds that later disappeared or treating stale records as current. Those obstacles apply under either reading of the paper.
- How it differs from what's already been tried: The signal derives currency expectations from investors' hedge choices. The rule does not rank U.S. stocks on company characteristics.
- Evidence status: The working paper exists.
- Rule correspondence: Contested. Direct under the independent review's reading. Mechanism only, with the direction reversed, under the prior draft's reading.
- Implementation class: Professional, with complex data assembly.
- Validation stage: Literature only. Confirm the interpretation directly from the paper before use either way.

## Original status

Status: untriaged; do not build without first directly re-reading the
paper's results section to resolve which characterization is correct.

## Candidate audit 2026-12-02

- Type: overlay
- Priority: medium
- Disposition: needs investigation
- Next action: Read Bräuer's original results and sample sections to resolve the disputed direction of forecasting.

**Priority rationale.** Medium priority because resolving the source claim is inexpensive, though historical flows may be difficult to obtain.

**1–3. Original claim, local evidence and changes.** Hedge/unhedged fund allocations may reveal currency expectations for hedge sizing, related to A1. [Detail](../candidates/etf-implied-fx-expectations-hedge-unhedged-flow-signal.md#details) records incompatible readings: either surveys explain allocations, or fund-implied expectations also forecast exchange rates. No direct reading or local test is documented, so neither conclusion is established. Resolving this factual dispute is inexpensive relative to a dataset build.

**4. Test and use feasibility.** The [July implementation audit §5](../audits/implementation/2026-07-25-strategy-implementation-audit.md) found only a current yfinance AUM snapshot, not historical flow data. Need matched funds with point-in-time assets, flows, holdings, identifiers, closure history and release lags; actual free coverage is unknown. Model trading spreads, switching and taxable gains, and compare both static hedge and SPY over matching dates. Verify revisions and stale histories.

**5–6. Windows, prior attempts and open questions.** Paper sample and local attempts are unknown; read original tables and search artifacts. Specify inferred expectation formula, direction, pairs and publication lag before any test; no historical period may be described as untouched until source and local usage are inventoried.

**Evidence and unknowns.** The linked sources above identify the evidence and its locators. Missing dates, tax treatment, source details and data availability are unknown where stated; resolve each through the cited source, raw provenance or a dated data inventory before proposing a test.
