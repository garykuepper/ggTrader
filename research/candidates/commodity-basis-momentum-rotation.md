# A20. Commodity basis-momentum rotation

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a20-commodity-basis-momentum-rotation).

## Details

- Mechanism: Rank commodities by basis-momentum and hold the highest-ranked exchange-traded funds. Basis-momentum is the difference between the trailing 12-month returns of the nearest and next-nearest futures contracts.
- Sources: Boons & Porras Prado, *"Basis-Momentum,"* *Journal of Finance* 74(1), 239–279 (2019). The citation was verified.
- Result as recorded: It "strongly outperforms benchmark
characteristics in predicting commodity spot and term premiums."
- The abstract explicitly rejects hedging pressure as an explanation. Do not bundle this idea with A18.
- Why it's plausible: Speculators have limited capacity across contracts of different maturities.
- Data requirements: The historical price barrier was verified. The report's claim that CME and CFTC offer free settlement prices for the nearest and next-nearest contracts is not correct.
  - CME's FAQ says that historical end-of-day data "can be purchased from the CME DataMine page". CFTC does not publish prices. It publishes positions.
  - A2 encountered the same barrier. Yfinance provides live contracts only.
  - An ETF-only version does not have the inputs needed to calculate the signal.
- How it differs from what's already been tried: The rule uses changes in relative futures returns across maturities. It differs from A2 carry, A4 basis reversal and A3 price trend. A4 faces the same data barrier.
- Evidence status: Peer-reviewed.
- Rule correspondence: Close adaptation.
- Implementation class: Professional because of the data.
- Validation stage: Literature only.

## Original status

Status: untriaged; blocked on paid futures-curve history.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: blocked
- Next action: Identify a free, dated, contract-level settlement archive covering both maturities and roll rules before proposing a test.

**Priority rationale.** A distinct commodity signal has potentially useful diversification, but its defining futures curves are not shown to be accessible under the free-data policy.

**1. What it is and what it is for.** Rank commodities by the difference between trailing 12-month returns on nearest and next-nearest futures and buy corresponding ETFs. [Detail](#details) distinguishes A2, A3, A4 and A18.
**2. Original claim and local evidence.** The detail records Boons and Porras Prado (2019) as supporting prediction of spot and term premiums, and says its abstract rejects hedging pressure as explanation. No local ETF portfolio, after-tax SPY comparison or failed gate is stated. Paper dates and precise execution assumptions are unknown; inspect the paper.
**3. What has changed.** The documented barrier is that CFTC publishes positions, not settlement prices, and the cited CME history is paid. A possible alternative archive would change feasibility, not automatically validate or invalidate the original claim.
**4. Test and use feasibility.** Need historical contract identifiers, settlement prices, expiry and roll alignment, eligible historical funds including closures, availability timing, ETF tracking, spreads, costs and tax character. ETF prices alone cannot calculate the signal. Historical coverage and any free alternative remain unknown; inventory sources read-only.
**5. Windows and prior attempts.** Source and local attempted windows are unspecified in the detail; locate source sample and related A2/A4 reports before choosing untouched data. Any earlier inspected history is exploratory, and only post-registration sessions are forward scoring.
**6. Open questions.** Fix maturity selection, 12-month return construction, roll and rebalance times, number of holdings, ETF mapping and benchmark. Resolve from paper plus data inventory.

**Evidence and unknowns.** The links above identify the local evidence; source-paper details, missing dates, data availability and other unresolved facts are identified with ways to verify them in the numbered answers.
