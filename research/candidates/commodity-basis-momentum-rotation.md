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
