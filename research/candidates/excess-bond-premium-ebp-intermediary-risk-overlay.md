# B7. Excess Bond Premium (EBP) intermediary-risk overlay

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b7-excess-bond-premium-ebp-intermediary-risk-overlay).

## Details

- Mechanism: Cut SPY exposure when the Excess Bond Premium (EBP) widens sharply. The EBP is the credit spread, or yield difference, after allowance for expected default.
  - A sharp widening can signal strain on dealers' balance sheets.
- Sources: Simon Gilchrist and Egon Zakrajšek, “Credit Spreads and Business Cycle Fluctuations,” AER 102(4), 1692–1720 (2012), verified. Favara et al., FEDS Notes (2016).
- Why it's plausible: Credit supply shocks precede downturns and force investors to reduce borrowed exposure.
- Data requirements: Point-in-time data, the observations available as of each decision date, are the obstacle. The Federal Reserve publishes a monthly CSV and says “the entire history of the EBP may revise each month.”
  - A historical test on the current file has lookahead because it uses revisions unavailable at the time.
  - A clean test needs archived monthly versions that are not known to exist publicly.
  - At minimum, use a lag and state the limitation explicitly.
- How it differs from what's already been tried: The driver comes from the credit market. It does not use equity prices.
- Evidence status: Peer-reviewed.
- Rule correspondence: Mechanism only.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; blocked on point-in-time data.
