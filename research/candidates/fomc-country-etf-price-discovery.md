# B2. FOMC country-ETF price discovery

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b2-fomc-country-etf-price-discovery).

## Details

- Prior draft: Item 3, Tier 1, "High" confidence for a standalone spillover trade.
  - The magnitude was corrected. The trading rule is unproven and needs its own test.
- Mechanism: The original spillover trade enters after a country ETF's early reaction and holds for the gap when the local market opens.
- Sources: Fatih Kansoy (Oxford), "The Immediate Global Impact of US Monetary Policy" (SSRN 5871422). The working paper was verified and the draft used here is current.
- Result as recorded: the current draft reports approximately $150–300
  billion in non-U.S. equity repricing for a one-standard-deviation shock
  (a range), not a single fixed "$280 billion" figure as previously stated.
  An earlier abstract/version may have used a different point estimate;
  use the range from the current draft. The paper also notes announcement
  effects do not fully reverse.
- Price discovery: The evidence is strong that U.S.-listed country ETFs quickly and accurately reflect FOMC shocks while local markets are closed.
  - The evidence alone does not show that a trader can observe the ETF's first 15–30 minute reaction (1), enter after it (2) and earn abnormal returns while waiting for the local market to reopen (3).
  - By the time a trader sees the ETF's reaction and acts, the ETF already reflects the news. A gap at the local market's open shows that the ETF's early price move was right. The local market gap does not automatically yield additional profit in the ETF. It does not show an opportunity for another ETF trade.
- Proposed name and tests: "FOMC country-ETF price discovery and residual continuation test."
  - One proposed trade enters immediately on an independently measured rate surprise.
  - The other enters after observing the ETF's reaction. Measure the return directly from entry to exit before calling it a strategy.
- Data requirements: FOMC calendar and intraday country-ETF data are free or cheap.
- How it differs from what's already been tried: Markets outside the U.S. trade at different hours. The difference in hours lets U.S.-listed ETFs reflect news from scheduled macroeconomic events before local markets open.
- Evidence status: Oxford working paper rated peer-reviewed quality.
- Rule correspondence: High for price discovery. Low to medium for the originally proposed retail rule, which needs a direct test.
- Implementation class: Retail or professional.
- Validation stage: Literature only for the mechanism. The proposed rule has no test yet.

## Original status

Status: untriaged; rename applied, treat the two entry variants (trade
the surprise directly vs. trade after the ETF's reaction) as two separate
hypotheses to test.
