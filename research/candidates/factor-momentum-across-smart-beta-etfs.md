# A13. Factor momentum across smart-beta ETFs

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a13-factor-momentum-across-smart-beta-etfs).

## Details

- Mechanism: Each month, rank factor exchange-traded funds (ETFs) by trailing 1–12-month return and hold the highest-ranked fund. The funds are QUAL, VLUE, MTUM, USMV and SIZE.
- Sources: Sina Ehsani and Juhani Linnainmaa, “Factor Momentum and the Momentum Factor,” Journal of Finance 77(3), 1877–1919 (2022).
- Result as recorded: verified:
  "factor momentum explains all forms of individual stock momentum." The
  paper uses long-short stock-level factors; long-only factor ETFs carry
  the market beta as well.
- Terms: Factor momentum is persistence in the returns of portfolios grouped by shared characteristics. Market beta is sensitivity to movements in the broad market.
- Why it's plausible: Factor returns are autocorrelated, meaning past returns tend to carry information about later returns, because economic conditions and institutional shifts among factors persist.
- Data requirements: Free. The database does not yet contain these ETFs.
  - The ETFs start in 2011–2013, early enough for the pinned window.
- How it differs from what's already been tried: The rule ranks factor portfolios. It does not rank individual stocks as `xs_momentum` does.
  - The portfolio stays 100% in U.S. large-cap equities, so it will remain highly correlated with SPY. The exposure matches the [§4 correlation-cap failure pattern](../RESEARCH_SNAPSHOT.md#4-what-failed-grouped-by-cause).
- Evidence status: Peer-reviewed.
- Rule correspondence: Close adaptation.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged.
