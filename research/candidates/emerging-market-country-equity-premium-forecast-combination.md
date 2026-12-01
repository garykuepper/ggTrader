# A19. Emerging-market country equity-premium forecast combination

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a19-emerging-market-country-equity-premium-forecast-combination).

## Details

- Mechanism: Each month, average simple excess-return forecasts for a fixed set of liquid single-country emerging-market ETFs. Excess return is return above a reference. Use no optimized weights.
  - Hold the funds whose forecasts exceed SPY's forecast.
- Sources: Hollstein, Prokopczuk, Tharann & Wese Simen, *"Predicting the Equity Premium around the Globe: Comprehensive Evidence from a Large Sample,"* *International Journal of Forecasting* 41(1), 2025. The citation was verified (SSRN 3567622). Pages 208–228 were not confirmed.
- Result as recorded: "81 countries over a period of
up to 145 years … more predictable in emerging and frontier markets …
forecast combinations perform very well out of sample." The sample ends
around 2015, and the paper predicts local-currency index premia, not
US-listed ETF returns.
- Terms: Out of sample means the forecasts are evaluated on data held back from model fitting.
- Why it's plausible: Returns are more predictable in less efficient markets. The S&P 500 has been a different setting for this work: every stock-selection idea there failed.
- Data requirements: ETF prices are free.
  - The risk is whether historical versions of macroeconomic data are available as they stood on each decision date.
  - Restrict the predictors to those whose release dates can be reconstructed cheaply. Data revised later would introduce hindsight.
- How it differs from what's already been tried: The proposal works at the country level and covers a different geography.
  - The closest closed work was the international-rotation idea dropped from §6 on 2026-09-23.
- Evidence status: Peer-reviewed.
- Rule correspondence: Close adaptation.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; low; the sample ends before the regime that matters.
