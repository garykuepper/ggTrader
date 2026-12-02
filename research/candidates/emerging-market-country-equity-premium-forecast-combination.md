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

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: needs investigation
- Next action: Inventory free vintage-dated predictors and country ETF histories before defining a rule.

**Priority rationale.** Country diversification may be informative, but the local claim concerns local-currency indexes rather than investable US funds and point-in-time macro inputs are unverified.

**1. What it is and what it is for.** Average simple country premium forecasts monthly and buy funds forecast to exceed SPY; the [detail](#details) relates it to the closed international rotation idea.
**2. Original claim and local evidence.** The detail records Hollstein et al. (2025), 81 countries and up to 145 years, ending around 2015; it says combinations performed well out of sample. It provides no tested ETF rule or local after-cost, after-tax SPY comparison. Exact paper endpoints and costs are unknown; inspect the paper and its tables. Earlier international rotation's results require tracing its report; its status alone is not proof of a matching test.
**3. What has changed.** No demonstrated change justifies overturning prior findings; prospective availability of vintage data could determine whether a different country-level test is useful.
**4. Test and use feasibility.** Price, currency and fund liquidity, inception and closure coverage, vintage and release timestamps, ETF identifiers, execution, fees and taxable distributions need a documented inventory. Country ETF membership and dead or closed funds must be reconstructed rather than selected from current survivors.
**5. Windows and prior attempts.** Source sample reportedly ends around 2015; precise start/end and any local overlap remain unknown. Retrieve the source and closed study. Post-registration sessions alone count as forward evidence; historical periods already inspected are exploratory.
**6. Open questions.** Specify country universe, forecast predictors, publication lags, equal-weighting, SPY forecast and position sizing; resolve from the source and an availability matrix. No fresh held-out window is established.

**Evidence and unknowns.** The links above identify the local evidence; source-paper details, missing dates, data availability and other unresolved facts are identified with ways to verify them in the numbered answers.
