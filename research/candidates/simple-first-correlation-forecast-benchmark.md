# C5. Simple-first correlation-forecast benchmark

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c5-simple-first-correlation-forecast-benchmark).

## Details

- Sources: Michael Stamos, “Forecasting Stock–Bond Correlation,” Journal of Portfolio Management 51(5), 134–142 (2025), verified (DOI 10.3905/jpm.2025.1.677).
- Mechanism: Require any regime or correlation model, including B8 and the parked Treasury hidden Markov model (HMM), to beat a rolling or exponentially weighted moving average (EWMA) correlation forecast out of sample.
  - A rolling forecast uses a moving window. An exponentially weighted forecast gives progressively less weight to older observations. Out of sample means the model did not use those data for tuning.
- Result as recorded: Correction: the abstract offers "a parsimonious way" to forecast
  correlation. The report's stronger claim, that parsimonious forecasts
  perform *best*, is unverified.
- How it differs from what's already been tried: The test follows [§4's “complexity loses” observation](../RESEARCH_SNAPSHOT.md#4-what-failed-grouped-by-cause).

## Original status

Status: untriaged; method; apply to B8.
