# C5. Simple-first correlation-forecast benchmark

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c5-simple-first-correlation-forecast-benchmark).

## Details

- Sources: Michael Stamos, "Forecasting Stock–Bond Correlation," Journal of Portfolio Management 51(5), 134–142 (2025), verified (DOI 10.3905/jpm.2025.1.677).
- Mechanism: Require any regime or correlation model, including B8 and the parked Treasury hidden Markov model (HMM), to beat a rolling or exponentially weighted moving average (EWMA) correlation forecast out of sample.
  - A rolling forecast uses a moving window. An exponentially weighted forecast gives progressively less weight to older observations. Out of sample means the model did not use those data for tuning.
- Result as recorded: Correction: the abstract offers "a parsimonious way" to forecast
  correlation. The report's stronger claim, that parsimonious forecasts
  perform *best*, is unverified.
- How it differs from what's already been tried: The test follows [§4's "complexity loses" observation](../RESEARCH_SNAPSHOT.md#4-what-failed-grouped-by-cause).

## Original status

Status: untriaged; method; apply to B8.

## Candidate audit 2026-12-02

- Type: method
- Priority: medium
- Disposition: method to apply elsewhere
- Next action: Specify a rolling or exponentially weighted baseline in a B8 forecast evaluation brief.

**Priority rationale.** Medium priority because inexpensive benchmark discipline is useful if B8 proceeds.

**1. What it is and what it is for.** Method: simple forecast baseline for B8 and any Treasury correlation-regime model. [simple-first-correlation-forecast-benchmark.md](simple-first-correlation-forecast-benchmark.md), Details.

**2. Original claim and local evidence.** Fact: Stamos (2025), DOI 10.3905/jpm.2025.1.677, is cited as proposing a parsimonious forecast. The local card explicitly says the stronger claim that simple forecasts are best is unverified. No local B8 result established by this card.

**3. What has changed.** Inference: simple comparators help measure whether complexity earns its cost; no prior verdict is changed.

**4. Test and use feasibility.** Feasibility: synchronized stock/bond total-return series, as-of information, roll window, revisions and a forecast loss metric need confirmation; for portfolio use also measure actual turnover, costs, taxes and return/drawdown versus same-date SPY. Missing/dead instruments matter if expanded beyond ETFs.

**5. Windows and prior attempts.** Stamos sample and local B8 used windows unknown; read paper and relevant study records to avoid reusing a claimed holdout. Only sessions beginning after registration count toward prospective scoring.

**6. Open questions.** Unknown: forecast horizon, baseline tuning, financial implementation and data coverage; define them before a study and inspect source. Medium priority because inexpensive benchmark discipline is useful if B8 proceeds.

**Evidence.** Related candidates: [B8](stock-bond-correlation-regime-duration-overlay.md). The linked local card and studies above identify the relevant sections and results; source claims not independently checked remain qualified.

**Unknowns.** The missing source samples, prior windows and feasibility details and how to resolve them are listed in questions 4–6 above.
