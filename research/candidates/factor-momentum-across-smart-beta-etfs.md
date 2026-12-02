# A13. Factor momentum across smart-beta ETFs

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a13-factor-momentum-across-smart-beta-etfs).

## Details

- Mechanism: Each month, rank factor exchange-traded funds (ETFs) by trailing 1–12-month return and hold the highest-ranked fund. The funds are QUAL, VLUE, MTUM, USMV and SIZE.
- Sources: Sina Ehsani and Juhani Linnainmaa, "Factor Momentum and the Momentum Factor," Journal of Finance 77(3), 1877–1919 (2022).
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

## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: needs investigation
- Next action: Inventory point-in-time fund histories and specify a fixed ranking rule and passive-factor benchmarks.

**Priority rationale.** Distinct factor-level momentum worth exploring, but short ETF histories, equity-market overlap and paper-to-ETF translation limit evidence.

**1. What it is and what it is for.** Monthly rank QUAL, VLUE, MTUM, USMV and SIZE by trailing return and hold leader; related individual-stock momentum and C4 methods. Paper uses long-short stock factors; long-only ETF ranking carries market exposure.

**2. Original claim and local evidence.** Ehsani–Linnainmaa 2022 paper's reported claim is factor momentum explains stock momentum; no local performance result or after-tax SPY comparison established by the card. Paper sample unknown; read paper and check related studies.

**3. What has changed.** No verified new evidence changes a prior verdict; candidate untriaged is a label, not proof that no related run exists.

**4. Test and use feasibility.** Card says ETFs absent from database and inception 2011–2013; this is historical and must be checked read-only. Identify funds existing on each date, closed funds and distributions; execution, monthly turnover, tax lots and transaction costs require modeling. Avoid a survivor-selected fund universe.

**5. Windows and prior attempts.** Original sample and all related prior evaluation windows unknown; locate paper, registry and local reports. Mark historical data used for exploration; only post-registration sessions count prospectively.

**6. Open questions.** Unknown lookback within 1–12 months, tie-breaking, inception rules, coverage and tax cost; specify independently before a bounded data-availability check.

**Evidence.** [detail](../candidates/factor-momentum-across-smart-beta-etfs.md) §Details; [snapshot](../RESEARCH_SNAPSHOT.md) §4.

**Unknowns.** The unresolved facts and how to check them are listed in questions 4–6 above.
