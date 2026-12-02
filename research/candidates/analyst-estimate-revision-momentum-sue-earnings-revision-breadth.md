# 2. Analyst estimate-revision momentum (SUE / earnings-revision breadth)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#2-analyst-estimate-revision-momentum-sue--earnings-revision-breadth).

## Details

- Mechanism: Rank stocks by the direction and breadth of revisions to forward EPS (earnings per share) estimates over the past one to three months. Buy the top decile, the highest tenth, and short or avoid the bottom decile, the lowest tenth. Rebalance each month.
- Sources: Givoly and Lakonishok (1979), Stickel (1991) and Guerard's earnings-momentum work with CTEF and BARRA.
- Terms: CTEF combines consensus EPS forecasts, revisions and the direction of those revisions across analysts. BARRA refers to the multifactor model and risk indexes discussed by Guerard and Mark. [A Test of Analysts' Forecasts, Revisions, and Breadth](https://go.factset.com/hubfs/Symposium%20Images/Guerard_EARNINGS%20FORECASTS%20AND%20REVISIONS%2C%20PRICE%20MOMENTUM%2C%20AND%20FUNDAMENTAL%20DATA.pdf)
- Data: Free tiers can support a forward test with Zacks Rank, Seeking Alpha or Financial Modeling Prep forecast endpoints. An extensive historical test would need paid consensus estimates like those from the Institutional Brokers' Estimate System (I/B/E/S).
- Differs from prior work: The signal uses expectations about company earnings. It is distinct from the ensemble of Bollinger Bands, the Relative Strength Index, exponential moving averages and Moving Average Convergence Divergence, as well as the price-momentum test already rejected.
- 2026-11-11 data lead, no strategy test: [Alpha Vantage](https://www.alphavantage.co/documentation/) describes an earnings-estimates endpoint with revision history.
  - Alpha Vantage's public IBM demo returned 42 rows with fiscal-period date labels from 2017 to 2027 and fields for trailing revision counts and prior estimates.
  - The [metadata check](../stock-signals/feasibility/_alpha_analyst_estimates_metadata_20261111.json) found no field named for the time an estimate became available or was revised.
  - The date labels' meaning, history of past data versions, historical availability, wider coverage, access on the owner's key and usage rights remain unverified.
  - Period labels do not establish what an investor could have known at that time. Retain dated snapshots before any forward study.
  - No estimate values or returns were examined, and no study was started.
  - For the 38 demo rows with period labels before November 11, 2026, a later [presence check](../stock-signals/feasibility/_alpha_analyst_presence_20261111.json) found values in the 30-day prior-estimate and upward-revision fields in all 38 rows. The downward-revision field had values in only 21.
  - Zero counted as present.
  - A single current response does not establish historical availability or data validity. A missing field does not establish zero revisions.
- Published-portfolio lead, metadata only: The frozen Open Source Asset Pricing archive contains an `AnalystRevision` long leg, the portfolio of stocks bought (`05`), for each month from March 1976 through December 2025.
  - The archive's long-short record has the same long and short stock counts as portfolios `05` and `01`, respectively.
  - The provider's [signal documentation](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/SignalDoc.csv) describes equal weighting and monthly rebalancing. The separately inspected [signal code](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Signals/pyCode/Predictors/AnalystRevision.py) uses the ratio of current to prior one-year-ahead mean EPS estimates from I/B/E/S.
  - The archive could be a historical proxy at the portfolio level. Free access to the archive does not provide the underlying analyst inputs available on each date or current stock picks.
  - The downloaded release has not been tied independently to the inspected code revision.
  - With a negative prior EPS estimate, a larger ratio can reflect a lower earnings estimate. A zero prior estimate can produce an infinite ratio.
  - The archive's `signallag` field is positive infinity in 465 of the 598 long-leg months.
  - The archive metadata does not reveal how many stocks had infinite scores or whether the portfolio returns are valid.
  - The [metadata record](../stock-signals/feasibility/_analyst_revision_metadata_20261111.json) records the exact file and checks. No return values were read.
  - Equal weighting, provider history and revisions, costs, taxes, implementation and data rights remain unverified.
  - Any historical return calculation requires a separate dated specification and owner approval.
  - The separately inspected [portfolio-construction code](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Portfolios/Code/01_PortfolioFunction.R) excludes rows with missing returns and calculates `signallag` as a weighted average across the remaining stocks.
  - The code explains what the field measures in the inspected revision. The code does not establish how many observations were omitted, whether missing returns from delisted stocks affected results, or whether the downloaded release used that exact revision.
  - A positive-infinite mean also does not by itself determine the number of affected stocks.
  - Account for the unknown omissions, the possible effect of missing delisting returns and the unverified code version before interpreting any screen.
  - A further [metadata-only breakdown](../stock-signals/feasibility/_analyst_revision_nonfinite_bins_20261111.json) finds negative-infinite `signallag` in 479 of 598 months in the low-ranked portfolio `01`.
  - Positive infinity in the high-ranked portfolio `05` appears in each decade from the 1970s through the 2020s. The issue is not confined to one era.
  - The portfolio-level figures do not count affected stocks or establish any effect on returns. The inspected code has not been tied to the frozen release.
- Alternative with a different limitation: The same archive contains `ChForecastAccrual`.
  - The separately inspected [provider code](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Signals/pyCode/Predictors/ChForecastAccrual.py) compares forecasts directly and targets the upper half of the accrual distribution. Accruals are accounting entries for revenue or expenses recorded before the related cash arrives or leaves.
  - An example with invented data shows that a row with no accrual classification and a valid forecast increase stays in the signal. The code removes the lower accrual group and does not exclude unclassified rows.
  - The example does not establish how many such rows occur in the release or whether it used the inspected code.
  - The signal overlaps the project's earlier accrual research and does not isolate analyst revisions.
  - No portfolio returns were read.
  - The published firm-level schema lacks the underlying accounting inputs needed to reconstruct that classification.
  - The source's separate [Accruals predictor](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Signals/pyCode/Predictors/Accruals.py) does not reproduce the `ChForecastAccrual` classification. The separate predictor subtracts depreciation and fills missing taxes payable with zero. The `ChForecastAccrual` calculation does neither.
  - Missing values in the separate `Accruals` predictor cannot establish how often the classification issue occurs in the released signal.
- Recommendation-change lead, metadata only: A different analyst signal in the same frozen portfolio archive, `ChangeInRecommendation`, has 385 consecutive monthly records in each extreme portfolio from December 1993 through December 2025. Both portfolios have finite aggregate signal scores.
  - The [metadata record](../stock-signals/feasibility/_recommendation_change_metadata_20261111.json) records the exact source and counts.
  - The provider labels the signal `4_lack_data`, uses equal weighting and describes a one-month holding period. The portfolio does not supply current stock picks.
  - No portfolio returns were read or calculated.
  - The separately inspected [provider code](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Signals/pyCode/Predictors/ChangeInRecommendation.py) groups recommendations by analyst, firm and month and takes the last input row without first sorting by announcement date.
  - The input order has not been verified. The last input row is therefore not necessarily the latest recommendation.
  - The predictor's `shift(1)` moves back 1 observed firm-month. If there are gaps, the previous observation need not come from the preceding calendar month.
  - No independent check ties the release of each signal to the code and data used to build it. Finite aggregate scores do not validate individual observations.
  - I/B/E/S access, data versions and timing, identity, data rights, costs and a comparison against SPY, the benchmark fund, remain open.
  - Any new return study needs its own registered brief and owner approval.
- Release-binding check: The provider's [2026.10 release notes](https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/dd1054254c4501776432caa6d7ce5ecd9586f6a9/Release%20Notes%202026.10.md) state that it used code version 2.1.0.
  - The relevant recommendation predictor, download script and portfolio-construction function have identical hashes in the inspected version tag and a repository snapshot dated before the initial release. The [metadata record](../stock-signals/feasibility/_recommendation_change_metadata_20261111.json) lists the hashes, the fingerprints of the files.
  - The matching file fingerprints give a reason to review this revision. The tagged commit is dated after the initial release. The publisher's statement does not amount to a build reproduced independently or a manifest of each signal's build inputs.
  - The exact build inputs and whether the ordering issue affected results remain unverified.
  - The corresponding [download and preparation code](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Signals/pyCode/DataDownloads/IBESRecommendations.py) adds evidence for the row-order concern. The database query has no `ORDER BY` clause to set row order. The preparation code does not sort saved recommendations by announcement date before the predictor takes the last row in each group.
  - The database or file order could happen to be chronological. The code does not guarantee chronological order.
  - The preparation maps an announcement date to the start of its calendar month and saves the vendor activation date. The predictor reads no activation date.
  - The month label does not say exactly when the recommendation became available. A separate check must establish whether later portfolio construction allows enough time for the recommendation to become available.
  - The ordering and date observations describe the inspected revision. They do not prove that the frozen release used it or that any specific portfolio return is affected.
  - An example with one invented analyst confirms the row-order risk in the inspected grouping operation. A January recommendation of 3 followed by February recommendations of 5 on February 2 and 1 on February 25 produces a +2 change when the February rows are chronological and a −2 change when the two rows are reversed.
  - No actual I/B/E/S records were examined. The example does not establish whether the released file contains out-of-order groups or affected returns.
  - The [firm-level predictors file](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/dd1054254c4501776432caa6d7ce5ecd9586f6a9/Firm%20Level%20Characteristics/Predictors.parquet) has a `ChangeInRecommendation` column. The previously captured list of fields in the 211-column file has no plainly named analyst-level recommendation, announcement date or activation date fields.
  - Column names alone cannot rule out an indirect source. The released monthly signal does not provide enough information to reconstruct the row ordering or measure the defect.
  - Reconstructing the ordering or measuring the defect requires suitably licensed underlying event records with their original ordering, dates and a record of how the data was built. No such records were inspected.
  - The inspected [portfolio-construction function](https://github.com/OpenSourceAP/CrossSection/blob/9f053398c4995651d822e90d81526d0644c6f3e5/Portfolios/Code/01_PortfolioFunction.R) shifts the signal's month label forward one calendar month before it joins the signal to returns.
  - The shift limits the risk that a late-month announcement is paired with the same month's return. It does not establish that traders could have used the recommendation to trade at the prior close. The shift also does not address a vendor activation date after month-end.
  - Exact per-signal build inputs remain unverified.
  - The code inspection did not validate returns.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: needs investigation
- Next action: Check whether a free dated-snapshot source records actual availability and coverage before specifying a prospective study.

**Priority rationale.** The question is relevant and potentially informative, but usable dated forecasts and return validity are uncertain.

**1. What it is and what it is for.** Monthly rank by breadth and direction of EPS forecast revisions; related to earnings surprise #12 but uses changing expectations. No local return test: [detail, 2026-11-11 checks](analyst-estimate-revision-momentum-sue-earnings-revision-breadth.md#details) records metadata only. Alpha Vantage's demo period labels do not show availability time; the published AnalystRevision portfolio has positive-infinite aggregate `signallag` in 465/598 long-leg months, and code and release are not independently bound. No return implication is established.

**2. Original claim and local evidence.** The cited analyst-revision literature motivates ranking upward earnings-estimate revisions as a return signal, but the local card gives no specific original return estimate or source-paper sample. The 2026-11-11 local check found metadata only, not a return test; Alpha Vantage demo period labels do not establish when the values became available, and the archive's AnalystRevision portfolio has positive-infinite aggregate signal lag in 465 of 598 long-leg months. These data do not establish a tradeable return effect. [Detail](analyst-estimate-revision-momentum-sue-earnings-revision-breadth.md#details).

**3. What has changed.** These metadata leads warrant investigation, not a claim of validity. **4. Test and use feasibility.** Free forward snapshots may be possible; point-in-time vintage, activation time, identifiers, coverage of dead stocks, rights, execution, trading costs and taxes remain unverified; check provider metadata and sample snapshots. **5. Windows and prior attempts.** Archive metadata covers 1976-03–2025-12 but no returns were read; source-paper samples unknown, retrieve papers. Past dates are exploratory; fresh performance means post-registration sessions. **6. Open questions.** Define revision breadth, negative/zero forecasts, timing and missing data; resolve archive omissions and release binding before any separately approved return study.

**Evidence.**

- [detail, 2026-11-11 checks](analyst-estimate-revision-momentum-sue-earnings-revision-breadth.md#details)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
