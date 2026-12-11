# Phase 4 (Retry the unverified and blocked leads)

**Classification** Internal quantitative research

**Date** 2026-12-10 Pacific time

**Audience** ggTrader research

## 1. Executive summary

Nine of the 11 leads yielded measurable data. FRASER provided an index of individual H.15
releases and links to machine-readable rate series elsewhere. FINRA provided instructions to
request its pilot files by email. The run recorded 20 attempts, with at most two per lead.
Both SEC leads yielded data through the SEC download helper.
[Raw results](../_phase4_retries.json).

## 2. Measured coverage and access

Date ranges describe labels in the files. A date label tells us the day or period a row refers to.
Historical availability requires separate evidence of when a user could first obtain the value.
The Bank for International Settlements (BIS) file has both daily and monthly periods. The date
profile represents month labels by the first day of their month. [Raw results](../_phase4_retries.json).

| Lead | Attempts | Measured result or reason |
|---|---:|---|
| `eia-natgas` | 2 | The Energy Information Administration (EIA) workbook contains 7,609 dated rows for NYMEX natural gas futures, from 1993-12-20 to 2024-04-05 across four contract columns. [EIA natural gas history](https://www.eia.gov/dnav/ng/ng_pri_fut_s1_d.htm). |
| `eia-heating-oil` | 2 | The linked EIA workbook contains 11,059 dated rows for New York Harbor No. 2 heating-oil futures, from 1980-01-02 to 2024-04-05 across four contract columns. [EIA petroleum futures history](https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm). |
| `bis-cbpol` | 2 | The BIS bulk-download page led to a compressed table with 735,885 central-bank policy-rate rows from 1945-01-01 to 2026-12-08. [BIS bulk downloads](https://data.bis.org/bulkdownload#central-bank-policy-rates). |
| `fraser-h15` | 1 | The request succeeded with a 120-second socket limit. FRASER lists archived releases and links to FRED and the Federal Reserve Board. The title page offers no bulk rate-observation file. [FRASER H.15 collection](https://fraser.stlouisfed.org/title/h15-selected-interest-rates-86). |
| `marketparquet` | 2 | The public daily stock sample contained 6,451 rows for 2026-12-10 and zero repeated date-and-symbol pairs. The provider offers older daily history through its paid archive. [MarketParquet free data guide](https://marketparquet.com/guides/free-historical-stock-data). |
| `finra-reg-sho` | 1 | FINRA makes its January 2005 through August 2007 monthly pilot files available by email request. The public page offers instructions for requesting named months. [FINRA pilot archive](https://www.finra.org/filing-reporting/adf-regulation-sho-pilot-program). |
| `osbap-bond-panel` | 2 | The Open Source Bond Asset Pricing main monthly file contains 1,950,002 bond-month rows from 2002-08-31 to 2025-11-30. The publisher withholds licensed fields from this download. [OSBAP monthly panels](https://openbondassetpricing.com/data/#monthly-bond-panels). |
| `sffed-usmpd` | 2 | The San Francisco Fed workbook contains 280 statement rows and 280 combined monetary-event rows from 1994-02-04 to 2026-10-28, 96 press conference rows from 2011-04-27 to 2026-10-28, and 207 minutes rows from 2001-02-01 to 2026-10-08. [U.S. Monetary Policy Event-Study Database](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/). |
| `turtletrader-futures` | 2 | The heating-oil archive contains 277 contract files with 77,820 rows from 1979-03-06 to 2002-10-01 and zero repeated contract-and-date pairs. This is the heating-oil download from the wider futures archive. [TurtleTrader archive](https://www.turtletrader.com/hpd/). |
| `sec-edgar-logs` | 2 | The SEC landing page exposed no matching daily archive link. The direct SEC archive supplied 18,437,685 filing-access log rows for 2016-06-30. [SEC daily ZIP](https://www.sec.gov/dera/data/Public-EDGAR-log-file-data/2016/Qtr2/log20160630.zip), [published archive locator, page 147](https://pure.royalholloway.ac.uk/ws/files/33184382/2019shepherdcphd.pdf#page=147). |
| `sec-nport` | 2 | The SEC's third-quarter 2026 investment-fund filing archive contains 30 tables, including 14,066 submission rows and 5,627,083 reported holding rows. The submission filing dates span 2026-07-01 to 2026-09-30. [SEC Form N-PORT data sets](https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets). |

Both EIA futures workbooks end on 2024-04-05. The newer dates on the natural-gas spot-price
sheet belong to the separate spot series. The date ranges above use the futures sheets.
[Natural gas futures](https://www.eia.gov/dnav/ng/ng_pri_fut_s1_d.htm), [petroleum futures](https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm).

The N-PORT archive's data dictionary defines `FILING_DATE` as the filing date,
`REPORT_DATE` as the date the information describes, and `REPORT_ENDING_PERIOD`
as the fund's fiscal year-end. The first scan counted 14,066 submissions and
left their month-name date labels unparsed. The offline check decoded all
three fields. Its `impossible_dates` count includes the 6,123 fiscal year-end
labels beyond the audit's 2026-12-12 upper bound. Those labels describe fiscal
year-ends. The corrected filing and report date profiles contain no dates
beyond the upper bound. [Raw results](../_phase4_retries.json).

The lead re-read `SUBMISSION.tsv` from the retained ZIP and counted the five
later year-end labels below. The field definitions come from the same ZIP's
`nport_readme.htm`, table 5.1. [SEC dataset page](https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets),
[manifest fingerprint and run provenance](#4-run-provenance-and-recovery).

| Fiscal year-end label | Rows |
|---|---:|
| 2026-12-31 | 3,645 |
| 2027-01-31 | 207 |
| 2027-02-28 | 435 |
| 2027-03-31 | 1,239 |
| 2027-04-30 | 597 |
| Total | 6,123 |

## 3. Source checks

Kaggle was searched first. It returned community listings for BIS policy rates and FINRA
short-sale volume. The recorded attempts used the publisher endpoints for all eleven leads.
The named files are stored outside the checkout.
[Kaggle BIS listing](https://www.kaggle.com/datasets/danielaijdkx/central-bank-policy-rates-daily-bis),
[Kaggle FINRA listing](https://www.kaggle.com/datasets/meicher/finra-short-interest-w-close-price).

## 4. Run provenance and recovery

The initial run used clean commit `ce872dc2`. It paused after downloading the San Francisco
Fed workbook because its first sheet is a README. The restart used clean commit `c2abf71d`,
recovered the original workbook and repaired the EIA sheet and BIS date-field selection using
the saved bytes. The restart took 52.09 seconds and used up to 48,524 KiB of process memory.
The initial interruption occurred before the driver saved its elapsed time or peak memory.
[Raw results and checkpoint hash](../_phase4_retries.json).

The final pass used clean commit `a169a7d7`. It profiled the saved TurtleTrader contract files
and normalized N-PORT date labels offline. It used the remaining EDGAR attempt on the documented
daily ZIP and took 39.83 seconds with peak process memory of 47,028 KiB. The prior result preserves
the original TurtleTrader profiling failure and EDGAR landing-only result. The final verification
recomputed byte counts and SHA-256 file fingerprints for all 18 retained response files.
[Raw results and prior-result hashes](../_phase4_retries.json).

The download directory is
`/media/thesix/ggTrader-data/data-source-verification-phase4-2026-12-10/`.
Its `MANIFEST.json` records the 20 attempts. The manifest's SHA-256 is
`15ec47a915aaf5415cbe67e379004addec9ad4c1068fa14e6cda56771056c9d2`.
The SEC landing responses were temporary and both SEC data archives have retained copies and hashes.
[Raw results](../_phase4_retries.json).

## 5. Gate 4 (No unexplained failures)

Gate 4 (No unexplained failures) passed. Each lead has measured data or a concrete reason
the retry yielded only a landing page. [Task 8 plan](../../../../docs/superpowers/plans/2026-12-10-data-source-verification.md#task-8-phase-4-retry-the-unverified-and-blocked-leads),
[raw results](../_phase4_retries.json).

## 6. Open evidence gaps

The FINRA pilot files still require a request to FINRA Operations. Historical H.15 rate observations
would require work with the individual FRASER releases or a separate FRED or Board source.
MarketParquet and EDGAR each contributed a single dated sample. TurtleTrader contributed the
heating-oil portion of its archive. The wider coverage and historical publication timing of
these sources remain open for the planned cross-checks.
