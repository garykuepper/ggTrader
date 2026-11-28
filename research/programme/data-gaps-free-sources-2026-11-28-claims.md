# Claims table for the free-data source review

Companion to [the consolidated report](data-gaps-free-sources-2026-11-28.md). Every row was read or measured on **2026-11-28**. Revised the same day after an independent review; each correction was re-checked at its source.

**Status labels.** VERIFIED: read on the data owner's own page or in the paper itself. OUR-MEASUREMENT: measured by us (a saved file is named where one exists). SECONDARY: only a review or blog says so. UNVERIFIED: could not be confirmed; do not rely on it.

**How pages were read.** Most pages were fetched directly. The SEC site, the Tiingo price page and the LoPucki conditions page were read through the session's web reader, which returned quotes; those rows say "via reader". Two SEC documents were read from the copies the reader saved.

**Scope.** A measurement speaks only for what it tested. The note column gives that scope.

## A. Our own measurements

| # | Claim | Source | Status | Note on scope |
|---|---|---|---|---|
| A1 | Alpaca's consolidated (SIP) daily bars returned bars for 20 of 20 selected symbols: 10 asked for 2017-06-01, 10 for 2022-06-01 | `research/stock-signals/forward-check/_source_pilot.json`, `sip_followup.delisted` | OUR-MEASUREMENT | Two dates, hand-picked symbols, no 2025 or 2026 death; identities and delisting dates not independently checked; CTL was a rename (A12). Supports a larger test, not a coverage claim |
| A2 | Alpaca's default single-exchange (IEX) feed returned 10 of the same 20 | Same file, `round2.alpaca.delisted` | OUR-MEASUREMENT | None of the 2017 symbols, all of the 2022 symbols |
| A3 | Yahoo's bulk download returned none of the 20 | Same file, `round2.yahoo.delisted` | OUR-MEASUREMENT | An empty Yahoo answer can come from a failed request |
| A4 | SIP and Yahoo daily returns agree within 0.5 percentage points for 619 of 619 matched symbols | Same file, `sip_followup.sip_vs_yahoo` | OUR-MEASUREMENT | One daily price change only (2026-11-03 to 2026-11-04), survivors only |
| A5 | SIP returned 6,974 of 7,440 listed symbols for 2026-11-25 (93.74%); 466 missing | Same file, `sip_followup.listing_coverage` | OUR-MEASUREMENT | One day; the 466 were not classified in that follow-up |
| A6 | Yahoo's free method returned shares outstanding for 19 of 20 sampled stocks | Same file, `round2.yahoo_shares` | OUR-MEASUREMENT | First 20 symbols alphabetically, one run |
| A7 | The frozen Yahoo copy's closes for 2026-11-04 match Yahoo for 133 of 623 symbols (622 of 623 for 2026-11-03) | Same file, `sip_followup.yahoo_frozen_close_checks` | OUR-MEASUREMENT | An incomplete snapshot is plausible, not proven |
| A8 | Our CRSP copy has stock number, date, share code, exchange code, price, return, shares outstanding and the whole-market return; no volume, high, low, quotes or delisting return | `sql/kaggle_schema.sql` line 22; `docs/database-inventory-2026-11-26.md` | OUR-MEASUREMENT | Schema file read; database not queried |
| A9 | The held Gu–Kelly–Xiu CSV is 3,836,202,174 bytes with 97 columns (two keys, an industry code, 94 measures); `dolvol`, `turn`, `std_dolvol`, `std_turn`, `zerotrade`, `ill` and `baspread` are all present | `datashare.csv` in the 2026-11-22 exploration folder on the data drive | OUR-MEASUREMENT | Size and header inspected today; contents not read |
| A10 | That file has 4,117,300 rows, 32,793 stock numbers of which 25,236 are in our CRSP copy, 1957 to 2021, delays already applied | Exploration audit `README.md` in the same folder (2026-11-22) | OUR-MEASUREMENT | From the earlier audit; not recounted today |
| A11 | The Stooq files we examined contain survivors only, with prices already adjusted for later splits and dividends | `docs/database-inventory-2026-11-26.md` | OUR-MEASUREMENT | The examined copy only; says nothing about Stooq's current site |
| A12 | Alpaca corporate-action records for the 20 selected symbols. Final merger terms for 8 securities: ATVI $95, CERN $95, NLSN $28, TWTR $54.20 (effective 2022-10-28), TIF $131.50; per acquired share PXD 2.3234 XOM, ETFC 1.0432 MS, XLNX 1.7234 AMD. Worthless removal for 2: SIVBQ 2024-11-08, SAVEQ 2025-03-18. Rename: CTL to LUMN 2020-09-18. Unresolved, no matched final outcome: AET, MON, CELG, RTN, VIAB, DPS, FRC, SBNY, BBBY | Ten read-only requests through the project's Alpaca connection | OUR-MEASUREMENT | Raw answers not saved. Counts are outcomes of particular securities, not symbol hits. They do not show what share of all mergers Alpaca covers |
| A13 | A request for 1990-01-01 to 2019-12-31 returned no cash mergers, no stock-and-cash mergers and no worthless removals; it returned 39 share-for-share mergers, all with fund-style symbols, the earliest DHLCX into DHLAX on 2001-09-25 | Same requests | OUR-MEASUREMENT | Corrects the first version, which said merger rows began on 2020-02-27 |
| A14 | The earliest cash merger in a request for 2020-01-01 to 2020-05-15 was JMEI on 2020-04-14 | Same requests | OUR-MEASUREMENT | Eleven cash mergers in that window; none dated before 2020-04-14 |
| A15 | BBBY returned records for a different security: renames BYON to BBBY (2025-08-29) and BBBY to NXH (2026-08-17), and two records for one merger of TBHC into BBBY (2026-04-02 and 2026-04-06) | Same requests | OUR-MEASUREMENT | Shows symbol reuse and duplicate records for one event |
| A16 | Alpaca returns both sides of a deal: PXD is the buyer of PE (2021-01-12) and the acquired company in the XOM deal (2024-05-03) | Same requests | OUR-MEASUREMENT | A collector must keep the security identifier, deal role, effective date and terms |
| A17 | Cash-dividend rows: ATVI from 2016-03-28, PXD from 2016-03-29; rows before 2020 have an empty security identifier | Same requests | OUR-MEASUREMENT | The request began at 2016-01-01, so earlier dates were not tested; two symbols only |
| A18 | Our filing work found a checked removal notice for 88 of 141 held dead stocks, plus 15 matched by company name only (103 in all); in 2020 to 2024 both sets are the same 17 of 24 | `research/stock-signals/dead-stock-payout-rerun/2026-11-24-dead-stock-payout-rerun.md`; `research/stock-signals/dead-stock-data-integrity/phase-3/2026-11-24-dead-stock-open-cases.md` | OUR-MEASUREMENT | Reports read today; the 15 name-only matches are leads, not checked identities |
| A19 | One scripted request to Stooq was refused ("requires JavaScript to verify your browser") | https://stooq.com/db/h/ | OUR-MEASUREMENT | One request, one page |
| A20 | The simulator accepts one loss fraction between 0 and 1 for every ended stock | `src/ggTrader/lab/wfo/run.py`, documented at line 557, checked at line 568 | OUR-MEASUREMENT | Code read today |
| A21 | `sec.index_entries` stores `date_filed` as a date, with no time of day | `sql/consolidation_schema.sql` line 51 | OUR-MEASUREMENT | Schema file read |

## B. Prices and corporate actions (gaps 3 and 6)

| # | Claim | Source URL | Status | Note |
|---|---|---|---|---|
| B1 | Alpaca's Basic plan is free; history "Since 2016"; "Historical API calls 200 / min"; limitation "latest 15 minutes" | https://docs.alpaca.markets/us/docs/about-market-data-api | VERIFIED | |
| B2 | "For historical queries, the end parameter must be at least 15 minutes old to query SIP data without a subscription" | https://docs.alpaca.markets/us/docs/market-data-faq | VERIFIED | Consistent with A1 |
| B3 | A second Alpaca page says IEX "is the only feed that can be used without a subscription" | https://docs.alpaca.markets/us/docs/historical-stock-data-1 | VERIFIED | Conflicts with B2; A1 agrees with B2 |
| B4 | Market data for off-exchange (OTC) symbols needs a special subscription | https://docs.alpaca.markets/us/docs/market-data-faq | VERIFIED | |
| B5 | Alpaca's corporate-actions endpoint lists cash mergers, stock mergers, stock-and-cash mergers, worthless removals, name changes, cash and stock dividends, splits and spin-offs; it warns of delays; up to 1,000 rows a page | https://docs.alpaca.markets/reference/corporateactions-1.md | VERIFIED | Page does not state history depth or plan |
| B6 | Alpaca's terms allow keeping and sharing local copies of its answers | https://files.alpaca.markets/disclosures/library/TermsAndConditions.pdf | UNVERIFIED | The saved copy mentions the free Basic plan; no wording on storage was found. Settle before plan step 1 |
| B7 | Massive's free Basic tier allows 5 requests a minute per asset class | https://massive.com/knowledge-base/article/what-is-the-request-limit-for-massives-restful-apis | VERIFIED | |
| B8 | Massive's ticker list has an `active` filter and a `delisted_utc` field, is included in the free plan, with 2 years of history there | https://massive.com/docs/rest/stocks/tickers/all-tickers.md | VERIFIED | |
| B9 | Massive's daily bars on the free plan are end-of-day, 2 years, split-adjusted by default | https://massive.com/docs/rest/stocks/aggregates/custom-bars.md | VERIFIED | |
| B10 | Massive's grouped daily answer (every US stock for one date in one request) is included in the free plan | https://massive.com/docs/rest/stocks/aggregates/daily-market-summary.md | VERIFIED | A request-and-answer service, not Massive's separate bulk-file product |
| B11 | Massive's free plan returns history for delisted securities | none | UNVERIFIED | Unresolved: not measured; no account. Input C's "no" came from a third-party note |
| B12 | Massive's data terms, section 1: a licence "to access, download, store and use" the information "solely for your own personal, non-business and non-commercial use", which "includes your own research"; no sharing. Section 8: when the licence to any information ends (the plan or purchase ends, the account or agreement is terminated, or a provider requires it), it must be deleted "promptly, and in any event within thirty (30) days" | https://massive.com/legal/market-data-terms-of-service | VERIFIED | Read directly in this revision |
| B13 | Massive's free plan needs no payment card | none | UNVERIFIED | Not checked |
| B14 | Alpha Vantage's free limit is 25 requests a day | https://www.alphavantage.co/premium/ | VERIFIED | |
| B15 | Alpha Vantage `LISTING_STATUS` returns active or delisted US stocks and funds for any date later than 2010-01-01 | https://www.alphavantage.co/documentation/ | VERIFIED | Needs a free key |
| B16 | Alpha Vantage free daily prices return only the latest 100 points; full history and adjusted daily prices are paid | https://www.alphavantage.co/documentation/ | VERIFIED | |
| B17 | Tiingo's free plan: 500 symbols a month, 50 requests an hour, 1,000 a day, 1 GB a month, "Internal Use Only" | https://www.tiingo.com/about/pricing (via reader) | VERIFIED | A direct scripted read returned an empty page |
| B18 | Tiingo keeps delisted tickers | https://www.tiingo.com/documentation/end-of-day (via reader) | UNVERIFIED | The page does not say so |
| B19 | Nasdaq daily list, Nasdaq Data Link free sets, Wikipedia lists, old off-exchange price archives | none | UNVERIFIED | Not checked today |

## C. SEC filings and delisting outcomes (gap 1)

| # | Claim | Source URL | Status | Note |
|---|---|---|---|---|
| C1 | Full-text search covers "all EDGAR filings submitted electronically since 2001", attachments included | https://www.sec.gov/edgar/search/efts-faq.html (via reader) | VERIFIED | |
| C2 | "Current max request rate: 10 requests/second"; declare a user agent | https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data (via reader) | VERIFIED | |
| C3 | "Indexes to all public filings are available from 1994Q3 through the present" | Same page (via reader) | VERIFIED | We hold lists from 1999-01-04; 1994 Q3 to 1998 Q4 is 18 quarters |
| C4 | The phase-in to required electronic filing "will be complete on May 6, 1996"; from that date "all domestic registrants not previously phased in" must file electronically | https://www.govinfo.gov/content/pkg/FR-1996-03-27/html/96-7336.htm (SEC Release 34-36997, 61 FR 13544) | VERIFIED | Answers a different question from C3: when filing became required, not when the lists begin. The 1993 start date of the phase-in was not checked |
| C5 | Mandatory electronic Form 25 from 2006-04-24; exchanges file type 25-NSE, issuers type 25 | https://www.sec.gov/files/rules/final/34-52029.pdf (saved copy read) | VERIFIED | Published 2005-07-22 as 70 FR 42456 (https://www.federalregister.gov/api/v1/documents/05-14229.json) |
| C6 | LoPucki bankruptcy table: large public companies filing since 1979-10-01; current to December 2022; no longer updated; cases table free | https://lopucki.law.ufl.edu/index.php | VERIFIED | |
| C7 | LoPucki conditions: the source must be acknowledged; copyright is claimed in the selection and organisation | https://lopucki.law.ufl.edu/conditions_of_use.php (via reader) | VERIFIED | Supports attribution and copyright only |
| C8 | The download is a zip of 2,938,544 bytes holding a CSV, a spreadsheet, `Protocols.pdf`, a user's manual and two other files | https://lopucki.law.ufl.edu/download_cases_table.php | VERIFIED | Downloaded and listed in this revision; the CSV's rows were not read |
| C9 | Field `DistribEquity`: "Dollar value, NOT in millions, as of the effective date of the plan, of the distributions to equity holders. Equity holders include the holders of common and preferred stock"; an amount is reported only if the disclosure statement gives amounts for all substantial equity classes; "Field is partially complete" | `Protocols.pdf` in that zip, page 20 | VERIFIED | Common and preferred combined; an empty value is not a zero; does not prove a total loss for common stock. Use it to pick cases for reading the plan |
| C10 | FINRA's off-exchange daily list is available "from November 17, 2014 to present" and covers deletions, bankruptcies, dividends and splits | https://www.finra.org/sites/default/files/OTCE_Daily_List_User_Guide.pdf | VERIFIED | |
| C11 | FINRA's download specification describes pipe-delimited daily-list text files by date (example day 11/17/2014) from `download.finratraqs.org`; equity file downloads need an account, password and client certificate | https://www.finra.org/sites/default/files/ORFAPIv10docx.pdf | VERIFIED | The text files exist; open access to them is UNVERIFIED. Whether this is the current version of the specification was not checked |
| C12 | FINRA's rate limits and terms for local copies | https://developer.finra.org/docs | UNVERIFIED | The page lists an "OTC Daily List" dataset; limits and terms not found |
| C13 | Richard Price's page offers code, not data, and the code "replaces missing delisting returns with the average delisting return of similar delistings, rather than a single replacement value" | https://sites.google.com/site/richardaprice3/research/delistings | VERIFIED | |

## D. Volume, costs and company measures (gaps 2 and 4)

| # | Claim | Source URL | Status | Note |
|---|---|---|---|---|
| D1 | Spread file: "monthly estimates of the effective bid-ask spread for each stock in the CRSP U.S. Stock database"; data under CC BY 4.0 | https://github.com/eguidotti/bidask | VERIFIED | |
| D2 | Spread file: one `data.csv` of 575,232,124 bytes, unrestricted, released 2024-08-14; each stock-month "up to December 2021"; stock number given as an MD5 hash; negative estimates flagged; missing values in the main column filled by a matching procedure | https://doi.org/10.7910/DVN/YAY4H6 (record and its README) | VERIFIED | |
| D3 | First year covered by the spread file | none | UNVERIFIED | Not stated in the README |
| D4 | Open Source Asset Pricing: October 2026 release, most data to December 2025, "No account is needed", 26 of 212 predictors revised | https://www.openassetpricing.com/data/ | VERIFIED | |
| D5 | Its stock-level predictor file has 209 predictors by CRSP stock number and month, 1.9 GB, CC BY 4.0; three of the 212 predictors (`Price`, `Size`, `STreversal`) are omitted. `BidAskTAQ` is omitted from the separate file of comparison signals, which holds 113 of them | https://huggingface.co/datasets/OpenSourceAP/CrossSection | VERIFIED | The omitted items need a university data account |
| D6 | The predictor list includes `BidAskSpread`, `Illiquidity`, `DolVol`, `ShareVol`, `VolMkt`, `VolSD`, `std_turn`, `zerotrade1M/6M/12M` | https://raw.githubusercontent.com/OpenSourceAP/CrossSection/master/SignalDoc.csv | VERIFIED | First data year per measure not checked |
| D7 | The Gu–Kelly–Xiu data are posted free by the author ("Empirical Data (UPDATED June 2021)", `datashare.zip`) | https://dachxiu.chicagobooth.edu/ | VERIFIED | Our copy came through a Kaggle folder; not compared with the author's file |
| D8 | Exact definitions, units, reference month and licence of the Gu–Kelly–Xiu columns | none | UNVERIFIED | Validate `dolvol` before use |
| D9 | Both academic files are built from later-corrected accounts, not first prints | none | UNVERIFIED | My caution; not checked |
| D10 | Chen and Velikov's low-frequency spread data are posted on Andrew Chen's site | https://sites.google.com/site/chenandrewy/Data | UNVERIFIED | Not listed on the page read |
| D11 | Low-frequency spread estimates run 25 to 50 basis points too high after 2001 | none | UNVERIFIED | From input A only |
| D12 | SEC financial statement data sets run 2009 Q1 to 2026 Q3, "as filed" | https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets (via reader) | VERIFIED | |
| D13 | Their submissions table has `filed` (date) and `accepted` (date and time) | https://www.sec.gov/files/financial-statement-data-sets.pdf (saved copy read) | VERIFIED | Our own filing-list table has a date only (A21) |
| D14 | The SEC says "it is possible inaccuracies or other errors were introduced into the data sets during the process of extracting the data and compiling the data sets" | Same document | VERIFIED | |
| D15 | The fuller statement-and-notes sets run to October 2026; "Prior to November 2020, the data sets were updated quarterly", monthly since | https://www.sec.gov/data-research/sec-markets-data/financial-statement-notes-data-sets (via reader) | VERIFIED | Input C's "October 2025" is wrong |
| D16 | SEC data interfaces need no key; bulk company-facts and submissions files are rebuilt nightly; "frames" give one fact per company for a calendar period | https://www.sec.gov/search-filings/edgar-application-programming-interfaces (via reader) | VERIFIED | |
| D17 | Dates on which large, mid-size and small companies had to start XBRL tagging (2009, 2010, 2011) | none | UNVERIFIED | From input A only |

## E. Comparison index (gap 5)

| # | Claim | Source URL | Status | Note |
|---|---|---|---|---|
| E1 | French's market return is the size-weighted return of all US-incorporated common stocks on the NYSE, AMEX and Nasdaq, less the one-month Treasury bill rate; daily 1926-07-01 to 2026-09-30 | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html | VERIFIED | Add the bill return back each day before compounding. A related CRSP-based series, so a consistency check, not independent proof |
| E2 | Licence terms for French's files | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html | UNVERIFIED | No licence text found on the page |
| E3 | Vanguard 500 Index Fund launched on 1976-08-31 as First Index Investment Trust, "the first index fund for individual investors" | https://corporate.vanguard.com/content/corporatesite/us/en/corp/articles/50-years-50-facts-indexing-since-1976.html | VERIFIED | |
| E4 | Its starting yearly fee was 0.43%; $10,000 at launch grew to more than $2.4 million | none | UNVERIFIED | From input A; not seen in what I read |
| E5 | A free daily price and distribution history for that fund back to 1976 | none | UNVERIFIED | Not found |
| E6 | Vanguard Extended Market Index Fund Investor Shares began on 1987-12-21 | https://investor.vanguard.com/investment-products/mutual-funds/profile/vexmx | VERIFIED | Read from the page's data. Corrects the first version's "only an S&P 500 fund until 1992". What the fund held then was not checked |
| E7 | Vanguard Total Stock Market Index Fund Investor Shares began on 1992-04-27 | https://investor.vanguard.com/investment-products/mutual-funds/profile/vtsmx | VERIFIED | Read from the page's data |
| E8 | Shiller's series is monthly from January 1871 and "Stock price data are monthly averages of daily closing prices" | https://shillerdata.com/ | VERIFIED | |

## F. Published delisting values (section 6 of the report)

| # | Claim | Source URL | Status | Note |
|---|---|---|---|---|
| F1 | Shumway (1997), Table V: line 1, original CRSP, 120 stocks (11.7%), average −41.6%; line 2, new off-exchange prices, 577, −23.0%; line 3, 84 worthless, −100%; line 4, 661 new observations, −32.7% | https://www.tylergshumway.org/Shumway-DelistingBiasCRSP-1997.pdf | VERIFIED | NYSE and AMEX performance removals since 1962, 1993 CRSP files |
| F2 | Same table, line 5: 734 stocks (71.3% of the 1,029), average −29.9%, standard deviation 48.9, minimum −100.0, median −31.3, maximum 315.9 | Same | VERIFIED | |
| F3 | Shumway's conclusion: test with "returns of -0.3 replacing the missing performance delisting returns"; an upper bound assumes −1 for every performance-related delisting | Same | VERIFIED | |
| F4 | Table I, NYSE and AMEX 1962 to 1993: mergers 2,171 stocks, 98.9% with a return, average +1.94%; "Exchange" (codes 300 to 390) 332, −0.74%; liquidations 134, 31.3%, +1.00%; codes 501 to 519, 84, −2.09%; performance 1,029, 11.7%, −41.56%; all 3,750 | Same | VERIFIED | What the two exchange-related groups mean was not checked beyond the table's labels |
| F5 | Table I, Nasdaq: mergers 2,020, +2.31%; "Exchange" 327, +2.29%; liquidations 137, −11.10%; codes 501 to 519, 1,388, +1.36%; performance 3,750 with none recorded; all 7,622 | Same | VERIFIED | |
| F6 | Shumway and Warther (1999): "a corrected return of −55 percent for missing performance-related delisting returns corrects the bias" | https://ideas.repec.org/a/bla/jfinan/v54y1999i6p2361-2379.html | VERIFIED | Abstract only; the paper itself refused the read (403) at two addresses |
| F7 | Shumway and Warther recovered 63% of missing returns; the Nasdaq bias is 4.7 times the NYSE and AMEX one | none | UNVERIFIED | From input A |
| F8 | Beaver, McNichols and Price (2007): their table of replacement values; deep-value return falling from 30.1% to 24.6% | none | UNVERIFIED | Paper refused the read (403); the second figure is SECONDARY in input A |
| F9 | Hou, Xue and Zhang: missing delisting returns replaced by "the mean of available delisting returns of the same delisting type and stock exchange in the prior 60 months"; "little impact" on their results | https://www.nber.org/system/files/working_papers/w23394/w23394.pdf | VERIFIED | Working-paper version |
| F10 | "Rewriting CRSP's History": "CRSP does not set missing delisting returns to -30% to adjust for a delisting bias" | https://jfqa.org/wp-content/uploads/2026/02/26501_Rewriting_CRSP_History.pdf | VERIFIED | Input A's detail about codes 400 to 591 was not checked |
| F11 | "Lys & Druck (1998)" and "Johnson & Zhao" as delisting papers | none | UNVERIFIED | Not used anywhere in the report |
| F12 | Simple standard error of Shumway's average: 48.9 ÷ √734 = 1.805 points | Arithmetic on F2 | VERIFIED inputs | My arithmetic, not a published figure. Describes variation inside the recovered sample, not uncertainty about the 28.7% never recovered |
| F13 | Three-category scenario. NYSE and AMEX: (2,171 × 1.94% + 134 × 1.00% + 1,029 × −30%) ÷ 3,334 = −7.956%. Nasdaq: (2,020 × 2.31% + 137 × −11.10% + 3,750 × −55%) ÷ 5,907 = −34.384% | Arithmetic on F4, F5, F3 and F6 | VERIFIED inputs | My arithmetic, not a published value. Counts and category averages are Shumway (1997); −55% is Shumway and Warther (1999). Assumes the mix of exits in data ending 1993 |
| F14 | Adding the two exchange-related groups at their reported averages: −7.19% (over 3,750) and −26.30% (over 7,622) | Arithmetic on F4, F5, F3 and F6 | VERIFIED inputs | My arithmetic, not a published value |
| F15 | Applying −30% or −55% to every unclassified exit is supported by the papers | none | UNVERIFIED | It is an extra assumption, not a published rule: the published values describe removals for poor performance only |
