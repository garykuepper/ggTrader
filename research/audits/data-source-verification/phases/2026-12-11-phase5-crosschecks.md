# Data source verification Phase 5 (Cross-checks)

**Date** 2026-12-11 UTC

## Held files

The retained monthly U.S. Fama–French factors and the December 11 publisher
copy share 1,202 months from July 1926 through August 2026. Three factor
series changed on shared months. The risk-free rate agreed at the files'
published precision. [Raw comparison](../_phase5_held_crosschecks.json),
[Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

| Series | Months with different values | Largest gap in percentage points | First changed month |
|---|---:|---:|---|
| U.S. market excess return | 80 | 1.00 | 1974-04 |
| Small stocks minus big stocks | 164 | 0.48 | 1973-07 |
| High book-to-market minus low book-to-market | 196 | 0.71 | 1973-07 |
| Risk-free rate | 0 | 0.00 | None |

The two copies share the same publisher. Their differences document changes
between releases and support keeping the file fingerprint with any result.
Historical availability for a given month still requires a vintage showing
what the publisher had released by the decision date. The library retains
annual historical archives for its U.S. monthly factors. [Archive page](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors_archive.html).

The held Open Source Asset Pricing file lacks a size column. The planned
comparison with CRSP price times shares cannot run on that release.
[Held predictor check](2026-12-10-phase2-held-data.md#2-osap-predictor-availability).

## Named stock exits

The audit looked for 11 historical companies in the retained Finzdata and
Quandl WIKI files and the saved Stooq U.S. file index. A ticker is the short
symbol under which a stock trades. The final date for that ticker must fall
in the company's exit year to count as consistent with coverage through the
exit. A ticker ending earlier may still cover dates before the exit.
[All probe outcomes and observed dates](../_phase5_held_crosschecks.json).

| Source | Ticker and exit year agree | Other observed tickers with unresolved identity or exit coverage |
|---|---|---|
| Finzdata prices | Wyeth, October 15, 2009 | WM |
| Finzdata company list | Wyeth, October 15, 2009 | WM |
| Quandl WIKI | RadioShack, February 2, 2015 | BBBY, FRC, SIVB, WM |
| Saved Stooq U.S. file index | None | WM |

The first pass counted some ticker matches whose dates differed from the
company's exit year. The rerun records those sightings separately. The
exchange suspended RadioShack on February 2, 2015. Wyeth's October 2009
exit followed its merger with Pfizer. The exchange suspended Washington Mutual
in September 2008, outside the last observed year for WM in all four inputs.
[First pass](_phase5_held_before_exit_year_check.json),
[RadioShack exchange release](https://ir.theice.com/press/news-details/2015/NYSE-to-Suspend-Trading-Immediately-in-RadioShack-Corporation-and-Commence-Delisting-Proceedings/default.aspx),
[Wyeth filing](https://www.sec.gov/divisions/corpfin/cf-noaction/2009/wyeth110409-12h3-incoming.pdf#page=2),
[Washington Mutual exchange notice](https://www.sec.gov/Archives/edgar/data/876661/000087666108000444/ruleprovisionnotice.htm).

## Held filings and index changes

Five SEC filing-detail clocks match the held submission times within 15
seconds. The retained API UTC clock strings are ten hours later than the page
clock strings in all five cases. The cause remains unresolved. These are
acceptance clocks, and public dissemination times remain unverified. Five index events match four dated announcements. In the frozen
membership fixture, SOLV and GEV first appear two sessions and one session
after their respective announced effective dates. The comparison covers that
fixture and those announcements. [Held timing checks](2026-12-10-phase2-publication-date-supplement.md).

## Compare the three-month volatility index and weekly financial conditions

Cboe and Yahoo both supply 4,334 daily VIX3M closes from September 18, 2009
through December 10, 2026. Twelve differ by more than 0.00001 index points.
The largest gap is 1.05 points on October 15, 2014. Both series describe the
same underlying Cboe index. The comparison checks agreement across the two
delivery sources, while their common index origin limits independence.
[Phase 3 values and limits](2026-12-11-phase3-partial-leads.md#3-availability-and-revision-checks).

The held Chicago Fed download has 2,886 shared weeks with the current FRED
series through April 24, 2026. The publisher and current mirror differ on
2,808 NFCI and 2,783 ANFCI values at the stated tolerance. The older Chicago
file matches the April 29, 2026 ALFRED archives for both series. The early
release comparison below checks dates and values at the start of the official
vintage archive. [Phase 3 weekly comparisons](2026-12-11-phase3-partial-leads.md#3-availability-and-revision-checks).

## Chicago Fed financial conditions release dates

ALFRED returned five archived releases of the Chicago Fed National Financial
Conditions Index (NFCI) between May 25 and June 22, 2011. The May 24 request
returned HTTP 404. The St. Louis Fed dates the first official vintage to
May 25, 2011. A vintage is the set of values published on a particular date.
[Archived releases](https://alfred.stlouisfed.org/series/downloaddata?seid=NFCI),
[St. Louis Fed working paper, section 2](https://s3.amazonaws.com/real.stlouisfed.org/wp/2022/2022-003.pdf#page=6).

The latest available observation in each of the five releases differs from
the current FRED value for that week. The largest absolute gap is 0.033 index
units. Two releases share the same latest observation week. This establishes
that those archived values can be dated and that the current file would
supply different values on all five sampled release dates. The comparison
covers NFCI. The related ANFCI series needs its own timing evidence.
[Five event rows](../pit_events.csv), [download and comparison evidence](../_phase5_nfci_vintages.json),
[current FRED series](https://fred.stlouisfed.org/series/NFCI).

## Peru GDP duplicate rows and GDELT export timestamps

The two retained Peru GDP panels have 3,131 exact repeat rows in the monthly
file and 2,885 in the quarterly file. Counting one copy of each full row
leaves 3,293 monthly and 3,047 quarterly industry-and-vintage keys. No key
has conflicting values in these two panels. A reader can discard exact copies
after checking the file fingerprint. The dates these vintages first became
public remain unverified. [Row comparison](../_phase5_lead_crosschecks.json),
[dataset deposit](https://zenodo.org/records/18099975).

The 96 GDELT exports for November 2, 2026 contain 103,574 distinct event IDs.
Every recorded `DATEADDED` value matches its file's 15-minute export label.
For 1,878 events the event date precedes the export day. These fields identify
the export used for the sample. First-publication times and repetitions across
other days still require evidence. [Event comparison](../_phase5_lead_crosschecks.json),
[GDELT field documentation](https://data.gdeltproject.org/documentation/GDELT-Event_Codebook-V2.0.pdf#page=2).

## FOMC statement clocks and the free equity sample

Five selected San Francisco Fed statement timestamps match the Federal Reserve
Board's release times at 14:00 Eastern daylight time. The workbook README
defines `date_time` in Eastern Time. The check decoded the Excel date and
`date_time` fields in the Statements sheet and manually matched those five
rows to the dated Board releases. The combined event CSV uses
`archived_value` for the release reference and `current_value` for the
workbook clock on these rows. This establishes the Federal Open Market
Committee (FOMC) announcement clock for the sample. The workbook's
market-surprise values and investable country-ETF prices still need a direct
comparison. [Workbook rows and clock comparison](../_phase5_retry_crosschecks.json),
[March 16, 2022](https://www.federalreserve.gov/newsevents/pressreleases/monetary20220316a.htm),
[June 15, 2022](https://www.federalreserve.gov/newsevents/pressreleases/monetary20220615a.htm),
[September 21, 2022](https://www.federalreserve.gov/newsevents/pressreleases/monetary20220921a.htm),
[November 2, 2022](https://www.federalreserve.gov/newsevents/pressreleases/monetary20221102a.htm),
[March 22, 2023](https://www.federalreserve.gov/newsevents/pressreleases/monetary20230322a.htm).

The free MarketParquet file covers one session in 2026, after all 11 selected
exit periods. Only the Washington Mutual probe produced a ticker sighting
(`WM`), with no evidence that the row represents that company. All historical
exit determinations for this file remain unavailable. [Raw probe results](../_phase5_retry_crosschecks.json).

## Scope of outstanding comparisons

- The EIA workbook labels nearby futures positions as Contract 1 through
  Contract 4. TurtleTrader labels separate delivery contracts. Heating oil has
  overlapping date ranges. A price comparison needs the date-specific mapping
  from EIA position to delivery month. Natural gas has no second contract
  archive in the retained sample. [Futures profiles](2026-12-10-phase4-retries.md).
- The BIS bulk rates and bond panel still need release-date evidence for
  selected columns and countries or issuers. An independent bond-price check
  requires matched security identifiers and observations of trade prices.
  FRASER and FINRA supplied access instructions. [Retry evidence](2026-12-10-phase4-retries.md).
- The SEC request-day archive and the single N-PORT quarter establish file
  structure. Request dates and filing-period labels do not establish what
  investors could see at a specific time. The quarterly holdings and bond
  panel would need dated identifier maps for a stock-exit probe. [SEC profiles](2026-12-10-phase4-retries.md).
- No ticker-and-exit result is assigned to a PERMNO-only source, a filing
  index, a holdings snapshot, an ETF-only tape, a forward-only capture or a
  small options or EPS sample. A PERMNO is CRSP's security identifier. These
  records can support their stated measurements, but a stock-exit assessment
  would need the selected security's dated identity and an exit observation.
  The remaining historical ticker archives and database rows are listed in
  the inventory. Their audit scores reflect the held evidence, with historical
  identity still unresolved where the sample does not establish it.
  [Source inventory](../inventory.csv), [held evidence](2026-12-10-phase2-held-data.md).

The comparison work records the available checks and their limits. Gate 5
(Values trusted) covers the values and clocks checked for the named uses.
A future historical test still needs evidence across its entire decision
window. [Ten dated examples](../pit_events.csv), [cross-check catalogue](../_phase5_crosschecks.json).
