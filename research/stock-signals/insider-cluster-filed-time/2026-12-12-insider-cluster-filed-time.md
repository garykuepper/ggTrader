# Insider cluster buying after Form 4 acceptance

**Classification** Internal quantitative research

**Date** December 12, 2026 Pacific time

**Audience** ggTrader research and project owner

## 1. Summary

The registered rule is **not scored**. From January 2, 2015 through December 31,
2024, the live Form 4 table and SEC bulk acceptance clocks yielded 343 clusters
in stocks that belonged to the S&P 500 on the acceptance date. Both price tapes
had a series for 335 clusters and the exact entry open for 333. The date and
position rules left 146 possible entries before checking funding. Any return
comparison on these dates would be a re-score on dates used in the earlier
study. [Registered rule](2026-12-12-insider-cluster-filed-time-brief.md),
[raw data checks and event records](_event_coverage.json).

## 2. Annual event coverage

The year is the Eastern calendar year in which the third insider's filing was
accepted. A price series has a positive close somewhere in the study window.
An entry open is a finite, positive opening price on the exact scheduled
session. The two tapes agreed event by event on both measures. The last column
also applies the full holding period, one active position per issuer and ten
positions in total. It makes no use of price changes or available account cash.

| Acceptance year | Clusters | Series on both tapes | Entry open on both tapes | Possible entries |
|---|---:|---:|---:|---:|
| 2015 | 35 | 35 | 35 | 15 |
| 2016 | 31 | 29 | 29 | 15 |
| 2017 | 31 | 30 | 29 | 13 |
| 2018 | 35 | 35 | 34 | 17 |
| 2019 | 44 | 42 | 42 | 17 |
| 2020 | 41 | 40 | 40 | 14 |
| 2021 | 30 | 29 | 29 | 15 |
| 2022 | 34 | 33 | 33 | 16 |
| 2023 | 40 | 40 | 40 | 18 |
| 2024 | 22 | 22 | 22 | 6 |
| **Total** | **343** | **335** | **333** | **146** |

The missing series affected five CTL and three BLL events. The two ARNC events
had closes in the window and no price on the required opening date. Seven holds
would have exceeded the end date, 126 signals came while the issuer was already
held, and 54 came while the ten positions were occupied. Both sources had a
positive SPY open and close for all 2,516 regular sessions. All 146 possible
entries had the required exit close. [Raw price and calendar checks](_event_coverage.json).

Combined release 1 marked five clusters under three symbols whose price series
later ended and had no successor in that release. Both tapes had a price series
for those five. ARNC accounted for two and had no usable opening price for
either. BHGE had one and was excluded by the cap. WBD had two, with one possible
entry and one repeat while held. No possible entry reached an early ended-stock
exit. An ended-series marker records where that ticker's series stops.
It does not establish that the issuer failed. Old tickers, successor tickers and
corporate events still need independent identity reconciliation. The brief fixes
a zero-recovery assumption if a held stock stops trading under the lab rule.
[Raw ended-span flags](_event_coverage.json),
[examples of rename gaps](../feasibility/2026-11-02-free-data-stock-feasibility.md).

## 3. Purchase flags and clock exclusions

The live query selected 16,998 code-P rows. It bounded both dates, rejected
trade-after-filing dates and allowed the recorded filing date up to January 7,
2025 so newer filing-date labels could not hide an acceptance within the study.
The last returned filing-date label was January 3, 2025. Of the 16,998 rows, 59
failed the purchase or identity screen, 10 had conflicting bulk clocks, and
16,929 had an unambiguous match. Constructing events with the earliest conflicting
clock solely to count potential losses added zero S&P 500 clusters. With valid
clocks and before the index check, 471 clusters fell in the window. Applying the
membership list removed 128. [Read-only query](code/insider_filing_inputs.py),
[raw filter counts](_event_coverage.json).

The 16,939 rows after the purchase and identity screen had 4 stored true
checkbox values, 16,935 false values and zero database nulls, meaning explicitly
empty cells. The historical loader also stored an absent checkbox as false.
The registered rule omits flagged trades and retains rows whose plan status
is unknown, so missing flags directly excluded zero clusters. In a coverage
check, setting aside filings with stored null or pre-April 2023 false flags
would have removed 295 of the registered rule's clusters and left 48. The
screen identified 13,795 rows with that uncertainty. The exact number of
absent checkboxes across all years cannot be recovered from the stored flag.
[Checkbox evidence](../../audits/event-timing/2026-10-21-event-timing-audit.md#insider-cluster-buying-form-4),
[raw counts](_event_coverage.json).

## 4. Time from trade to first eligible open

Trade dates have no time of day, so the first two rows use differences between
Eastern calendar dates. The 90th percentile is the value at or below which
90% of recorded gaps fall.

| Gap across the 343 clusters | Shortest | Median | 90th percentile | Longest |
|---|---:|---:|---:|---:|
| Third disclosed insider's trade to acceptance, calendar days | 0 | 3 | 7 | 1,532 |
| Third disclosed insider's trade to scheduled entry, calendar days | 1 | 5 | 8 | 1,533 |
| Acceptance to scheduled entry, hours | 0.0331 | 16.88 | 64.98 | 93.51 |

The longest gap came from a TransDigm filing accepted on May 9, 2024 Eastern
time that reported a purchase dated February 28, 2020. The original filing
confirmed the trade date and acceptance second. The earliest, middle and
latest event samples also agreed to the second. All four original SEC
requests returned HTTP 200. For a separate comparison using copied
header readings from the prior diagnostic, the bulk clocks agreed to the
second on all 22 readings within the pinned window. The raw evidence records
the source and clock for each check. [TransDigm filing](https://www.sec.gov/Archives/edgar/data/1260221/000095017024057374/0000950170-24-057374.txt),
[prior header readings](../../audits/event-timing/_insider_acceptance_diagnostic.json),
[raw clock checks](_event_coverage.json).

One possible entry, SYF on July 31, 2018, sits 119 seconds after acceptance.
The SEC reports that posting commonly follows acceptance by one to three
minutes, without a guaranteed delay. The recorded acceptance time alone cannot
show that the order could have used the scheduled opening price. Event-level
dissemination remains unverified, including for that entry.
[SEC publication timing](https://www.sec.gov/about/webmaster-frequently-asked-questions),
[raw event timing](_event_coverage.json).

## 5. Scope of the evidence

The measured results establish input coverage for the registered code-P rule.
Code P includes private purchases, and the database retains only one reporting
owner per filing. Source checks still need to establish which purchases were
open-market, whether related entities are being counted as independent insiders,
whether the price series identify the correct securities through ticker changes,
and whether the execution prices and distributions support the tax method.
Historical return scoring remains outside this study's current work.
[Source inventory](../../audits/event-timing/2026-10-22-event-evidence-resolution-workbook.md),
[registered rule](2026-12-12-insider-cluster-filed-time-brief.md).
