# Phase 2 (Held data checks): publication-date evidence supplement

**Date:** 2026-12-10. **Scope:** Task 6c of the consolidated audit plan. This
is a self-reviewed evidence supplement, not an independent review or a strategy
return test. It adds timing evidence to the [38-row register](held_source_availability.csv)
without changing the original [Phase 2 (Held data checks) closing table](2026-12-10-phase2-held-data.md#gate-2-held-data-known).

## Result and counting rule

The register preserves each original source, measurement, intended use, limit,
earliest-date statement and provisional verdict. Its additional evidence classes
are mutually exclusive:

| Strongest new evidence for this row | Rows | Meaning |
|---|---:|---|
| `local_capture` | 3 | First recorded local fetch or local session with bars, for the original stated local use |
| `scoped_example` | 3 | A matched, dated filing-acceptance, index-announcement or issuer-timetable example; each supports only the specific fields and records below |
| `unknown` | 32 | No matched, dated example establishing publication for the exact held source in this supplement |
| **Total** | **38** | |

**Source-wide first historical publication dates verified: 0 of 38.** The three
local-capture dates are 2026-11-24 for SEC load 4, 2026-11-25 for SEC load 5,
and 2026-11-30 for the first forward session with bars. These are local dates,
not the first dates when SEC filings, quotes or other underlying information
became public. The prior closing table considers those local dates sufficient
for their respective stated uses. Of its other **35** rows, **3** now have
scoped examples and **32** still lack a matched dated example. All **35** remain
unverified for the requested source-wide historical availability. The three
scoped examples do not themselves verify public availability by an intraday
trading cutoff; the SEC example verifies acceptance, not dissemination. Thus
Gate 2 (Held data known) remains open, and candidate 7 remains blocked.

`first_supported_sample_date` is the earliest date in the selected examples,
not proof that the value was first published then or that earlier records were
unavailable. `observation_label` is the date attached to an observation or
other label, not its release. An empty sample or local-capture date means none
was established here. The source-specific next action and original limits are
in the register. A retrospective “usable now” verdict is restricted to the
original stated use; it does not certify a point-in-time signal.

## SEC company submissions spot check

The selected held file is
`/media/thesix/ggTrader-data/market-data/kaggle/explore-2026-11-22/company-facts-2/submissions.csv`,
SHA-256 `8f56a6592663375551f80f05bdf2ff69d4db26d1362b7ffafc8e7b63c0e357b8`.
Its `adsh` is a numeric-looking string without leading zeros. For this check,
left-pad it to 18 digits and insert dashes after digits 10 and 12; then match
issuer CIK `0001133421`, form `10-K`, period and accession. The five Northrop
Grumman filings below are a convenience sample from the retained
[SEC inventory capture](../../event-timing/_insider_identity_inventory_acquisition.json),
not a random or source-wide sample. The captured API response was retrieved
2026-10-22 and its recorded SHA-256 is
`5ffdb48ff1025a815a3fefc28635e7eaef3ec24ffaf327055bbef59ff698ed2a`.

| Period end | Accession and SEC filing-detail page | Filing date | Held `accepted` | SEC detail `Accepted` | Retained API `acceptance` |
|---|---|---|---|---|---|
| 2020-12-31 | [0001133421-21-000006](https://www.sec.gov/Archives/edgar/data/1133421/000113342121000006/0001133421-21-000006-index.html) | 2021-01-28 | 06:37:00 | 06:36:59 | 2021-01-28T16:36:59.000Z |
| 2021-12-31 | [0001133421-22-000004](https://www.sec.gov/Archives/edgar/data/1133421/000113342122000004/0001133421-22-000004-index.htm) | 2022-01-27 | 06:39:00 | 06:39:15 | 2022-01-27T16:39:15.000Z |
| 2022-12-31 | [0001133421-23-000006](https://www.sec.gov/Archives/edgar/data/1133421/000113342123000006/0001133421-23-000006-index.htm) | 2023-01-26 | 08:32:00 | 08:32:09 | 2023-01-26T18:32:09.000Z |
| 2023-12-31 | [0001133421-24-000006](https://www.sec.gov/Archives/edgar/data/1133421/000113342124000006/0001133421-24-000006-index.htm) | 2024-01-25 | 16:03:00 | 16:02:51 | 2024-01-26T02:02:51.000Z |
| 2024-12-31 | [0001133421-25-000006](https://www.sec.gov/Archives/edgar/data/1133421/000113342125000006/0001133421-25-000006-index.htm) | 2025-01-30 | 16:11:00 | 16:11:12 | 2025-01-31T02:11:12.000Z |

The held and SEC-detail clock strings agree to within 15 seconds in all five
cases, consistent with rounding to the nearest minute. The SEC-detail and held
columns above are displayed without a timezone; the API strings explicitly end
in `Z` (UTC). The API wall-clock string is ten hours later than the detail
clock in all five cases, and its UTC date advances for two. This is an observed
representation conflict, not proof of the cause or authority to repair it. The
separate [25-pair Form 4 diagnostic](../../event-timing/2026-10-23-insider-acceptance-time-amendment.md)
also found systematic API/header disagreements and treats a header-clock rule
as a draft. These 10-K checks do not validate the held Form 4 table or all
company submissions.

The period is the observation's reporting period, and the filing-date and
accepted fields describe the filing. Neither establishes the instant of public
dissemination. The [SEC API description](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
says its submissions data are updated as filings are disseminated. Its typical
processing delay is not a hard historical upper bound or an event-specific
guarantee. The first later session after these filing dates is respectively
2021-01-29, 2022-01-28, 2023-01-27, 2024-01-26 and 2025-01-31; these are
calendar candidates under a date-only convention, not verified dissemination
or approved signal decisions. Establish each event's publication evidence,
timezone and applicable decision rule before use. Facts attached to the filing
must additionally be joined by accession and unit, including amendments.

## Index event spot check

The held `s_and_p_500_events.parquet` has SHA-256
`a0c69da307e18a7732f1037207e4cd610c782505fd213814ec8174f08f37f8d4`.
Five selected additions matched their held `Date`, `Added Ticker` and `Removed
Ticker` to the following S&P Dow Jones Indices releases. The held date is the
**effective date**, not the announcement date. These five events use four
announcements, so they are not five independent publication sources.

| Held addition / deletion | Held and announced effective date, before open | Announcement date | First later NYSE session after dated release, conditional example |
|---|---|---|---|
| SMCI / WHR | 2024-03-18 | [2024-03-01](https://press.spglobal.com/2024-03-01-Super-Micro-Computer-and-Deckers-Outdoor-Set-to-Join-S-P-500-Others-to-Join-S-P-100%2C-S-P-MidCap-400-and-S-P-SmallCap-600) | 2024-03-04 |
| DECK / ZION | 2024-03-18 | [2024-03-01](https://press.spglobal.com/2024-03-01-Super-Micro-Computer-and-Deckers-Outdoor-Set-to-Join-S-P-500-Others-to-Join-S-P-100%2C-S-P-MidCap-400-and-S-P-SmallCap-600) | 2024-03-04 |
| KKR / RHI | 2024-06-24 | [2024-06-07](https://press.spglobal.com/2024-06-07-KKR%2C-CrowdStrike-Holdings-and-GoDaddy-Set-to-Join-S-P-500-Others-to-Join-S-P-MidCap-400-and-S-P-SmallCap-600) | 2024-06-10 |
| PLTR / AAL | 2024-09-23 | [2024-09-06](https://press.spglobal.com/2024-09-06-Palantir-Technologies%2C-Dell-Technologies%2C-and-Erie-Indemnity-Set-to-Join-S-P-500-Others-to-Join-S-P-MidCap-400-and-S-P-SmallCap-600) | 2024-09-09 |
| APO / QRVO | 2024-12-23 | [2024-12-06](https://press.spglobal.com/2024-12-06-Apollo-Global-Management-and-Workday-Set-to-Join-S-P-500-Others-to-Join-S-P-MidCap-400-and-S-P-SmallCap-600) | 2024-12-09 |

The last column illustrates a possible date-only rule only **if** the release
was public by the end of its dated day and the selected trading rule permits
the next session. The fetched pages do not establish intraday first publication
or prove that subsequent changes did not alter an event. No decision date or
same-day trade is certified by the table.

A separate six-addition comparison used the frozen
[`sp500_constituents_history.csv.gz`](../../../../data/universe/sp500_constituents_history.csv.gz),
SHA-256 `b30739a3baba60de0f472404c5b653514e140ace8d4b89c3875d5bf1e184a472`.
It uses the latest snapshot dated on or before the comparison date. SMCI,
KKR, PLTR and APO appeared on the dates in the releases. For two spin-offs,
the [2024-03-27 announcement](https://press.spglobal.com/2024-03-27-GE-Vernova-and-Solventum-Set-to-Join-S-P-500-Dentsply-Sirona-to-Join-S-P-MidCap-400-Others-to-Join-S-P-SmallCap-600)
announced SOLV effective 2024-04-01 and GEV effective 2024-04-02. The
fixture's last snapshot on or before both dates was 2024-03-25 and contained
neither ticker; both first appeared in its 2024-04-03 snapshot. This is a
**two-session SOLV and one-session GEV discrepancy against the announced
effective dates**, not proof about any database vintage or downloaded daily
features. A search did not locate a later correction, but was not an exhaustive
announcement archive. Check final index notices and the selected database
vintage before attributing cause or changing the immutable fixture. The two
spin-offs were absent from the held events file's `Added Ticker` column; that
absence is not proof they were absent from all its composition data.

## Issuer distribution timing

The held State Street workbook
`/home/flynn/ggTrader/data/b5_option_a/pilot-2024-12-10-2026-12-09/issuer/ssga-8a040bab43d2.xlsx`,
SHA-256 `8a040bab43d28f3207ef5d9d9af67483909800e17766201f548e9f9aa8e571c6`,
has a `SPY` row at worksheet row 9271 with ex-date **2024-12-20**, US record
date **2024-12-20**, payable date **2025-01-31**, and distribution
**$1.965548**. These fields are from a later retained workbook, not evidence
that the amount or its tax character was public before an earlier decision.

A [State Street Australia market announcement dated 2024-12-13](https://docs.publicnow.com/viewDoc?filename=186473%5CEXT%5C83B200BDD7B00B16752982F6B3DC1C5CC504A411_6F51AF5B5D91BD6E7B5A1C843C225E928C9F1EF3.PDF#page=1)
concerns Australian depositary interests over SPY. It gives a 2024-12-20
ex-date and 2025-01-31 US pay date, both matching the held SPY row; its
**2024-12-23 record date belongs to the Australian instrument**, and it does
not state the distribution amount. It is an issuer-origin document hosted by a
third party, and its displayed date supplies only a dated timetable example.
It does not establish the US trust's declaration date, an intraday publication
time, an amount known before ex-date, or any decision cutoff. Retain a US
issuer declaration and its original publication evidence for each payout used.

For ProShares, the existing [issuer-source audit](../../b5-c8-programme/2026-12-03-etf-data-feasibility.md#issuer-source-verification-2026-12-03)
records retrospective SSO distribution and split evidence. A dated split notice
is not a payout declaration. The ProShares catalog row has no retained payout
file in this inventory, and no historical SSO distribution-declaration time was
verified here.

## Candidate 7 predictors

The held [lag table](../osap_lag_table.csv) covers 209 Open Source Asset Pricing
predictors: 5 have a documented six-month whole-month input wait, 2 have an
assumed 60-month wait, and 202 have no documented whole-month wait in that
table. The last count is not a claim that no other timing information exists:
for example the cited signal documentation gives `ShortInterest` a four-day
wait. The publisher treats the month label as the month-end usable for
predicting later returns; adding the original input wait to that already
constructed label would count it twice. None of these labels proves that the
underlying data, later corrections or the exact retained value were publicly
available on a particular historical decision date.

The original authors' local-library paper *Open Source Cross-Sectional Asset
Pricing* (FEDS 2021-037 working-paper version, library ID `3a22b98783`, SHA-256
prefix `3a22b98783`, status **unverified**, printed p. 8 / PDF p. 10,
`paper-chunk` 10:0) describes standard six-month annual and one-quarter
quarterly accounting assumptions for most characteristics, with exceptions.
The retrieved, hash-verified passage says the accounting lag is applied during
source-data preparation. It is a construction convention, not a verified
first-publication record for the held predictors. The
[2026.10 release SignalDoc](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/Data-Release-2026.10/SignalDoc.csv)
and the [held-data report](2026-12-10-phase2-held-data.md#publication-timing)
provide the per-class evidence and exceptions.

The prior run excluded **28,681** rows labeled January–November 2027 from its
coverage calculation; 910,868 of 942,036 future-labeled non-null values matched
the same predictor and stock in December 2026, while 31,006 differed and 162
had no filled December comparison. These observations do not explain all future
labels or prove their historical availability. Candidate 7 has not fixed a
specific predictor set or verified every selected input's first public date,
revision and decision cutoff, date-valid identity, or final dead-stock returns.
Specify the set first, trace each input to a dated original record and revision,
then match it to the chosen price release and decision rule. Keep the blocker.
[Raw OSAP results](../_osap_check.json), [candidate record](../../../candidates/anomaly-driven-demand-add.md).

## Method and limits

The two bounded local comparisons read the event file and five specified
submissions; the separate fixture and single workbook row were inspected
read-only. No research simulation, broker call, order, database write or service
operation occurred. The Kaggle CLI was searched for SEC-company-facts metadata;
no new data file was needed or downloaded. The paid `research` job was not
launched because this task forbids paid APIs. Online source pages and existing
local evidence were used directly.

The gg-library search used the `Trading` and `Mathematics-Statistics` subjects,
then `get_source` verified the cited passage. Its coverage reported stale paper
and document indexes, 66 unclassified papers excluded by the subject filter,
and 75 unindexed bundles; therefore the search was not exhaustive. No library
maintenance or new source intake was performed. The issuer CDI announcement
is an issuer-origin document, not an SEC filing or the US declaration itself.
All checks here are self-review and do not replace independent review.
