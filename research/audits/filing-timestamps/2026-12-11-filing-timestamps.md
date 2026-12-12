# SEC filing acceptance timing for insider trades

**Classification** Internal quantitative research

**Date** 2026-12-11 Pacific time

**Audience** ggTrader research and project owner

## 1. Executive summary

The held SEC submissions file gave neither insider source a public acceptance
clock. The live Form 4 table has the SEC accession, a unique filing identifier.
The submissions file covers annual and quarterly company reports and their
amendments. The separate insider-trades file has no filing identifier. These
sources cannot support a historical insider test that enters after the filing
became public. Four official SEC filing pages supplied spot checks, including
two Form 4 examples. [Raw coverage counts](_filing_coverage.json).

## 2. Coverage measurement

The bounds were `--eval-start 1900-01-01 --eval-end 2026-12-11`, inclusive. The
live inspection found Form 4 transactions in `public.form4_transactions`, an
ordinary PostgreSQL table. The SEC filing headers and indexes stored filing
dates, with no acceptance time in their schema. The third-party insider file,
company submissions CSV and company facts file named in the source audit
are retained files. This audit reread the first two files. Company facts stayed
outside the join. [Raw schema and input fingerprints](_filing_coverage.json),
[Phase 2 (Held data checks)](../data-source-verification/phases/2026-12-10-phase2-held-data.md).

The join uses live `accession_number` and CSV `adsh`. The SEC prints the
identifier with dashes and leading zeroes. The CSV stores a compact version,
which can omit leading zeroes. Removing dashes and restoring the identifier to
18 digits gives one exact key. Unmatched rows have an empty acceptance time.
Conflicting clocks for the same accession also leave the time empty. The
matcher ignores ticker symbols, which companies can reuse.

| Source | Rows read | Missing dates | Dates outside bounds | Transaction after filing | Eligible rows | Matched rows |
|---|---:|---:|---:|---:|---:|---:|
| Live Form 4 | 783,982 | 0 | 10 | 74 | 783,898 | 0 |
| Held insider-trades file | 3,469,846 | 0 | 20 | Unavailable | 3,469,826 | 0 |

The 783,898 eligible Form 4 rows cover 362,941 distinct filings. The held
submissions file has 289,381 rows and 289,369 distinct filing IDs. It contains
210,123 quarterly reports, 67,086 annual reports, 6,355 quarterly amendments
and 5,817 annual amendments. Zero filing IDs overlap the eligible live Form 4s.
The third-party insider file has a date, ticker and descriptive trade fields,
with no filing ID. The meaning of its date field remains unverified.

The match rate was 0% in every year with eligible rows. The first year column
uses the live trade date. The second source uses its own date label. A dash
means the source has no eligible rows in that year.

| Year | Live Form 4 eligible | Live match rate | Insider file eligible | Insider file match rate |
|---|---:|---:|---:|---:|
| 1983 | — | — | 1 | 0% |
| 1986 | — | — | 3 | 0% |
| 1987 | — | — | 7 | 0% |
| 1988 | — | — | 2 | 0% |
| 1989 | — | — | 6 | 0% |
| 1990 | — | — | 4 | 0% |
| 1991 | — | — | 2 | 0% |
| 1992 | — | — | 14 | 0% |
| 1993 | 2 | 0% | 18 | 0% |
| 1994 | — | — | 46 | 0% |
| 1995 | — | — | 74 | 0% |
| 1996 | 1 | 0% | 24 | 0% |
| 1997 | 1 | 0% | 66 | 0% |
| 1998 | 4 | 0% | 83 | 0% |
| 1999 | 2 | 0% | 111 | 0% |
| 2000 | 1 | 0% | 247 | 0% |
| 2001 | 2 | 0% | 452 | 0% |
| 2002 | 3 | 0% | 421 | 0% |
| 2003 | — | — | 548 | 0% |
| 2004 | — | — | 1,387 | 0% |
| 2005 | 1 | 0% | 8,915 | 0% |
| 2006 | 2 | 0% | 396,154 | 0% |
| 2007 | 3 | 0% | 517,551 | 0% |
| 2008 | 2 | 0% | 370,493 | 0% |
| 2009 | 7 | 0% | 158,314 | 0% |
| 2010 | 12 | 0% | 158,586 | 0% |
| 2011 | 29 | 0% | 140,413 | 0% |
| 2012 | 105 | 0% | 142,843 | 0% |
| 2013 | 139 | 0% | 131,996 | 0% |
| 2014 | 1,301 | 0% | 129,239 | 0% |
| 2015 | 59,103 | 0% | 121,711 | 0% |
| 2016 | 59,320 | 0% | 106,661 | 0% |
| 2017 | 60,486 | 0% | 107,508 | 0% |
| 2018 | 61,408 | 0% | 122,749 | 0% |
| 2019 | 64,487 | 0% | 113,412 | 0% |
| 2020 | 73,160 | 0% | 125,681 | 0% |
| 2021 | 86,652 | 0% | 161,456 | 0% |
| 2022 | 64,946 | 0% | 107,381 | 0% |
| 2023 | 61,670 | 0% | 98,418 | 0% |
| 2024 | 73,931 | 0% | 114,494 | 0% |
| 2025 | 70,239 | 0% | 105,713 | 0% |
| 2026 | 46,879 | 0% | 26,622 | 0% |

With zero matched filings, the median, 90th percentile (the value at or below
which 90% of gaps fall) and maximum gap are unavailable for both sources.
The matched set contains zero after-close and zero weekend filings. The
counts for all filings remain unknown. Gaps would be measured in calendar
days because the trade time of day is absent. After close means later than
the actual scheduled New York Stock Exchange closing time, including early
closes. A weekend is Saturday or Sunday in Eastern time.

## 3. Official SEC clock checks

I read the `Accepted` line on four SEC filing index pages. Eastern standard
time is five hours behind UTC, the common world time reference. Eastern
daylight time is four hours behind UTC. The calculation also handles the date
rollover that occurs when an evening in New York is already the next day in UTC.

| SEC filing | Eastern time on SEC index | UTC by hand | Held record comparison |
|---|---|---|---|
| [Apple quarterly report, winter](https://www.sec.gov/Archives/edgar/data/320193/000032019325000008/0000320193-25-000008-index.htm) | 2025-01-31 06:01:27 | 2025-01-31 11:01:27 | CSV `06:01:00`, 27 seconds earlier |
| [Apple quarterly report, summer](https://www.sec.gov/Archives/edgar/data/320193/000032019325000073/0000320193-25-000073-index.htm) | 2025-08-01 06:00:42 | 2025-08-01 10:00:42 | CSV `06:01:00`, 18 seconds later |
| [Apple Form 4, winter](https://www.sec.gov/Archives/edgar/data/320193/000032019325000016/0000320193-25-000016-index.htm) | 2025-02-04 18:31:18 | 2025-02-04 23:31:18 | Live trade 2025-02-01, gap 3 calendar days, after close |
| [Apple Form 4, summer](https://www.sec.gov/Archives/edgar/data/320193/000176709425000005/0001767094-25-000005-index.htm) | 2025-08-12 18:30:19 | 2025-08-12 22:30:19 | Live trade 2025-08-08, gap 4 calendar days, after close |

Both sampled SEC Form 4 acceptance dates were weekdays. Each Form 4 matched
its live issuer and filing ID, and the SEC filing date agreed with the live
filing date. Both company-report values are consistent with rounding to the
nearest minute. The winter CSV value would start a test 27 seconds before the
SEC's listed clock if treated as exact. Four successful HTTP 200 responses and
the preserved page hashes are recorded in `MANIFEST.json` in
`/media/thesix/ggTrader-data/filing-timestamps-sec-index-2026-12-11/` and
`/media/thesix/ggTrader-data/filing-timestamps-sec-form4-2026-12-11/`.
The SEC index records acceptance. The delay between acceptance and actual
public distribution remains unmeasured.

## 4. Prior results

The earlier cluster-buying study used the trade date before the disclosure
could have been seen. Its historical verdict and figures remain in the study record.
The earlier timing investigation also documented a conflict between the SEC
application interface timestamp and the clock in the filing header. For future
work, the official filing index or an independently checked header is the
clock source to establish. [Cluster buying history](../../candidates/insider-cluster-buying-signal-sec-form-4.md),
[earlier timing evidence](../event-timing/2026-10-23-insider-acceptance-time-amendment.md).

## 5. Minimum next steps

**Entry 1, insider cluster buying.** A new test using public clocks cannot run
on these sources. The database has the company and insider identification
numbers, purchase code `P`, and a flag for a 10b5-1 plan, a prearranged trading
plan. Whether the flag reliably distinguishes scheduled trades, whether code
`P` rows satisfy the stated purchase definition, and how to handle corrections
remain unverified. Of 19,615 eligible code `P` rows, 347 have the flag set and
19,268 have it clear. First obtain official acceptance clocks for a bounded
sample of Form 4s by exact issuer and accession, then check annual and company
coverage and the coding of the actual purchases before choosing a window.

**Entry 6, Form 144 versus Form 4.** The source pair cannot test a notice that
appears to expire without a sale. The first data check needs official Form 144
proposed-sale notices and a complete Form 4 sale window for the same issuers and
insiders, including reports filed after the notice window, corrections and
partial sales. Verify that issuer, seller, security, share quantity, proposed
sale date and actual sale date can link the notice to its execution. A missing
match in incomplete execution records cannot establish a sale failed to happen.
The backlog already asks for independent replication before revisiting the idea.
[Form 144 backlog](../../candidates/form-144-vs-form-4-reporting-inversion-insider-non-execution.md).

## 6. Unresolved evidence

Gate 2 (Held data known) remains open for insider filing timing. The retained
company submissions only supply the limited company-report examples above.
The Company Facts join by filing ID, fact units and which version was public at
each historical decision time remain unverified. The raw file contains coverage
counts and tables only. [Gate 2 (Held data known)](../data-source-verification/phases/2026-12-10-phase2-held-data.md#gate-2-held-data-known).
