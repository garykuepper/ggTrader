# SEC bulk filing clocks for insider transactions

**Classification** Internal quantitative research

**Date** 2026-12-12 UTC

**Audience** ggTrader research and project owner

## 1. Summary

The SEC bulk submissions archive linked **779,774 of 783,898** eligible live Form 4
transaction rows (99.474%) to a single stated acceptance time. All 783,898 rows had an exact
filing ID match. The remaining 4,124 rows had conflicting clocks. Both SEC index pages agreed
with the bulk clocks to the second. The retained insider file supplied **0 of 3,469,826**
eligible matches because it lacks a filing ID. The archive includes Form 144 notices. The
study verified two acceptance clocks. Event-by-event public availability remains unverified
for both backlog ideas. [Raw evidence](../_bulk_form4.json).

## 2. Source and scope

The SEC's free EDGAR bulk submissions ZIP contains current and historical filing lists from
its submissions API. EDGAR is the SEC's electronic filing system. An accession number is the
SEC's unique ID for a filing. A central index key (CIK) identifies an entity. The extracted
CIK is the entity whose submissions file listed the accession. A filing can appear in more
than one entity's history, so the extracted table keeps those associations and the time-of-day
shares count each exact filing ID once. [SEC bulk API
documentation](https://www.sec.gov/search-filings/edgar-application-programming-interfaces).

The SEC lists its quarterly Forms 3, 4 and 5 archives separately. For example, it lists 8.26
MB for 2026 Q3 and 13.23 MB for 2026 Q1. The published column list gives the accession, filing
date, issuer and reporting owner identifiers and the reported transactions. It contains no
time-of-day acceptance field. Individual filing pages show an acceptance clock, which I used
to check two filings. [SEC quarterly
downloads](https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets),
[SEC quarterly file definitions,
§§5.1–5.3](https://www.sec.gov/files/insider_transactions_readme.pdf#page=2).

The bulk ZIP returned HTTP 200 and contained **1,585,130,406 bytes**, matching the response's
stated length. The disk had about 4 TiB free before capture. The extraction read 996,745
recent-history members and 5,577 older-history members and skipped 1 member outside those two
layouts. It wrote 11,507,244 filing rows to a 180,932,890-byte Parquet table, a compressed
column-based file. Each row carries CIK, accession, form, filing date and the stated UTC
clock. Every extracted row had a parseable filing date and UTC timestamp. The ZIP download
manifest, compact file and build record are in
`/media/thesix/ggTrader-data/filing-timestamps-sec-bulk-2026-12-12/`. [Extraction counts and
SHA-256 fingerprints](../_bulk_form4.json).

| Form | Extracted rows |
|---|---:|
| 3 | 884,460 |
| 3/A | 48,711 |
| 4 | 9,776,658 |
| 4/A | 272,691 |
| 5 | 232,436 |
| 5/A | 9,428 |
| 144 | 278,458 |
| 144/A | 4,402 |

The existing saved copies of the two sampled index pages measured 7,975 and 7,980 bytes. Each
copy matched its original download fingerprint.

The transaction window was 1900-01-01 through 2026-12-11 inclusive, pinned with `--eval-start`
and `--eval-end`. I inspected the database schema and counted the live Form 4 rows in one
read-only database session. The live join used `accession_number` exactly after removing its
formatting dashes and restoring leading zeroes. Identical clock copies across histories
collapse to one match. If copies disagree about the stated time, the join leaves the clock
blank. I excluded missing dates, dates outside the pinned window and live transactions whose
trade date is later than the recorded filing date. The retained Parquet file provides a single
date field whose meaning has yet to be verified. It lacks the accession and both issuer and
owner CIKs, so neither an accession join nor an exact join on issuer CIK, owner CIK, trade
date and shares is possible. [Raw measurements and field names](../_bulk_form4.json).

## 3. Filing index checks

The trailing `Z` in the bulk JSON clock means UTC, the common world time reference. The parser
preserves the instant written in the field. I read each official filing index's Accepted line
in Eastern time and added five hours in February and four in August to convert to UTC.

| SEC Form 4 accession | Eastern index reading | Index converted to UTC | Bulk UTC | Difference |
|---|---|---|---|---:|
| [0000320193-25-000016](https://www.sec.gov/Archives/edgar/data/320193/000032019325000016/0000320193-25-000016-index.htm) | 2025-02-04 18:31:18 | 2025-02-04 23:31:18 | 2025-02-04 23:31:18 | 0 seconds |
| [0001767094-25-000005](https://www.sec.gov/Archives/edgar/data/320193/000176709425000005/0001767094-25-000005-index.htm) | 2025-08-12 18:30:19 | 2025-08-12 22:30:19 | 2025-08-12 22:30:19 | 0 seconds |

These two clocks agree as written. An earlier audit found an offset in a different sample of
cached SEC API responses. The two comparisons here cover this archive and these filings.
[Earlier diagnostic](../../event-timing/2026-10-23-insider-acceptance-time-amendment.md).

The SEC's site commonly posts documents one to three minutes after EDGAR acceptance and gives
no guarantee for that delay. A correct EDGAR acceptance time would still leave the moment of
public availability unknown. [SEC FAQ on publication
delay](https://www.sec.gov/about/webmaster-frequently-asked-questions).

## 4. Coverage by year

A clock match means a single stated value for the accession. This table tracks transaction
rows. An individual filing can report several transactions.

| Input | Rows read | Missing dates | Outside dates | Trade dated after filing | Eligible | Clock matches | Unmatched |
|---|---:|---:|---:|---:|---:|---:|---:|
| Live Form 4 | 783,982 | 0 | 10 | 74 | 783,898 | 779,774 | 4,124 |
| Retained insider file | 3,469,846 | 0 | 20 | Unavailable | 3,469,826 | 0 | 3,469,826 |

The live rows cover 362,941 distinct filing IDs. The archive contained a Form 4 or 4/A ID for
783,898 eligible transaction rows. 4,124 rows had conflicting clocks across 1,826 distinct
filings. The earliest and latest bulk values differed by four hours for 882 filings and five
hours for 944. Those are the daylight and standard offsets between Eastern and UTC. The
measurement does not determine which copy is correct. Every eligible live row had a valid
filing ID. The retained file had no filing ID on any row.

The dates in the table below come from the live transaction date or the retained file's date
label. A dash marks a year without eligible rows for that source.

| Year | Live eligible | Live clock match | Live unmatched | Retained eligible | Retained clock match | Retained unmatched |
|---|---:|---:|---:|---:|---:|---:|
| 1983 | — | — | — | 1 | 0.000% | 1 |
| 1986 | — | — | — | 3 | 0.000% | 3 |
| 1987 | — | — | — | 7 | 0.000% | 7 |
| 1988 | — | — | — | 2 | 0.000% | 2 |
| 1989 | — | — | — | 6 | 0.000% | 6 |
| 1990 | — | — | — | 4 | 0.000% | 4 |
| 1991 | — | — | — | 2 | 0.000% | 2 |
| 1992 | — | — | — | 14 | 0.000% | 14 |
| 1993 | 2 | 100.000% | 0 | 18 | 0.000% | 18 |
| 1994 | — | — | — | 46 | 0.000% | 46 |
| 1995 | — | — | — | 74 | 0.000% | 74 |
| 1996 | 1 | 100.000% | 0 | 24 | 0.000% | 24 |
| 1997 | 1 | 100.000% | 0 | 66 | 0.000% | 66 |
| 1998 | 4 | 100.000% | 0 | 83 | 0.000% | 83 |
| 1999 | 2 | 100.000% | 0 | 111 | 0.000% | 111 |
| 2000 | 1 | 100.000% | 0 | 247 | 0.000% | 247 |
| 2001 | 2 | 100.000% | 0 | 452 | 0.000% | 452 |
| 2002 | 3 | 100.000% | 0 | 421 | 0.000% | 421 |
| 2003 | — | — | — | 548 | 0.000% | 548 |
| 2004 | — | — | — | 1,387 | 0.000% | 1,387 |
| 2005 | 1 | 100.000% | 0 | 8,915 | 0.000% | 8,915 |
| 2006 | 2 | 100.000% | 0 | 396,154 | 0.000% | 396,154 |
| 2007 | 3 | 100.000% | 0 | 517,551 | 0.000% | 517,551 |
| 2008 | 2 | 100.000% | 0 | 370,493 | 0.000% | 370,493 |
| 2009 | 7 | 100.000% | 0 | 158,314 | 0.000% | 158,314 |
| 2010 | 12 | 83.333% | 2 | 158,586 | 0.000% | 158,586 |
| 2011 | 29 | 86.207% | 4 | 140,413 | 0.000% | 140,413 |
| 2012 | 105 | 96.190% | 4 | 142,843 | 0.000% | 142,843 |
| 2013 | 139 | 97.122% | 4 | 131,996 | 0.000% | 131,996 |
| 2014 | 1,301 | 99.078% | 12 | 129,239 | 0.000% | 129,239 |
| 2015 | 59,103 | 99.526% | 280 | 121,711 | 0.000% | 121,711 |
| 2016 | 59,320 | 99.219% | 463 | 106,661 | 0.000% | 106,661 |
| 2017 | 60,486 | 99.061% | 568 | 107,508 | 0.000% | 107,508 |
| 2018 | 61,408 | 98.979% | 627 | 122,749 | 0.000% | 122,749 |
| 2019 | 64,487 | 99.311% | 444 | 113,412 | 0.000% | 113,412 |
| 2020 | 73,160 | 99.302% | 511 | 125,681 | 0.000% | 125,681 |
| 2021 | 86,652 | 99.265% | 637 | 161,456 | 0.000% | 161,456 |
| 2022 | 64,946 | 99.824% | 114 | 107,381 | 0.000% | 107,381 |
| 2023 | 61,670 | 99.851% | 92 | 98,418 | 0.000% | 98,418 |
| 2024 | 73,931 | 99.809% | 141 | 114,494 | 0.000% | 114,494 |
| 2025 | 70,239 | 99.774% | 159 | 105,713 | 0.000% | 105,713 |
| 2026 | 46,879 | 99.868% | 62 | 26,622 | 0.000% | 26,622 |

For live rows with a stated clock, the gap is the number of calendar days from the transaction
date to the Eastern acceptance date. The transaction rows supply no time of day. The median
gap was **2 days**, the 90th percentile was **4 days** (the value at or below which 90% of
gaps fell), and the maximum was **7,775 days**. The minimum was 0 days. The longest gap was
for `0001127602-15-012574`. The database dates that trade to 1993-12-10, and the bulk clock
gives 2015-03-25 as the acceptance date. The reason for the gap remains unverified. The stated
Eastern acceptance date preceded the trade date in **0 rows**. The stated Eastern acceptance
day was earlier than the recorded filing date for 0 rows.

Among 361,115 distinct matched live filings, 285,565 (79.079%) had stated acceptance after
16:00 Eastern, 0 (0.000%) on Saturday or Sunday, and 285,565 (79.079%) in either group. The
16:00 cutoff is fixed, including on early-close days. Timing statistics for the retained file
are unavailable. [Raw counts, annual detail and chronology records](../_bulk_form4.json).

## 5. Backlog decisions

**Entry 1, insider cluster buying.** A historical test based on verified public times still needs event-level evidence. 19,593 of 19,615 eligible code P rows had a bulk clock. Code P denotes a purchase. The open-market purchase definition, the flag for prearranged 10b5-1 trades, amendments and coverage of the intended issuers and dates still need checks. First, verify a sample across years and issuers against the original filing headers and confirm a decision time supported by the publication evidence. Check the purchase and scheduled-trade fields on that same sample. [Entry 1](../../../candidates/insider-cluster-buying-signal-sec-form-4.md).

**Entry 6, Form 144 versus Form 4.** The same archive contains 139,407 distinct Form 144 notices and 2,375 distinct Form 144/A amendments. Original notice filing dates run from 1996-03-21 to 2026-12-11 in this snapshot. The SEC required electronic filing for certain Form 144 notices beginning April 13, 2023. A verified historical test still needs public timing for the notices and actual sales, and a link by issuer, seller, security, shares and dates. Completeness of the 90-day execution window remains unverified. Missing filings, late reports, amendments or partial fills can all explain an apparent non-sale. The backlog calls for independent replication before revisiting the idea. If that occurs, start with a bounded sample of electronic notices and corresponding sales and confirm the identity fields and coverage before counting any notice as expired. [SEC Form 144 guidance](https://www.sec.gov/submit-filings/filer-support-resources/how-do-i-guides/file-form-144-electronically), [Entry 6](../../../candidates/form-144-vs-form-4-reporting-inversion-insider-non-execution.md).
