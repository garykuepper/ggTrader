# Insider stock price verification

The retained data verified the required open and exit close for **101 of 146**
possible entries from 2015-01-02 through 2024-12-31. The study fell 19 short of
the 120-entry minimum and remains unscored. The comparison against SPY remains
unused. The check used the registered membership vintage `db:4`, combined
release 1 and the original filing and execution dates. [Registration](../2026-12-12-insider-cluster-filed-time-brief.md),
[entry-level evidence](../_stock_price_verification.json).

| Price check | Entries |
|---|---:|
| Exact opening and exit prices in the registered Yahoo capture | 134 |
| Exact closing prices in the original CRSP links | 105 |
| Original CRSP pairs comparable with Yahoo | 96 |
| Original pairs within 1% at both dates, using the saved Yahoo values | 82 |
| Original pairs within 1% after undoing later Yahoo share restatements | 96 |
| CRSP pairs with the dated identity recoveries included | 125 |
| Yahoo and CRSP closing prices within 1% after adjusting share units | 115 |
| Exact opening and exit prices verified on the share basis traded at the time | 101 |

The stored Yahoo share ratios made all 96 original comparable pairs agree
within about 0.000007% at both dates. This calculation restores price units
without moving either execution session. The verification also read the exact
Yahoo chart timestamps and checked later share changes against CRSP's raw
closing prices, recorded shares and total returns. It rehashed the coverage,
prior price preflight, capture summary, manifest and all 171 capture files.
A clean rerun at `50d73360` reproduced the results. The raw record includes
the code revision, package lock hash and UTC check time.
[Original capture](../_standard_yahoo_input_check.json),
[verification evidence](../_stock_price_verification.json).

## Missing links and share changes

The check recovered 19 CRSP closing pairs among the 38 entries that already
had both Yahoo prices. It also recovered the CRSP pair for the February 2019
Zimmer Biomet entry, whose Yahoo open is missing. New links required the
dated SEC filing index to name the issuer, dated McGill records before the
entry and at or after the exit to show the same ticker, common-share class
and security identifier, and a positive CRSP traded close on each exact
date. The identifier is the eight-character CUSIP that identifies the
security in the McGill data. CRSP records without a traded price can carry
a negative bid-ask midpoint, which the check excluded.

The candidate search covered release ticker maps, published splice links,
stock spans and McGill records by dated issuer name. Twelve of the remaining
19 entries with Yahoo prices have candidate CRSP quotes without a matching
dated security identity. Seven have no exact traded close on the candidate
identifiers. For example, release hints for Allegion, LyondellBasell and
Simon Property Group point to Illinois Tool Works, Dow and Park Hotels,
respectively. The old Praxair link for Linde ends before the needed dates.
The raw CRSP file has no company, ticker or CUSIP fields to settle those
identity gaps. [Combined release limits](../../../../docs/kaggle_import_runbook.md),
[candidate and endpoint evidence](../_stock_price_verification.json).

Fourteen matching close pairs need independent confirmation of a later Yahoo
share restatement. For example, CRSP records support Fastenal's two-for-one
change on 2019-05-23 and GE's one-for-eight change on 2021-08-02. Fastenal's
2025-05-22 Yahoo adjustment falls after the CRSP cutoff. Some other Yahoo
records labeled splits show a different change in shares on the CRSP tape and
need evidence distinguishing share splits from spin-offs. A separate manual
spot-check of the held company-facts mirror found period-level spin-off
amounts for Air Products, CNX and IBM. Its Fastenal filing facts lacked a
matching effective date and ratio for the 2025 change. This spot-check sits
outside the automated JSON and contributed zero verified pairs. The mirror's
facts parquet has SHA-256
`578d3c9b2f0b22946d4d7841bfcf2dd3a3d4c8863d340a106c211141d06bcbf8`
and its submissions CSV has SHA-256
`8f56a6592663375551f80f05bdf2ff69d4db26d1362b7ffafc8e7b63c0e357b8`.
Corporate action accounting and cash distribution verification remain
separate checks.
[Raw action observations](../_stock_price_verification.json).

## Held archives and the remaining gap

| Held archive | Both exact dates by ticker among the 45 excluded entries | Price basis and usable scope |
|---|---:|---|
| Quandl WIKI | 10 | Nominal and adjusted fields. The retained copy's license and historical security identities remain unverified. |
| Finzdata | 0 | Price records end in 2009, before the evaluation window. |
| Stooq | 45 | Split- and distribution-adjusted prices without a historical security identifier or a verified as-traded series. |
| Held Yahoo-derived S&P 500 file | 12 of 12 missing Yahoo pairs checked | Same underlying price provider. The file lacks original chart receipts and has unverified share units. |

Of the 19 entries still missing a valid CRSP pair despite having Yahoo
quotes, WIKI offers both dates by ticker for three, Allegion, Signet and
Crown Castle. WIKI also has both dates for one of the 12 missing Yahoo
entries, the 2016 Zions Bancorporation entry. Stooq has both dates for all
12. Those rows remain leads. A source change would require owner approval
and verification of permitted use, dated security identity and as-traded
price basis. The held captures under the registered Yahoo procedure supply
none of the 12 missing pairs. [Archive fingerprints and date evidence](../_stock_price_verification.json).

Ten of the 12 missing Yahoo entries now have both CRSP closes. If all ten
could be recovered with verified prices in traded share units, the arithmetic
ceiling would be 111 with the remaining share restatements unresolved.
Confirming all 14 remaining share restatements with the current Yahoo capture
would give an arithmetic ceiling of 115. Resolving both gaps raises that
ceiling to 125 before account and action checks. Even with all ten missing
pairs restored, at least nine of the 14 remaining share-unit checks would
need to pass to reach 120. These scenarios are arithmetic limits. The
measured result remains 101, and no strategy returns were calculated.
[Coverage scenarios](../_stock_price_verification.json).

The implementing agent self-reviewed this feasibility check. The raw record
preserves the first blocking reason, source values and candidate evidence per
entry.
