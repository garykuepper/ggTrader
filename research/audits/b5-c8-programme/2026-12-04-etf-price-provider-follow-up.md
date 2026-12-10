# ETF price provider follow-up

Tiingo’s free Starter plan prohibits the durable storage required by the proposed capture
ledger. The sources reviewed do not establish a complete, independently verifiable set of 273
consecutive SPY closes and the associated split and distribution evidence for the B5 calibration.
Registration remains blocked. [B5 calibration proposal](../../allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-brief.md)

## Tiingo price and revision evidence

Tiingo’s pricing page identifies the free individual plan as **Starter**, lists it at **$0/month**
and calls its end-of-day feed **Tiingo EOD “Composite Prices”**. The EOD price schema describes
`date` as the date the data pertains to. It lists `open` and `close` separately from `adjOpen`
and `adjClose`, which incorporate split and dividend adjustments. The product documents validation
across multiple feeds. The EOD schema gives no explicit listing-venue or auction designation for
the raw `open` or `close`, and gives no rule for choosing a fallback price on a missing or abnormal
auction. [Individual pricing](https://www.tiingo.com/pricing), [EOD REST schema](https://www.tiingo.com/documentation/end-of-day), [EOD data quality methodology](https://www.tiingo.com/blog/tiingo-data-quality-how-we-find-and-fix-market-data-errors/)

Tiingo’s separate 24x5 consolidated real-time schema describes `prevClose` as the official closing
auction price sourced from EOD `adjClose`. At 20:00 ET it can temporarily use the last trade with a
null `prevDate` if the official close is unavailable. Its real-time `open` is calculated from the
consolidated equity feed. This is indirect evidence of closing-auction lineage for the adjusted EOD
close. It does not specify the raw EOD fields on all dates or an EOD opening-auction field.
[24x5 response fields `prevClose`, `prevDate` and `open`](https://www.tiingo.com/documentation/equity-realtime-stock-data)

The EOD documentation says most US equity prices become available at 5:30 p.m. EST and Tiingo
updates them as exchanges send corrections through 8 p.m. EST. Tiingo describes a permanent audit
trail for its own data-quality process. The public EOD response schema reviewed exposes no row-level
publication time, revision time, revision identifier or request for a past vintage. The schedule
therefore supplies no proof of when the exact revision for any SPY, BIL or SSO session first became
available. The separate real-time response `timestamp` describes refresh time for that response.
[EOD REST schema](https://www.tiingo.com/documentation/end-of-day), [EOD data quality methodology](https://www.tiingo.com/blog/tiingo-data-quality-how-we-find-and-fix-market-data-errors/), [24x5 response fields](https://www.tiingo.com/documentation/equity-realtime-stock-data)

## Tiingo storage and research terms

The public Terms of Use were checked on **December 4, 2026 at approximately 08:33 UTC**. The header
shows Version 1, an effective date of January 16, 2022 and a last updated date of December 3, 2026.
The introduction says changes take effect immediately for new users and describes 30-day notice
rules for existing users. The date when a particular existing account received notice, or whether
it has supplemental terms, was outside the scope of this check. [Tiingo Terms of Use, header and introduction](https://www.tiingo.com/tos/)

- **Section 1.6(a), Starter and trial plans.** The clause says users “may not write, save, archive,
  back up, or otherwise retain Tiingo Data in any persistent or durable storage”. It covers local
  files, logs, archives and backups and requires purging temporary data before the process, job or
  session ends. The same storage limits apply to derived products. **Project interpretation.**
  Starter cannot supply the immutable raw bytes that the B5 capture ledger requires. [Tiingo Terms of Use, §1.6(a)](https://www.tiingo.com/tos/)
- **Sections 1.7(c), 1.7(g) and 7.3.** The terms grant qualifying Power and Power Commercial plans
  certain internal predictive-model rights, including backtesting, and exclude Starter and trial
  plans from that grant. The definition covers quantitative models that produce signals or
  allocations. The API provision limits data to internal consumption and requires permission for
  redistribution. **Project interpretation.** The B5 allocation rule appears to fall within that
  definition. The storage restriction independently prevents the proposed Starter capture.
  [Tiingo Terms of Use, §§1.7(c), 1.7(g), 7.3](https://www.tiingo.com/tos/)
- **Paid-plan limits.** The pricing page lists individual Power at $30/month. Section 1.6(b)
  requires deleting Tiingo data when a paid plan ends, absent an applicable separate agreement;
  section 1.6(c) prohibits using Tiingo data to validate or reconcile another dataset. These terms
  do not establish a durable independent cross-check for the proposed research. No purchase or
  account change was made. [Tiingo pricing](https://www.tiingo.com/pricing), [Tiingo Terms of Use, §1.6](https://www.tiingo.com/tos/)

## Independent SPY evidence

- **State Street.** The US institutional fund page defines its displayed `Closing Price` as the
  official close reported by the primary listing exchange. This supplies a dated issuer-side
  cross-check for the displayed session. The separately defined price used in market-value
  performance is a bid/ask midpoint. The public material reviewed does not establish a 273-session
  archive of the official price field with revision history or publication times. [SPY fund market price and performance definitions](https://www.ssga.com/us/en/institutional/etfs/state-street-spdr-sp-500-etf-trust-spy)
- **Massive Stocks Basic.** The two-year historical window is long enough in principle to span
  273 trading sessions. `adjusted=false` supplies split-unadjusted trade aggregates, useful for
  price comparisons. Massive explicitly says the daily aggregate close can differ from the official
  listing-exchange close. It identifies official closes using trade condition 15 in its trades
  endpoint, which Basic excludes. Basic daily endpoints release a session’s bars after the next
  Eastern midnight. The aggregate timestamp identifies the window start. The documented schema
  supplies no exact publication time or historical revision archive. Massive’s terms include free
  access in the personal-use license to store in-plan data, subject to the agreement. This source
  does not close the official-price, decision-time or action-coverage gaps. [Custom bars](https://massive.com/docs/rest/stocks/aggregates/custom-bars), [History window](https://massive.com/knowledge-base/article/how-much-historical-stock-data-does-massive-have), [Official close FAQ](https://massive.com/knowledge-base/categories/trades), [Basic availability](https://massive.com/knowledge-base/article/on-the-free-basic-plan-when-can-i-pull-the-previous-trading-days-data), [Free-plan exclusions](https://massive.com/knowledge-base/article/is-massives-stock-data-adjusted-for-splits-or-dividends), [Market Data Terms, §1](https://massive.com/legal/market-data-terms-of-service)
- **Alpha Vantage, Nasdaq and Yahoo Finance.** Alpha Vantage documents raw as-traded daily OHLC
  and limits its free compact response to 100 observations. Nasdaq has a public SPY historical
  quotes page, but the retrieved version showed no data and supplies no price-construction or
  publication-vintage specification. Yahoo describes public historical viewing and Gold-only CSV
  download. None of these point to an independently verified, revision-aware 273-session official
  close series. [Alpha Vantage `TIME_SERIES_DAILY`](https://www.alphavantage.co/documentation/), [Nasdaq SPY historical quotes](https://www.nasdaq.com/market-activity/etf/spy/historical), [Yahoo Finance historical data help](https://help.yahoo.com/kb/SLN2311.html)

The open input gaps are an eligible source that explicitly defines the raw price used for sizing
and fills, a complete dated SPY calibration with action evidence, and release or observation evidence
that binds the exact price and action revisions to the applicable cutoff. This review used public
documentation only. No market-data files were retrieved, tested or ingested. A focused independent
source review confirmed the main claims and identified the paid-plan limits recorded above.

## In-memory API feasibility check — 2026-12-05

At approximately 23:44 UTC, following the owner's direction to continue the technical assessment,
the existing configured key successfully requested Tiingo's EOD historical price endpoint. Responses
were checked in memory; no response files or database records were written. The results below are
counts from the current responses, not a pinned historical vintage or proof of first publication.
NYSE session counts came from `pandas_market_calendars` using inclusive bounds. Each returned row
in the four long windows had positive `open` and `close` fields, with no missing, extra or duplicate
session dates against that calendar.

| Instrument and inclusive bounds | Returned rows | Calendar sessions |
|---|---:|---:|
| SPY, 2010-01-29–2026-04-30 | 4,088 | 4,088 |
| BIL, 2011-03-01–2026-04-30 | 3,815 | 3,815 |
| SPY, 2006-06-21–2026-09-29 | 5,100 | 5,100 |
| SSO, 2006-06-21–2026-09-29 | 5,100 | 5,100 |

The API also returned 273 SPY rows on each of the two proposed warm-up intervals,
2010-01-29–2011-02-28 and 2019-12-31–2021-01-29, matching the 273 NYSE sessions in each interval.
The current BIL response reports an unadjusted 2017-11-29 close of $45.74 and a November 30
`splitFactor` of 0.5, consistent with the independent newspaper and issuer evidence cited in the
[historical source audit](2026-12-03-etf-data-feasibility.md). The current SSO response reports a
November 20, 2025 `splitFactor` of 2.0, consistent with the previously documented split.

For the same current EOD responses, nonzero `divCash` appeared on 61 SPY and 92 BIL dates in
2011-03-01–2026-04-30, and 71 SSO dates in 2006-06-21–2026-09-29. BIL had one non-unit
`splitFactor` in its window, on 2017-11-30. SSO had four: 2015-05-20, 2020-08-18, 2022-01-13
and 2025-11-20. The returned EOD row fields did not include payable dates or tax character.
These are observed counts, not a reconciliation or evidence that missing events did not occur;
separately timed payable and tax-character records are still required.

An in-memory join against the current State Street historical-distributions workbook checked the
2011-03-01–2026-04-30 B5 diagnostic window. Its 61 nonzero SPY dividend rows all had payable dates,
and all matched Tiingo's 61 nonzero ex-dates and amounts within $0.000005 per share. For BIL,
the issuer had 91 nonzero rows, all with payable dates; Tiingo contained all 91 ex-dates plus
2022-03-01, when Tiingo reports $0.0215 and the issuer's dividend field reports zero. Twelve of
the 91 matched BIL rows differed in amount by more than $0.000005, with the largest absolute
difference $0.000150 per share; these differences were between 2018-05-01 and 2019-12-20.
The join compared current snapshots, not historical publication or original payment records.
The BIL discrepancies require resolution before using the series as a complete accounting input.

These checks establish that the configured API can return useful historical data for these windows.
They do not establish auction-price construction, complete distribution and tax records, historical
publication and revision times, or a retained reproducibility pin. The owner directed the technical
assessment to proceed despite the license restrictions documented above; that direction does not
turn the missing provenance into verified evidence. The registration and real-accounting gates
remain blocked.

## C8 SPY and SSO read-only comparison, 2026-12-09

| Candidate | Public documentation and read-only checks |
|---|---|
| Massive Stocks Basic, $0/month | Split-unadjusted daily `o` and `c`, distributions with payable dates and splits. Two rolling years can support warm-up retrieval and ongoing forward capture while entitled. The current REST FAQ gives 20:15 Eastern for availability. The earlier midnight schedule above reflects the prior documentation review. Unauthenticated SPY and SSO requests returned HTTP 401. Personal storage is permitted while licensed, with deletion when the data license ends. |
| EODHD All-World personal, $19.99/month | Advertises 30+ years of EOD prices where available. Documents regular-session raw `open` and `close`, splits, and JSON dividend amounts with declared, record and payable dates where supplied. Private retention after cancellation is documented. The public demo returned HTTP 403 for the requested symbols, so their coverage and price construction are unverified. |
| Tiingo Power, $30/month | Documents raw daily `open` and `close`, `divCash` and `splitFactor`. The December 5 check did not find payable-date or tax-character fields. Sections 1.6(b) and (c) impose deletion after paid access ends and restrict cross-validation. The December 9 review used public documentation for Tiingo. |

The issuer review for `2006-06-21–2026-09-29` found 81 nonzero SPY distributions with payable dates.
The SSO issuer endpoint supplied 46 with payable dates against the earlier vendor count of 71.
All four 2:1 SSO issuer split dates matched the earlier vendor dates. The full row-by-row
distribution match and the three other vendor split ratios remain unverified. See the dated
decision memo for the exact bounds, evidence and approval options.
[C8 source decision](2026-12-09-c8-spy-sso-source-decision.md)

*2026-12-09 authenticated Option A addendum:* Probing Massive Stocks Basic with owner
authorization confirmed 501 / 501 NYSE sessions for `SPY` and `SSO` (`2024-12-09–2026-12-08`),
`5 req/min` rate-limit pacing, raw unadjusted `adjusted=false` prices across `SSO`'s `2025-11-20`
`2:1` split, and exact ex-date/pay-date/amount agreement against State Street (`SPY`) and
ProShares (`SSO`, adjusting ProShares' pre-split JSON by subsequent split factor `2.0`). Massive
records SPDR's January schedule date in `declaration_date` for `SPY`, so December cross-year `SPY`
`ric` payouts require an issuer Oct–Dec declaration supplement at capture. See the
[source decision memo](2026-12-09-c8-spy-sso-source-decision.md#authenticated-option-a-pilot-verification--2026-12-09).
