# Prospective ETF capture contract — 2026-12-03

Status: research design and synthetic checks only. Registration, scoring, actual data ingestion and
collector deployment are not authorized by this note. The proposed September 30, 2027 scoring end
is unchanged. The required 273-close SPY warm-up is not verified.

## Candidate sources

Tiingo's free Starter terms prohibit retaining data and derived products in durable storage. The
owner has directed the technical assessment to proceed despite that restriction. An in-memory API
check returned calendar-matching rows for both proposed historical warm-ups; this shows mechanical
access, not historical publication timing or a verified capture. Paid Power also has deletion and
independent-reconciliation restrictions, so paying does not by itself clear the evidence gate.
See the [dated provider follow-up](2026-12-04-etf-price-provider-follow-up.md).
Tiingo's [EOD documentation](https://www.tiingo.com/documentation/end-of-day)
describes `open` and `close` separately from `adjOpen` and `adjClose`; the latter reflect splits and
distributions. The vendor says most data is available at 5:30 p.m. EST and updated for corrections
until 8 p.m. EST. These statements do not establish that SPY, SSO and BIL are available by a
20:00 Eastern cutoff, that the bar is the auction price, or when past revisions first appeared.
These unresolved questions require instrument-specific evidence from a source whose license permits
the planned capture and research use.

[Massive's aggregate schema](https://massive.com/docs/rest/stocks/aggregates/custom-bars) offers
`adjusted=false` and an aggregate-window start time; its
[Basic availability](https://massive.com/knowledge-base/article/on-the-free-basic-plan-when-can-i-pull-the-previous-trading-days-data)
places the previous session's bars after Eastern midnight, too late for a same-day 20:00 decision.
[Alpha Vantage](https://www.alphavantage.co/documentation/) documents raw daily OHLC but its free
compact response supplies only 100 observations, with decision-time availability and prior
revisions unverified. Neither alternative currently establishes a complete qualifying warm-up.

[Massive dividends](https://massive.com/docs/rest/stocks/corporate-actions/dividends) lists ex-date,
pay date and cash amount; its [splits](https://massive.com/docs/rest/stocks/corporate-actions/splits)
describe split factors. These are candidate event records, not proof of complete action coverage or
historical publication times. Reconcile events with issuer evidence and retain separately dated tax
classification. [ALFRED](https://fred.stlouisfed.org/docs/api/fred/series_observations.html) provides
DTB3 observation and vintage dates; absent an independently evidenced exact publication time, a
date-only release is eligible no earlier than the next Eastern midnight. Exact times use the
predeclared strict cutoff.

## Capture and validation

1. Bind each complete successful provider response's exact bytes, source, instrument, revision,
   endpoint, and response-completion observation time to the append-only ledger and independently
   retained head. A request start time, HTTP modification time, or current historical file does not
   prove when a row was known. Validate all pages, stream intervals and source-qualified event IDs;
   missing evidence does not mean zero actions.
2. Select events and coverage claims available at or before the decision cutoff; verify the full
   pinned ledger, including future blobs, before filtering. Size next-open orders from the eligible
   prior decision reference, never from the future open. A later correction is not visible to an
   earlier decision.
3. Select only the documented raw `open` and `close` fields, reject adjusted-only or explicitly
   adjusted records and validate finite positive values. A field name is not proof of raw semantics:
   independently verify source, endpoint, settings, dates, hashes and observation time. The
   synthetic helper does not bind a record to a verified response and is not a production adapter.
4. Bind distribution entitlement, payable-date evidence and tax classification to the same verified
   economic event, with their respective availability dates. Missing or later payable evidence
   cannot establish spendable cash at an earlier cutoff. Detect conflicting records and duplicate
   economic events; an issuer's late classification must not enter earlier decisions. The synthetic
   payable check alone does not establish event completeness, amount or tax character.
5. Before registration verify 273 positive finite SPY closes on the correct exchange sessions,
   source identities, complete bytes, revisions, calendar and hashes. The warm-up is input only,
   not a scored historical run. If only new captures qualify, a December 4, 2026 first session gives
   206 scheduled closes by September 30, 2027 and the 273rd on January 5, 2028; the earliest first
   scored open under the proposed decision sequence would be January 7, 2028. This conditional
   calendar estimate assumes no missed observations or exceptional closures and is not a schedule
   change. Independently verified historical warm-up could avoid that delay.

The existing capture fixture suite exercises inclusive cutoff selection, future conflicting
revisions, missing action claims and verification of corrupted future blobs. New synthetic examples
exercise raw versus adjusted fields and missing, mismatched or later payable evidence. They do not
establish a real provider bridge, complete histories, publication vintages or accounting acceptance.

The local library's *Algorithmic Trading A–Z* bundle, “In-Sample Backtesting and the Look-ahead-bias”,
00:02:41–00:02:53 (document SHA-256 prefix `799648c5a0`, segment 0, offset 2999), describes the
problem of using information unavailable during the period being analyzed. The Trading and
Mathematics-Statistics paper index was stale; 42 papers were unclassified and 75 bundle items lacked
searchable text, so that search is not exhaustive.
