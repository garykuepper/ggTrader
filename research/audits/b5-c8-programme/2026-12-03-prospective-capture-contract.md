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
was recorded as after Eastern midnight in the initial draft. The December 9 C8 source decision
records the revised documented 20:15 Eastern REST timing. The B5 contract below uses 20:30
Eastern with a 09:00 fallback.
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

## C8 SPY and SSO source contract

**2026-12-09, C8DataSpec v1.** This version fixes the proposed input schema for C8.
The approval fields remain pending. Record a new version with the owner's decision and source
pins after verification. [Options and evidence](2026-12-09-c8-spy-sso-source-decision.md)

| Field | Required evidence |
|---|---|
| `instruments`, `currency` | Exactly `SPY` and `SSO`, in USD, identified by source symbol and exchange session. |
| `source_tier`, `approval` | Pending. Pin the selected vendor, plan, endpoints, settings, dated terms, permitted retention and reconciliation, and an explicit owner decision. |
| `session_date`, `open`, `close` | Exchange session and two finite positive, as-traded prices without split or dividend adjustments. Massive uses `o` and `c` with request and response evidence of `adjusted=false`. EODHD uses EOD `open` and `close`, and Tiingo uses EOD `open` and `close`. For every candidate, pin the session and price construction, verify the intended execution reference and stop on missing or ambiguous fields. Exclude adjusted or split-restated prices. |
| `decision_at` | A timezone-aware cutoff pinned before the intended execution open or close. Verify the prior-session reference was available by this cutoff and use it for sizing. Require a verified separate pre-close snapshot if an order uses same-session information. |
| `splits` | Source-qualified event ID, instrument, effective session, new-to-old share ratio and separately evidenced availability. Verify completeness, including an explicit covered interval with zero splits where supported. |
| `distributions` | Source-qualified event ID, instrument, ex-date, payable date and original USD cash per share. Establish entitlement and cash availability separately. Missing, late or unmatched payable evidence blocks treating the distribution as spendable. |
| `tax_character` | Issuer classification tied to the same economic event, with component amounts, tax year and the independently dated classification revision. Late annual classifications are available only for subsequent processing. |
| `provenance`, `ledger_pin` | Exact bytes, SHA-256, source and endpoint, revision, requested dates, observation time in UTC and any independently evidenced publication time for the exact revision. Verify a pinned ledger head and all blobs before selecting prices and action claims. |

For prospective inputs, the response or issuer artifact must have been observed by
`decision_at`. When a publication instant is supplied, it must also be at or before that cutoff.
For historical reconstruction, an earlier publication instant is usable only through
`PublishedRevision` when it binds the exact byte digest. Otherwise use `observed_at_utc`.
A bar timestamp, general release schedule or HTTP modification date alone cannot establish
historical knowledge. The eventual execution-session price can be used to account for the fill
once available. Order sizing uses the eligible prior-session reference.

Issuer provenance for this draft uses the dated audit identifiers below. Each later retrieved
revision needs its own hash, observation time, source locator and coverage check.

| Instrument and stream | Issuer artifact and pin |
|---|---|
| SPY distributions | State Street historical distributions workbook, `dividend` sheet, 2026-12-03 SHA-256 `8a300282cc92565346d8e0a9d0bacda343524d6c6e168fe331e8f13deb139837`. The Dec. 9 version is recorded in the source decision. |
| SPY splits | Complete issuer or listing-venue coverage remains pending. |
| SPY tax character | State Street ICI primary and secondary workbooks for the applicable years. The Dec. 3 audit pins the 2025 workbook versions. Historical-year coverage remains pending. |
| SSO splits | ProShares split history CSV, 2026-12-03 SHA-256 `0b5de5b78ccefc166a57f6c16a2da779e701bf5f8db92009b15d86383ee7d7be`, matched on 2026-12-09. |
| SSO distributions and tax character | ProShares annual fund distribution records and Investment Company Institute (ICI) primary and secondary supplements, with public archive years 2014–2025 as of review. Pin the relevant year and exact revision and resolve earlier gaps with issuer evidence. |

[Dec. 3 issuer audit and exact source URLs](2026-12-03-etf-data-feasibility.md#retrieval-provenance), [ProShares tax supplement archive](https://www.proshares.com/resources/tax-and-filing-documents/tax-supplements)

The synthetic fixture exercises the existing raw-price check, including a missing open and a
price pair marked adjusted. The existing payable-date fixture checks independent availability.
The proposed real-input path uses `capture_raw`, `verify_ledger`, `ledger_pin` and
`PublishedRevision` for provenance, with `raw_tiingo_prices` and `require_payable_date` as
existing contract checks. The synthetic C8 adapter now covers the approved Massive and issuer shapes. Real source verification remains pending.

**2026-12-09, C8DataSpec v1.1 (Option A approved).** Owner selected **Option A** (`Massive Stocks Basic`, `$0/mo` with `adjusted=false` `o`/`c` bars, `dividends`, and `splits`, paired with `State Street` SPY and `ProShares` SSO issuer supplements) for forward `C8` capture through `2027-09-30`. `etf_capture` coverage checks (`require_action_coverage`, `read_action_coverage_v1`) must accept explicit `instruments=("SPY", "SSO")` without requiring `BIL`. Live authenticated delivery, auction-close behavior, and payable/tax-character reconciliation remain gated before scoring.


### Synthetic C8 bridge records

Capture a `price` record from `massive` under the requested session's ISO date. Its JSON
row carries `session_date`, `adjusted: false`, `o` and `c`. Coverage continues to use
explicit `action_coverage` claims, with `effective_date` and `ratio` or `amount`
on the corresponding action. The Massive fields are checked against those coverage values.
A `payable` record may supply a missing `pay_date`. A `receipt` record requires an
`actual_date` and stable `receipt_id`. A `classification` record comes from
`state_street` for SPY or `proshares` for SSO and carries a `tax_year` and the issuer's
classification facts. Issuer supplements carry an explicit `event_id` that identifies the
same economic action. The capture cutoffs use observation and publication times. January-paid
regulated investment company (RIC) distributions use the ex-date year. Other distributions
use the payable year. For classification commands that carry nested facts, any issuer revision
must agree with the revision in those facts.

The bridge accepts already-sized opening fills and checks their prices against the raw open.
It checks daily marks and terminal prices against the raw close. The study driver must pin
the prior-session sizing inputs and its execution schedule. The journal records one request per
session under manifest v24, with the capture head, cutoff, accounting commands and evidence
binding each receipt or classification to its distribution. Before recording pending intent,
the caller checks that replaying the complete session against its retained head succeeds.

## B5 SPY and BIL source contract

**2026-12-09, B5DataSpec v1 (Option A-B5).** The owner approved the $0/month
Massive Stocks Basic and State Street path for offline completion, with a proposed
prospective scoring end of 2027-09-30. Authenticated SPY/BIL delivery and action
verification, collector deployment and scoring registration remain gated.
[B5 source decision](2026-12-09-b5-spy-bil-source-decision.md)

| Field | Required evidence |
|---|---|
| `instruments`, `currency`, `source` | Exactly `("SPY", "BIL")` in USD. Use `massive` for raw prices, dividend and split coverage and `state_street` for both symbols' distribution and tax supplements. |
| `session_date`, `open`, `close` | Bind finite positive `o` and `c` with `adjusted=false` to the requested NYSE session. Pin exact response bytes and verify the intended open and close construction. Stocks Basic has a two-year rolling window. |
| `open_decision_at` | Session `t`, 09:00 `America/New_York`. Freeze `CloseOrder` sizing against `close_{t-1}` and the split- and distribution-aware SPY signal available by 20:30 on `t-1`, with a 09:00 fallback on `t` if that evidence arrived late. Freeze morning entitlement, split, receipt and classification processing from evidence available by 09:00. |
| `close_decision_at` | Session `t`, 20:30 `America/New_York`. Verify `open_t` for the pre-frozen 09:30 sales, tax payment and purchases. Verify `close_t` for the mark and the next decision. Post receipts and classifications observed after 09:00 through 20:30 after the opening fills. Any resulting unpaid tax carries to the next session's open. |
| `splits`, `distributions` and action coverage | Pin covered intervals and source-qualified event IDs, including explicit zero-event coverage. Bind split terms to the effective session and require whole-share entitlements for each affected lot. Stop on any fractional entitlement or `cash_in_lieu`. Bind distributions to symbol, issuer, ex-date, original amount, payable date, tax year, observed receipt and independently dated classification. |
| `tax_character` | Pin the exact State Street ICI revision and ordinary and eligible components. Verified ordinary distributions with eligible fraction zero skip qualification holding and wash checks. Positive eligible fractions require those checks. Unmodeled capital-gain or nondividend components stop the session. |
| `provenance`, `ledger_pin` | Verify the pinned ledger head and all blobs, source and endpoint, revision, date bounds and evidence times. Each record must be available by its applicable cutoff. The eventual verified opening price accounts for the fill after the order ceilings are frozen. |

The 273-close SPY warm-up has two modes. Before registration, verify and freeze a
split- and distribution-aware prefix with NYSE calendar, first and last dates and SHA-256.
From registration forward, every scored session must satisfy
`scheduled close <= verified release <= decision cutoff`, using early closes and the
precommitted next-session fallback. The verified prefix calibration and any final provider
pins are still pending. The historical inverse-variance and inverse-volatility constructions,
B5 SPY/BIL and both deferred DTB3 constructions remain in the five-construction ledger.
[B5 brief](../../allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-brief.md)
