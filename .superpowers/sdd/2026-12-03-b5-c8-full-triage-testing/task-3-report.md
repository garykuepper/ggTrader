# Task 3: ETF and cash data feasibility

Status: **blocked for registration; separate forward capture is technically feasible but not yet demonstrated complete.** No capture code or fixtures were added: this worker was scoped to this evidence report only. No tests, database, collector, broker, production state or strategy run was touched.

## Decision

Free public sources exist for a useful subset of SPY, SSO and a candidate bill ETF, BIL. They expose raw or split-adjusted prices, distribution events, some split records and annual tax character. They do not together prove a complete, consistently timestamped, historical point-in-time tape for the fixed instrument set. In particular, the issuer files generally expose event dates and amounts without the first-publication timestamp for each record; annual tax supplements are retrospective. The approved design requires this gap to be closed before registration.

A separate append-only capture can solve the *forward* observation problem from its start date: preserve each raw response, observation time and hashes, then score only after registration. It cannot recreate missing source publication times for old dates. Historical data fetched now must be marked `observed_at=now` and cannot be treated as available on its event date. Do not change the live DB or the existing stock collector for this purpose.

The approved design does not actually name the bill/cash instrument. BIL is the strongest source candidate found because State Street provides a dated distribution archive, tax documents and a long-lived listed fund; it is only a feasibility candidate, not a frozen choice. The owner/design lead must freeze either BIL or another cash definition before building a capture contract. A Treasury-bill-rate series is a possible alternative cash input, but it is not the same as an investable ETF return and needs its own accrual/tax model.

## Local code and data-path findings

- `src/ggTrader/data/forward.py:8-15` defines `common_candidate()` to reject every row with `is_etf=True`. The forward collector reads Nasdaq listing directories and Alpaca SIP bars, and its persistent universe therefore cannot cover SPY, SSO or BIL through its current candidate rule (`scripts/forward_collect.py`, especially `:23-27`, `:145-166`, and `:535-544`). Its daily source is `nasdaq+alpaca-sip`; no distribution, split or yield stream is recorded by this collector.
- `src/ggTrader/data/bars.py:1-15, 46-63, 380-450` is a read-only research loader over the local DB/snapshot/combined tape, returning OHLCV only. It has no corporate-action, distribution, cash-yield or forward-capture source. The existing SPY references in `scripts/p3_pit_parity.py:39` and `scripts/p7_live_golden.py:45` are test extras, not evidence that ETF actions are stored or complete.
- The production `YFinanceDataLoader` in `src/ggTrader/data/live/yfinance_loader.py:16-18, 24-36, 51-61` calls `yf.download(... auto_adjust=True ...)`; this is not a raw-price-plus-action capture. `src/ggTrader/data/live/tiingo_loader.py:39-43, 63-72` documents a free keyed equity OHLCV feed, but this review found no verified ETF distribution/tax-character and source-availability contract there. Neither path supplies the required provenance by itself.
- Therefore a compliant research route is a new file-backed capture/read-only loader, kept separate from production DB and the production paper price chain. It must not silently fall back to the existing auto-adjusted path.

## Free-source inventory as checked on 2026-12-03

### SPY

- **Prices:** Yahoo Finance's public historical page exposes daily OHLCV, a close adjusted for splits, and an adjusted close adjusted for splits plus dividends/capital-gain distributions. State Street dates SPY inception/listing to 1993-01-22.
- **Splits:** Yahoo's close semantics show split adjustment, but the reviewed State Street pages do not provide a complete SPY split ledger. No authoritative full-history negative split attestation was found.
- **Distributions and tax character:** State Street's historical-distributions XLSX includes ex/record/payable dates, amount and (for capital-gain distributions) short/long-term gain columns; State Street's annual primary/secondary tax supplements provide tax details. The accessible page's results are dynamic and the XLSX could not be rendered by web search, so a row-by-row history was not verified here.
- **Availability time:** The current issuer listing has declared-event dates but not per-record first-publication timestamps. Annual supplements are retrospective; the analogous ProShares tax supplement page states files are made available in late January for the prior tax year.
- **Assessment:** Public raw/adjusted history and event sources exist; not point-in-time complete from this check. A free quote source is not a durable availability-time archive.

### SSO

- **Prices:** Yahoo public historical prices provide free market-price OHLCV history; ProShares Data Downloads offers historical NAV CSV and performance-history CSV. ProShares gives inception 2006-06-19. NAV is not exchange market price, so it cannot alone support market-price fills.
- **Splits:** ProShares offers an official split-history CSV. Primary issuer records confirm 2:1 splits effective 2020-08-18 and 2022-01-13. These are good concrete split fixtures, but availability timestamps still need source capture.
- **Distributions and tax character:** ProShares' SSO page provides a distribution table with ex/record/payable date, dividend, long-/short-term capital gains and return of capital fields. ProShares publishes annual ICI primary/secondary tax supplements. The distribution schedule is explicitly an expectation, can change, and does not establish a paid amount.
- **Availability time:** Issuer event pages do not expose first-publication timestamps per historical distribution row. ProShares says annual tax supplements are published in late January for the prior year. 2020 Form 8937 was signed 2021-05-18, demonstrating that final basis/tax details can arrive later than the action.
- **Assessment:** Better split/tax provenance than a generic adjusted-price feed; still no validated raw daily market tape plus complete point-in-time action history in one free source.

### Candidate BIL

- **Prices:** Yahoo Finance exposes public daily OHLCV and adjusted-close history. State Street reports BIL listing/inception 2007-05-25 and provides a current product page, a historical-distributions XLSX and daily Treasury bill-rate archive links. Existing local price extras include BIL but do not imply action coverage.
- **Splits:** No complete authoritative BIL split history or explicit no-split attestation was located in this review. Its split-adjusted close from a quote service is not a substitute for a frozen action ledger.
- **Distributions and tax character:** State Street historical distributions and annual SPDR ICI primary/secondary tax-summary files are available. BIL distributes monthly. The fund page describes the 30-day SEC yield and distribution yield, but those are current summary metrics, not a point-in-time daily cash series.
- **Availability time:** Issuer distribution rows expose event dates, not first publication timestamps. Treasury archives provide dated daily bill rates (2002-2024 in the archive page checked); the current rates page shows an effective date and a separate page-level publication timestamp. That does not establish historical row publication times.
- **Assessment:** Feasible candidate, not selected; same historical timestamp/completeness gap as SPY. Do not substitute a current yield for historical cash returns.

Issuer and price pages checked: [SPY fund page](https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy), [State Street historical distributions](https://www.ssga.com/us/en/institutional/resources/documents/etf-dividend-distributions), [BIL fund page and documents](https://www.ssga.com/us/en/institutional/etfs/state-street-spdr-bloomberg-1-3-month-t-bill-etf-bil), [ProShares SSO page](https://www.proshares.com/our-etfs/leveraged-and-inverse/sso), [ProShares data downloads](https://www.proshares.com/resources/data-downloads), [ProShares tax supplements](https://www.proshares.com/resources/tax-and-filing-documents/tax-supplements), [Treasury historical CSV archive](https://home.treasury.gov/interest-rates-data-csv-archive/), and Yahoo Finance histories for [SPY](https://finance.yahoo.com/quote/SPY/history/), [SSO](https://finance.yahoo.com/quote/SSO/history/) and [BIL](https://finance.yahoo.com/quote/BIL/history/).

Useful event evidence: ProShares' [2020 SSO Form 8937](https://www.proshares.com/globalassets/proshares/form-8937/proshares_form_8937_82020_sso.pdf) documents a 2-for-1 split effective at the close of 2020-08-17, trading post-split on 2020-08-18, and halves per-share basis. Its [December 2021 split announcement](https://www.proshares.com/press-releases/proshares-announces-etf-share-splits-122021) lists SSO 2:1 effective before the 2022-01-13 open. The State Street 2025 AP notice records 2:1 splits on XLB, XLE, XLK, XLU and XLY, not SPY or BIL; that notice is not evidence that no other SPY/BIL split occurred. See [notice dated 2025-11-21](https://www.ssga.com/library-content/products/fund-docs/etfs/us/information-schedules/ap-notice/notice-to-aps-stock-splits-11-21-25.pdf).

The [Yahoo SPY history page](https://finance.yahoo.com/quote/SPY/history/) explicitly distinguishes a close adjusted for splits from adjusted close adjusted for splits and dividend/capital-gain distributions. It is useful for price-field semantics, but Yahoo's retrospectively adjusted series does not expose a verifiable historical first-availability time for each revision. A free price page is evidence that values can be downloaded, not evidence that the same vintage was available to a strategy on a past date.

Tax character must remain a dated, later tax-ledger fact: IRS Form 1099-DIV instructions identify ordinary, qualified and capital-gain distribution boxes, while [IRS Publication 550](https://www.irs.gov/publications/p550#en_US_2025_publink1000102207) says return-of-capital distributions reduce basis before any excess becomes gain. Final tax character is not interchangeable with the initial announced cash amount. It may be applied to after-tax accounting when published, but it cannot be made available to a historical signal before it was known. State Street notes that distributions paid in January but declared late in the preceding year may be taxable in the prior year, so event year cannot be inferred from payment year alone.

## Proposed separate capture contract

If approved as a separate research artifact, use a fixed manifest such as `SPY`, `SSO`, and the explicitly selected bill/cash instrument; version the manifest and refuse silent instrument additions/removals. Store files outside the live DB, preferably under the Task 3 audit/study home, with no production collector wiring. One workable format is immutable raw response blobs addressed by SHA-256 plus append-only JSONL metadata records.

Each observation should contain:

- instrument/ticker, CUSIP when available, record kind (`daily_bar`, `distribution`, `split`, `tax_character`, `cash_rate`, `coverage_attestation`), source name and stable source identifier/URL;
- `observed_at_utc` assigned by the capture process, source `published_at_utc`/HTTP `Date`/`Last-Modified`/ETag only when actually supplied (null otherwise), event/effective/ex/record/payable dates, source timezone and parser/schema version;
- raw blob path and SHA-256, normalized-record SHA-256, capture-run id and prior-record hash when an append-only correction or superseding event is added;
- field-level adjustment semantics (`raw`, split-adjusted, total-return adjusted) and currency/unit metadata. Preserve original bytes; never rewrite a past capture to incorporate a later correction.

For historical backfills, set `observed_at_utc` to the actual retrieval time and leave historical `published_at_utc` unknown unless the original dated announcement/archive proves it. Do not backfill a made-up availability timestamp. For future collection, record each retrieval after source publication, retain headers and the exact raw response, and add an explicit coverage record for every expected instrument/date/source stream. An absent event is not a zero event unless the source proves that the interval is complete. A later source correction is a new record linked to the superseded hash.

A read-only consumer should verify manifest identity, hashes, parser version, duplicate keys, source coverage and timestamps before exposing data. It must reject a decision input when `published_at_utc` is after the decision cut-off; when source publication time is absent, the conservative availability time is `observed_at_utc`. A run must stop on missing required bars, actions, tax records for the requested tax calculation, cash series values, or unexplained source conflicts. Keep a separate outcome for “known no distribution/split” supported by complete coverage; never turn missing rows into zero.

Retain raw price bars for execution and split-only price/share conversion. Calculate total return with exactly one method: either raw prices plus explicit cash distributions, or a documented total-return-adjusted series; never add the distribution again to an adjusted series. Keep final tax character in the annual tax/accounting layer rather than using it as a contemporaneous trade signal.

For a close-based decision, a conservative timeline is: ingest and hash a completed session's raw bars only after their retrieval; record the decision timestamp; place any simulated next-session order from that already-known state; fill on the next session's price. Set quantity from information available at decision time (for example, floor target dollars divided by the prior known reference price and reserve a pre-fixed cash buffer); the later fill price changes realized cash and exposure but cannot change the submitted quantity. Do not size with the next open/close or a subsequently reported distribution.

## Isolated fixture cases to add when implementation is authorized

These are concrete deterministic cases for a future isolated test module; they were not executed because this subtask's deliverable is the evidence report only.

1. **Missing distribution is not zero:** SPY raw close is 100.00 before ex-date and 99.00 on ex-date; the fixture's source coverage claims a declared $1.00 distribution. Remove the event row while leaving the date inside the required coverage interval. Expected: coverage validation raises a missing-required-action error and score does not run. A separate explicit complete source fixture with zero events should be accepted as “none”.
2. **Split preserves value and adjusts basis:** SSO fixture uses the documented 2:1 2020-08-18 action. Start with 10 shares at $80 and $800 aggregate basis; after split expect 20 shares, $40 reference price and $40/share basis; aggregate position value and total basis remain $800. Also test a 2:1 action at the 2022-01-13 boundary and ensure applying either action twice is rejected.
3. **No adjusted-price double counting:** synthetic raw close 100 before ex-date, 99 ex-date, $1 cash distribution. Raw price plus cash has 0% gross total return. A matched adjusted-close series that already represents reinvested distribution also has 0% return; reject a calculation that adds the $1 again (which would report about +1.01%). Assert adjusted prices are not used as executable fill prices.
4. **Future record fails as-of decision:** decision at `2026-12-10T15:55:00-05:00`; distribution record has event date 2026-12-11 but issuer publication/capture timestamp `2026-12-10T16:05:00-05:00`. Expected: record excluded from this decision and any requested historical replay that claims the earlier cut-off.
5. **Quantity does not depend on future fill:** at decision time equity is $10,000, target weight 20%, prior-known reference price $100; expected submitted quantity is 20 whole shares (or the frozen fractional-share rule). Run twice with next-open fill prices $90 and $110; submitted quantity must be identical, while fill cost/residual cash differ. The simulator may use the fill to value execution after the order quantity is fixed.

## Local-reference locator

The gg-library search was run on the `Trading` and `Mathematics-Statistics` shelves. The verified passage from *Rewriting CRSP's History: Impact of Altered Monthly Returns on Asset Pricing* (accepted manuscript, Feb 2026; SHA-256 `2825718134743a861098742a8c9d4b52640bfa3bcca5ec2030ddb4af0880f953`) is page 66 of the PDF extraction / printed page 5, segment 65, offset 1499, length 1499. It discusses deriving ex-date/payment-date dividend timing, using CRSP distribution amounts and split factors, and limits of reconstructions where multiple payouts or splits occur together. Locator was verified with `get_source`; library paper-index coverage is stale (42 unclassified papers were not searched under the two selected subjects), so this is a relevant methodological reference, not an exhaustive library search.

## Feasibility and next gate

- **SPY:** public price and distribution sources exist, but split ledger completeness and historical availability timestamps are not established. Not accepted for registration.
- **SSO:** public prices, historical NAVs, split history, event rows and annual tax supplements exist; market-price fills and source-record publication vintages remain unverified. Not accepted for registration.
- **Cash/BIL:** BIL is a viable candidate with public price/distribution/tax sources; it is not the approved selection, and complete actions and point-in-time timestamps remain unverified. Treasury rates are a distinct alternate data model and are archived with daily values but without the required historical publication-vintage evidence. Not accepted for registration.

Smallest next actions: (1) freeze the cash instrument and cash-return definition; (2) obtain and hash the actual State Street distribution/tax workbooks and ProShares split/distribution/tax files; verify every expected SPY/SSO/BIL event against raw bars over the intended range and document the coverage start; (3) find an authoritative full-history SPY/BIL split record or explicitly prove the source's action coverage; (4) build the isolated capture and fixture tests, including a coverage-complete “no action” record, before registering any forward comparison. Until then, missing actions must stop scoring; do not register B5 or the allocation comparison on this path.

Self-review only. No independent review, implementation, test run, database access/write, production activity or registration occurred.

## Action coverage cutoff follow-up (2026-12-03)

`require_action_coverage` now requires a timezone-aware decision timestamp. It checks the full ledger against the external pin, then uses claims and candidate events available at or before that timestamp. Eligible conflicts still fail and resolved events retain their source-qualified pinned identities.

With the new argument wired but before applying the filter, five behavioral checks failed. Late empty coverage and late referenced events were accepted, future claim and event conflicts affected an earlier cutoff, and a timezone-free timestamp was accepted. Exact-boundary availability and future blob integrity already passed with the argument wired. After the fix all 43 targeted synthetic tests passed through the shared 4 GiB test runner. Ruff passed. Source completeness, historical availability and registration remain open. This implementation is self-reviewed.

## Action coverage provenance (2026-12-03)

`read_action_coverage_v1` returns the inclusive requested interval, UTC cutoff and six
instrument/stream entries in manifest order. Each entry holds the first eligible ledger claim
that spans the interval and the source-qualified pins of its in-interval actions. An explicit
empty claim carries its own pin and an empty action tuple. Eligible overlaps are still checked
for conflicts, and partial claims cannot be combined to establish full coverage. The original
action-only API keeps its existing output and uses the last eligible full claim.

The new fixtures first failed because the versioned reader was missing. With the reader in place,
45 targeted tests passed under the shared 4 GiB test runner. The fixtures check that eligible
duplicate and overlapping claims leave the selected pins unchanged, a late overlap becomes a
conflict at its cutoff, and every returned claim or event identity resolves in the externally
pinned ledger and meets the request cutoff. The coverage and event parsers also check the digests
of the exact bytes they read. Ruff passed. This is self-reviewed synthetic evidence. Provider
completeness, historical availability, registration and accounting acceptance remain open.
