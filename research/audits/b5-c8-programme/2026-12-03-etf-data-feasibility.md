# ETF and cash data feasibility

2026-12-03: The synthetic ETF coverage reader rejects duplicate event IDs in a claim and tests source-specific claim selection and blob integrity after ledger verification. Verified provider completeness and historical availability remain open; registration stays blocked.


## BIL split and saved-price check (2026-12-03)

The issuer's [2017 Form 8937](https://www.ssga.com/library-content/products/fund-docs/etfs/us/tax-documents/SPDR-Bloomberg-Barclays-1-3-Month-T-Bill-ETF-2017-Form-8937.pdf), page 1 items 8–16, identifies BIL and a 1-for-2 reverse split effective 2017-11-30. It says two old shares became one and total basis was unchanged. The inspected PDF SHA-256 is `e1b28c61ea9e73051cd7f34a8b8d310cb37e6b54aaa2b5793805784c9308fb55`; it was retrieved and visually inspected, not added to the repository. This proves an event, not a complete split ledger or the original publication time of the form.

An [issuer announcement republished on 2017-11-15](https://www.streetinsider.com/Press%2BReleases/State%2BStreet%2BGlobal%2BAdvisors%2BAnnounces%2BETF%2BShare%2BSplits/13511071.html) lists the 2017-10-30 pre-split BIL price as $45.74 and the post-split equivalent as $91.48. The saved `data/external/a23_inputs/BIL.csv` records $91.480003 on 2017-10-30, consistent with split normalization rather than an as-traded close. The A23 CSV files contain date, close and dividend columns, not raw opens, action identifiers or historical availability vintages. This comparison is not a validation of every price or distribution. Do not use these closes as raw execution prices without further evidence.

The tracked October issuer workbook has 136 SPY and 232 BIL rows; all 136 SPY ex-dates overlap A23 but some amounts differ. All 126 BIL ex-dates with nonzero values in the workbook’s `DIVIDEND ($)` column overlap nonzero A23 dividend dates. The remaining 106 rows have zero dividend amounts; one has a nonzero capital-gain distribution. A23 marks two of those zero-dividend ex-dates as nonzero dividends; one is that capital-gain record, and the other remains unreconciled. This comparison uses ex-dates, not payment dates. These checks do not establish historical first-publication times, complete action coverage or a usable point-in-time price path. Registration and scoring remain blocked. This follow-up is self-reviewed.


Owner decision 2026-12-03: investigate BIL and a Treasury-bill rate proxy as separate B5 research cases, and show both studies’ drawdown and after-tax return trade-offs without a numerical pass bar. The proxy needs an explicit yield-to-return convention, availability timing and tax treatment. These choices do not approve registration, trades or an allocation change.

Checked 2026-12-03. This is a source inventory and capture-path assessment, not a registered
study. The detailed implementation and fixtures are in the [Task 3 implementation
report](../../../.superpowers/sdd/2026-12-03-b5-c8-full-triage-testing/task-3-implementation-report.md).

## Decision

The file-backed capture path is technically feasible: it can retain immutable source bytes,
observation time, source identifiers and hashes, and can reject missing required actions or
records that were unavailable at the decision time. The synthetic tests establish those code
contracts only. Public source files were downloaded to scratch for verification, but no record
was ingested into the capture path, no provider coverage claim was validated against a complete
history, and historical first-publication times remain unproven. Data
completeness is therefore **not demonstrated** for SPY, SSO or BIL; do not register a comparison
from this path yet.

The owner selected BIL and a Treasury-bill rate proxy as separate research cases. Their executable input definitions and source coverage remain unfrozen. A rate proxy is not equivalent to an investable bill ETF return and needs a separate accrual, reinvestment and tax model.

## Issuer source verification (2026-12-03)

The Task 3 read-only audit downloaded and locally checked the primary files named below. SHA-256
and row/date checks identify the exact snapshots inspected; they do not establish complete
provider coverage or when any historical row first became public. HTTP `Last-Modified` and ETag
are response metadata for the current file version only. The public issuer pages confirm that
these file types are offered: [State Street distributions](https://www.ssga.com/us/en/individual/resources/documents/etf-dividend-distributions),
[State Street SPY page](https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy),
[ProShares data downloads](https://www.proshares.com/resources/data-downloads), and
[ProShares tax supplements](https://www.proshares.com/resources/tax-and-filing-documents/tax-supplements).
The ProShares archive says annual ICI supplements are made available in late January for the
prior tax year and lists 2014–2025. These are accessible issuer files, not verified complete,
point-in-time event histories.

| File snapshot | Locally verified scope | SHA-256 | What it supports / does not support |
|---|---|---|---|
| State Street historical distributions XLSX | `dividend` sheet, 13,554 rows including header; SPY 136 rows, ex-dates 1993-03-19–2026-09-18; BIL 234 rows, 2007-07-02–2026-12-01 | `8a300282cc92565346d8e0a9d0bacda343524d6c6e168fe331e8f13deb139837` | Dated event amounts and tax-gain columns in the current workbook. The file has no row publication timestamps; blank gain cells do not attest to zero or complete coverage. HTTP Last-Modified `2026-12-02 05:32:45 GMT`, ETag `0x8DF5035B1A49A9A`. |
| State Street ICI primary XLSX | `2025 ICI Primary`, 1,546 worksheet rows; report date 2026-01-20 | `16e471468cd1a66729837234c280799264232318bdb4b0928d6f7844b45bc3b0` | 2025 retrospective tax allocation, with status-bearing rows and no per-row publication time. |
| State Street ICI secondary XLSX | `Secondary Layout`, 3,932 worksheet rows; title states 2025, report date 2026-01-27 | `b3774a6fc951f299a1136adfd95db2c27c72bef82f964386d5777bad025cff86` | A second current tax layout, not a historical point-in-time archive. |
| ProShares split-history CSV | 379 rows including header; four SSO records, each forward 2:1: 2015-05-20, 2020-08-18, 2022-01-13, 2025-11-20 | `0b5de5b78ccefc166a57f6c16a2da779e701bf5f8db92009b15d86383ee7d7be` | Confirms these SSO split rows in the inspected snapshot. It does not state SSO inception coverage or per-row publication time. No SPY or BIL split ledger or authoritative no-split attestation was found. |
| ProShares historical NAV CSV | 534,806 rows including header; SSO 5,147 daily rows, 2006-06-19–2026-12-02 | `c3e9a00ecf734ceb31bf68d1ee64f86a9164a68f2050fd6e60433d802def98a1` | Fund NAV history only; it is not exchange OHLC or an executable market-price series. |
| ProShares 2025 ICI primary XLSX | `Tax Primary_Sum Formulas`, 1,015 worksheet rows; four SSO entries dated 2025-03-26, 2025-06-25, 2025-09-24, 2025-12-24 | `e0361a74e3db274b9bbf55bbfcda24e235e4de50ee19c6fa9a6b7dc48b257e3f` | Current retrospective 2025 tax evidence. It cannot be projected into earlier decision dates; no row publication timestamps. |

The SPY and BIL distribution XLSX rows are accessible evidence, but the observed ranges are not
an issuer attestation that every event is present. SPY and BIL split coverage is specifically
unresolved; an adjusted-price series cannot substitute for a dated split ledger. SSO has split
events in the current CSV, but the issuer file does not establish complete inception coverage or
historical availability. BIL remains **provisional** and is not the selected cash instrument.
Until these scope and availability gaps close, use the snapshots for discovery or fixtures only;
do not register or score a historical comparison from them.

The downloaded files were kept in `/tmp/b5c8-task3/`, not in the repository. Retrieval response
dates were 2026-12-03 21:11–21:13 UTC. Exact issuer URLs and the remaining gaps are also itemized
in the Task 3 source-verification work record.

## Independent event and raw-price follow-up (2026-12-03)

The [Options Clearing Corporation (OCC) notice 57588](https://infomemo.theocc.com/infomemos?number=57588), dated 2025-11-07, independently reports SSO's 2-for-1 split, ex-date 2025-11-20, record date 2025-11-18 and payable date 2025-11-19. The 2025-11-20 ratio and date agree with the current ProShares split CSV. The OCC document is an independent clearinghouse notice about the issuer-announced event; it is not an independent observation of every transaction or evidence of all other events. Its date does not establish an intraday publication time or prove availability before a particular decision. A direct download from OCC returned HTTP 403; the [MIAX-hosted copy](https://www.miaxglobal.com/sites/default/files/alert-files/SSO_Split_57588.pdf) was retrieved 2026-12-03 23:36:28 UTC, SHA-256 `8af553d46e26284fbc1657be066ed4c5cbb3e7704be2171ddbefcd699ca6a247c`. The matching [issuer CSV](https://accounts.profunds.com/etfdata/etf_splits.csv), retrieved 2026-12-03 23:36:21 UTC, SHA-256 `0b5de5b78ccefc166a57f6c16a2da779e701bf5f8db92009b15d86383ee7d7be`, contains four SSO events dated 2015-05-20 through 2025-11-20; this comparison checks one event only. The [SEC-hosted issuer announcement](https://www.sec.gov/Archives/edgar/data/1415311/000119312525264886/d904599dex991.htm) is dated 2025-11-04 and agrees on that split, but is the issuer's own statement, not an independent source. None of these establish a complete split history.

[Alpha Vantage's API documentation](https://www.alphavantage.co/documentation/) states that `TIME_SERIES_DAILY` returns raw, as-traded daily open, high, low, close and volume; it says the free compact response covers the latest 100 observations, while full history needs a premium key. The adjusted endpoint, which also lists splits and dividends, is described as premium. The documentation snapshot was retrieved 2026-12-03 23:36:21 UTC, SHA-256 `8b1b935dcf3b7b845d8a2e2ae2871e3fadb6916f3ced5d5db47199ef1c25f322`. No ETF bars were downloaded or validated, and the documentation's present wording does not establish past publication time, historical revisions, complete fund coverage or an executable fill. Thus this source does not provide the needed free full diagnostic-window evidence. No decision-window dates have been frozen here.

The [State Street distribution workbook](https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-etf-historical-distributions.xlsx) was retrieved again 2026-12-03 23:36:21 UTC and matches the prior snapshot SHA-256 `8a300282cc92565346d8e0a9d0bacda343524d6c6e168fe331e8f13deb139837`. Its observed SPY and BIL ranges remain those above; no independent primary-source distribution reconciliation or complete split ledger was established for either. No absence of an event is inferred from silence. All follow-up files are scratch-only under `/tmp/b5c8-task3-followup/`. This follow-up is self-reviewed, not independent review. Registration remains blocked for all three instruments, and BIL remains provisional. No backtest or live collector was run.

## Retrieval provenance

The following metadata was captured contemporaneously; timestamps describe the retrieved file versions, not first availability of their individual rows. The downloaded files are not tracked.


All paths below are under `/tmp/b5c8-task3/`. Retrieval response `Date` was 2026-12-03 21:11–21:13 UTC. `Last-Modified` and ETag below are HTTP metadata for the downloaded file version only, not event publication times.

- `ssga-distributions.xlsx` — SHA-256 `8a300282cc92565346d8e0a9d0bacda343524d6c6e168fe331e8f13deb139837`; one `dividend` sheet, 13,554 rows including header. The downloaded file's SPY subset has 136 rows (oldest ex-date 1993-03-19; latest 2026-09-18), BIL has 234 (oldest 2007-07-02; latest 2026-12-01). HTTP `Last-Modified: Wed, 02 Dec 2026 05:32:45 GMT`; ETag `"0x8DF5035B1A49A9A"`.
- `ssga-tax-primary.xlsx` — SHA-256 `16e471468cd1a66729837234c280799264232318bdb4b0928d6f7844b45bc3b0`; sheet `2025 ICI Primary`, 1,546 worksheet rows, title states 2025, report date 2026-01-20. HTTP `Last-Modified: Tue, 03 Feb 2026 21:24:53 GMT`; ETag `"0x8DE636AABAADA60"`.
- `ssga-tax-secondary.xlsx` — SHA-256 `b3774a6fc951f299a1136adfd95db2c27c72bef82f964386d5777bad025cff86`; sheet `Secondary Layout`, title states 2025, report date 2026-01-27. HTTP `Last-Modified: Tue, 03 Feb 2026 21:33:51 GMT`; ETag `"0x8DE636BEC7D185E"`.
- `proshares-splits.csv` — SHA-256 `0b5de5b78ccefc166a57f6c16a2da779e701bf5f8db92009b15d86383ee7d7be`; 379 rows including header, overall file's oldest split date 2010-04-15; four SSO rows, all forward ratio 2, dated 2015-05-20, 2020-08-18, 2022-01-13 and 2025-11-20. HTTP `Last-Modified: Thu, 03 Dec 2026 10:00:45 GMT`; ETag `"64ae-661b7d54d0a07"`.
- `proshares-nav.csv` — SHA-256 `c3e9a00ecf734ceb31bf68d1ee64f86a9164a68f2050fd6e60433d802def98a1`; 534,806 rows including header; SSO subset 5,147 rows from 2006-06-19 through 2026-12-02. HTTP `Last-Modified: Thu, 03 Dec 2026 00:44:32 GMT`; ETag `"32932ac-661b0101f6297"`. This is NAV history, not market-price OHLC.
- `proshares-tax-primary-2025.xlsx` — SHA-256 `e0361a74e3db274b9bbf55bbfcda24e235e4de50ee19c6fa9a6b7dc48b257e3f`; sheet `Tax Primary_Sum Formulas`, 1,015 rows. Four SSO rows for the 2025 ex-dates listed above. Its official source URL was retrievable directly even though the web viewer does not render XLSX files.

## Exact issuer URLs checked

- State Street current SPY fund page and linked documents: https://www.ssga.com/us/en/individual/etfs/state-street-spdr-sp-500-etf-trust-spy
- State Street current BIL fund page and linked documents: https://www.ssga.com/us/en/institutional/etfs/state-street-spdr-bloomberg-1-3-month-t-bill-etf-bil
- State Street distributions landing page: https://www.ssga.com/us/en/individual/resources/documents/etf-dividend-distributions


- [State Street current SPY fund page and linked documents](https://www.ssga.com/us/en/individual/etfs/state-street-spdr-sp-500-etf-trust-spy)
- [State Street current BIL fund page and linked documents](https://www.ssga.com/us/en/institutional/etfs/state-street-spdr-bloomberg-1-3-month-t-bill-etf-bil)
- [State Street distributions landing page](https://www.ssga.com/us/en/individual/resources/documents/etf-dividend-distributions)
- [State Street historical distribution workbook](https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-etf-historical-distributions.xlsx)
- [State Street ICI tax primary workbook](https://www.ssga.com/library-content/products/fund-docs/etfs/us/tax-documents/SPDR_ICI_Tax_Summary_Primary.xlsx)
- [State Street ICI tax secondary workbook](https://www.ssga.com/library-content/products/fund-docs/etfs/us/tax-documents/SPDR_ICI_Tax_Summary_Secondary.xlsx)
- [BIL's linked 2017 Form 8937](https://www.ssga.com/library-content/products/fund-docs/etfs/us/tax-documents/SPDR-Bloomberg-Barclays-1-3-Month-T-Bill-ETF-2017-Form-8937.pdf)
- [ProShares SSO fund page](https://www.proshares.com/our-etfs/leveraged-and-inverse/sso)
- [ProShares data download catalog](https://www.proshares.com/resources/data-downloads)
- [ProShares split history CSV](https://accounts.profunds.com/etfdata/etf_splits.csv)
- [ProShares historical NAV CSV](https://accounts.profunds.com/etfdata/historical_nav.csv)
- [ProShares tax supplement archive (2014–2025)](https://www.proshares.com/resources/tax-and-filing-documents/tax-supplements)
- [ProShares 2025 ICI primary workbook](https://www.proshares.com/globalassets/proshares/documents/tax/ici_primary_2025.xlsx)
- [ProShares 2025 ICI secondary workbook (linked by the archive)](https://www.proshares.com/globalassets/proshares/documents/tax/ici_secondary_2025.xlsx)
- [ProShares distribution schedule](https://www.proshares.com/resources/distributions/distribution-schedule)
- [ProShares distribution FAQs, including ex-date/record/payable meaning](https://www.proshares.com/resources/distributions/distribution-faqs-general)
- [ProShares 2020 SSO split Form 8937](https://www.proshares.com/globalassets/proshares/form-8937/proshares_form_8937_82020_sso.pdf)
- [ProShares December 2021 SSO split announcement (effective 2022-01-13)](https://www.proshares.com/press-releases/proshares-announces-etf-share-splits-122021)

## Instrument inventory

| Input | Free public source evidence | What remains unproven |
|---|---|---|
| SPY market prices | Yahoo history exposes daily OHLCV and adjusted price fields. The official [State Street SPY page](https://www.ssga.com/us/en/individual/etfs/state-street-spdr-sp-500-etf-trust-spy) links tax and distribution material. | Raw-price field semantics and point-in-time vintages are not preserved by this capture implementation. No complete authoritative split ledger or no-split attestation was verified. |
| SPY splits | Split effects can be reflected in vendor adjusted prices, but that is not an event ledger. | Full-history event coverage and first publication timestamps. |
| SPY distributions/tax character | State Street's [historical distribution page](https://www.ssga.com/us/en/individual/resources/documents/etf-dividend-distributions) exposes ex-, record- and payable dates, amounts and capital-gain columns; its SPY page links the current [ICI primary](https://www.ssga.com/library-content/products/fund-docs/etfs/us/tax-documents/SPDR_ICI_Tax_Summary_Primary.xlsx) and [secondary](https://www.ssga.com/library-content/products/fund-docs/etfs/us/tax-documents/SPDR_ICI_Tax_Summary_Secondary.xlsx) tax summaries. A downloaded workbook snapshot was hashed and its SPY rows/date bounds checked (see issuer source verification above). | Observed rows are not an issuer completeness attestation. Historical source publication timestamps are absent from event rows. Final annual tax character is retrospective. |
| SSO market prices | Yahoo exposes daily market-price history. ProShares [Data Downloads](https://www.proshares.com/resources/data-downloads) lists historical NAV and performance data, but NAV is not an exchange-price fill series. | A complete, raw daily market-price series with captured point-in-time vintages and event linkage. |
| SSO splits | ProShares offers the [split-history CSV](https://accounts.profunds.com/etfdata/etf_splits.csv). Its official [2020 Form 8937](https://www.proshares.com/globalassets/proshares/form-8937/proshares_form_8937_82020_sso.pdf) documents a 2:1 split; the 2021 [split announcement](https://www.proshares.com/press-releases/proshares-announces-etf-share-splits-122021) includes SSO's 2:1 split before the 2022-01-13 open. The inspected CSV snapshot contained four 2:1 SSO events (see table above). | The snapshot does not state complete coverage from SSO inception or historical publication vintages. |
| SSO distributions/tax character | ProShares [SSO page](https://www.proshares.com/our-etfs/leveraged-and-inverse/sso) displays ex-, record- and payable dates, distributions, capital-gain and return-of-capital fields. The [tax supplements](https://www.proshares.com/resources/tax-and-filing-documents/tax-supplements) are made available each year in late January for the prior tax year. | The distribution display is not a durable publication archive. No complete row-level reconciliation or first-publication vintage was demonstrated. Final tax character can arrive after the event year. |
| BIL candidate prices | Yahoo history provides public daily price fields; the official [State Street BIL page](https://www.ssga.com/us/en/institutional/etfs/state-street-spdr-bloomberg-1-3-month-t-bill-etf-bil) links historical distributions and tax documents. The historical distributions table displayed a dated BIL payment when checked. | BIL is a selected research case, not an approved registration. Raw field semantics, point-in-time revisions and complete price/action coverage are not established. |
| BIL candidate actions/tax | State Street distribution rows include event dates and cash amount; annual SPDR tax files are linked from the issuer page, with a [2017 Form 8937](https://www.ssga.com/library-content/products/fund-docs/etfs/us/tax-documents/SPDR-Bloomberg-Barclays-1-3-Month-T-Bill-ETF-2017-Form-8937.pdf) available. The inspected distribution workbook snapshot contains 234 BIL rows (see above). | Complete split history beyond the documented 2017 reverse split; complete historical action rows and publication times; final tax character as known at each decision time. BIL is a selected research case, not an approved registration. |
| Treasury cash-rate alternative | Treasury's [CSV archive](https://home.treasury.gov/interest-rates-data-csv-archive/) lists daily bill-rate series, including dated archives through 2024; the [current rates page](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_t) is a separate live series. | A bill rate is not ETF price total return. Historical publication vintages, cash accrual convention, reinvestment, taxable treatment and source continuity still need a specified model. |

The issuer pages demonstrate that useful public record types exist; they do not by themselves prove
complete, point-in-time data. Tax files are retrospective, and current dynamic pages may change.
The capture contract uses actual observation time for availability unless a source publication
timestamp is tied to the SHA-256 of the exact captured revision. A later correction that carries
an earlier, unversioned publication timestamp therefore remains unavailable until its observed
time. A backfill retrieved today cannot be treated as available on its historical event date.

## Read-only capture contract

`src/ggTrader/lab/etf_capture.py` fixes the instrument manifest to `SPY`, `SSO`, `BIL`, with BIL
marked provisional. A capture directory stores immutable raw response blobs by SHA-256 and an
append-only hash-chained `observations.jsonl`. Records include instrument, record kind, source and
source identifier, `observed_at_utc`, optional revision-bound `published_at_utc`, raw digest and
manifest identity. The verifier checks the manifest, record chain and raw blob hashes against a
count and final-hash pin retained outside the capture directory; this detects removal of a valid
ledger tail. Interrupted final writes are quarantined by digest before the next append. Action
coverage requires an explicit timezone-aware decision timestamp. The reader verifies the full
pinned ledger, then checks only claims and candidate action records available at or before that
timestamp. It checks dated coverage separately for every instrument and split/distribution stream;
coverage evidence names its source and source record, and a complete interval with an empty event
list is the explicit no-action case. This is separate from the normal stock collector, live
paper-price chain and database.

A future research reader should use only local captured files, retain the count/hash pin separately,
verify the manifest, ledger and raw blobs, then check dated coverage and time cutoffs. Stop before
scoring if a required bar/action/tax/rate record is missing or a source conflict is unexplained. An
empty action set is a verified zero only when source evidence attests the full interval for that
instrument and action stream. A corrected source response is a new capture; old blobs and records
remain untouched. Use one capture writer because concurrent append behavior has not been validated.

Execution sizing accepts raw prices only. Use raw market prices with explicit distributions **or**
a documented total-return adjusted series, never both in the same return; the helper rejects an
adjusted close plus separate distributions. Use split events to convert shares, prices and
per-share basis. Keep final tax character in the annual accounting layer. Size an order using a
dated, available raw reference price and a frozen cash buffer; a later fill can change realized
cash and exposure, but cannot change the submitted quantity.

## Capture-to-accounting assessment (2026-12-03)

**No verified bridge exists; registration and scoring remain blocked.** This assessment is
self-reviewed. The current issuer snapshots have not been ingested as pinned capture records.
The synthetic capture fixtures establish integrity and exercise selection, but they are not
verified historical market evidence. Do not pass capture labels or caller-supplied `raw` labels
into the synthetic accounting path as proof of provenance.

| Boundary | What the existing code establishes | Gap before a verified bridge |
|---|---|---|
| Ledger and availability | `verify_ledger` checks the externally pinned chain, manifest and blob digests; `select_revision` selects a revision at a cutoff. | The writer supplies source identity, observation and optional publication metadata. Hashes prove the captured bytes did not change, not that their source, timestamps or contents are true. Establish trustworthy source and timestamp evidence; pin the selected revision and cutoff alongside every derived input. |
| Action completeness | `require_action_coverage` verifies the full pinned ledger, filters both claims and events at an explicit decision cutoff, resolves source-qualified identities and compares eligible overlapping claims. `read_action_coverage_v1` also returns the requested interval and cutoff, and the first eligible full-interval claim pin in ledger order per instrument and stream, even for explicitly empty claims. Action pins belong to the selected claim source. | A captured `complete: true` claim still needs independent evidence of interval completeness. The cutoff uses the recorded observation time or an exact revision’s publication time, so genuine historical availability still depends on trustworthy source evidence. |
| Distribution entitlement | The coverage parser checks an effective date, positive amount and nonempty tax-character string; it returns identities. | It does not require or validate a payable date, define whether effective date means ex-date, map tax character to the accounting model's Boolean classification, or prove that classification was known by ex-date. `OpeningBook.entitle_dividend` requires those fields, held shares and known date, but accepts caller-provided identifiers and source text. Bind validated, source-specific parsed fields and their revision to the accounting event; fail on missing, late, conflicting or unsupported classifications. The current retrospective annual tax files cannot simply be assumed known on ex-date. |
| Splits and prices | Split claims include a ratio; `ExecutionReference` and `value_with_receivables` reject a price basis other than the string `raw`. | There is no verified parser or schema binding a daily-bar value, instrument, trading date and market-price basis to a selected raw blob. A label does not show that a vendor field is unadjusted or executable. Prove source-specific semantics and date/cutoff alignment, then apply each supported split chronologically to holdings and basis; reject missing or ambiguous records. NAV is not an exchange fill. |
| Accounting integration | The synthetic book can record an entitlement and pay it on the payable date. | Direct actions can bypass its close-and-fund operation; opening receivables and nonzero prior tax history are unsupported, and a same-symbol same-ex-date second entitlement is rejected. A bridge must preserve accounting chronology, coverage, event identity and audit pins across the whole path, with atomic failure tests and independent review. |

No adapter was added: accepting the present data shapes would turn unverified assumptions into
apparently verified accounting inputs. The next useful implementation needs a specified provider
schema and independently supported field semantics, trustworthy time evidence, coverage rules,
and a policy for tax classifications arriving after ex-date. First prove these with isolated
fixtures, including missing payable dates, adjusted-price masquerading as raw, late revisions,
incomplete coverage and conflicting events. Ingesting sources into the capture path or deploying live collection requires
separate authorization. Existing synthetic APIs remain callable and do not themselves enforce this
registration gate; callers must not treat them as verified integration.

## Registration gate

- SPY: **blocked** — complete split/action coverage and historical publication availability are
  unproven.
- SSO: **blocked** — raw market-price completeness and point-in-time event vintages are unproven.
- Cash: **blocked** — cash instrument/return definition is not frozen. BIL's complete actions and
  availability vintages are also unproven; Treasury rates require a different return/tax model.

Smallest next actions: choose the cash instrument/definition; capture and hash the actual issuer
price/action/tax files; reconcile every expected record over the intended coverage range; establish
complete split coverage for SPY and BIL; and prove source publication timing or begin an explicitly
forward-only availability record. Until then, missing required data stops scoring and registration
remains blocked.
