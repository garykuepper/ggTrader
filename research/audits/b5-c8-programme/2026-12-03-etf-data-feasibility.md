# ETF and cash data feasibility

Checked 2026-12-03. This is a source inventory and capture-path assessment, not a registered
study. The detailed implementation and fixtures are in the [Task 3 implementation
report](../../../.superpowers/sdd/2026-12-03-b5-c8-full-triage-testing/task-3-implementation-report.md).

## Decision

The file-backed capture path is technically feasible: it can retain immutable source bytes,
observation time, source identifiers and hashes, and can reject missing required actions or
records that were unavailable at the decision time. The synthetic tests establish those code
contracts only. No real source record was collected, no provider coverage claim was validated
against a complete history, and historical first-publication times remain unproven. Data
completeness is therefore **not demonstrated** for SPY, SSO or BIL; do not register a comparison
from this path yet.

The approved design does not select a bill/cash instrument. BIL is a source candidate only.
Treasury bill rates are another possible input, but are not equivalent to an investable bill ETF
return and need a separate accrual, reinvestment and tax model.

## Instrument inventory

| Input | Free public source evidence | What remains unproven |
|---|---|---|
| SPY market prices | Yahoo history exposes daily OHLCV and adjusted price fields. The official [State Street SPY page](https://www.ssga.com/us/en/individual/etfs/state-street-spdr-sp-500-etf-trust-spy) links tax and distribution material. | Raw-price field semantics and point-in-time vintages are not preserved by this capture implementation. No complete authoritative split ledger or no-split attestation was verified. |
| SPY splits | Split effects can be reflected in vendor adjusted prices, but that is not an event ledger. | Full-history event coverage and first publication timestamps. |
| SPY distributions/tax character | State Street's [historical distribution page](https://www.ssga.com/us/en/individual/resources/documents/etf-dividend-distributions) exposes ex-, record- and payable dates, amounts and capital-gain columns; its SPY page links annual ICI tax summaries. State Street states January payments declared in the prior October–December may be taxable in that earlier year. | The full downloadable history was not hashed and reconciled row-by-row. Historical source publication timestamps are absent from the visible event rows. Final annual tax character is retrospective. |
| SSO market prices | Yahoo exposes daily market-price history. ProShares [Data Downloads](https://www.proshares.com/resources/data-downloads) lists historical NAV and performance data, but NAV is not an exchange-price fill series. | A complete, raw daily market-price series with captured point-in-time vintages and event linkage. |
| SSO splits | ProShares offers a split-history CSV. Its official [2020 Form 8937](https://www.proshares.com/globalassets/proshares/form-8937/proshares_form_8937_82020_sso.pdf) documents a 2:1 split; the 2021 [split announcement](https://www.proshares.com/press-releases/proshares-announces-etf-share-splits-122021) includes SSO's 2:1 split before the 2022-01-13 open. | Full split CSV bytes, their complete coverage start and historical publication vintages have not been captured and verified. |
| SSO distributions/tax character | ProShares [SSO page](https://www.proshares.com/our-etfs/leveraged-and-inverse/sso) displays ex-, record- and payable dates, distributions, capital-gain and return-of-capital fields. The [tax supplements](https://www.proshares.com/resources/tax-and-filing-documents/tax-supplements) are made available each year in late January for the prior tax year. | The distribution display is not a durable publication archive. No complete row-level reconciliation or first-publication vintage was demonstrated. Final tax character can arrive after the event year. |
| BIL candidate prices | Yahoo history provides public daily price fields; the official [State Street BIL page](https://www.ssga.com/us/en/institutional/etfs/state-street-spdr-bloomberg-1-3-month-t-bill-etf-bil) links historical distributions and tax documents. The historical distributions table displayed a dated BIL payment when checked. | BIL is not selected. Raw field semantics, point-in-time revisions and complete price/action coverage are not established. |
| BIL candidate actions/tax | State Street distribution rows include event dates and cash amount; annual SPDR tax files are linked from the issuer page. | Complete split history or authoritative no-split attestation; all historical action rows and publication times; final tax character as known at each decision time. |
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
ledger tail. Interrupted final writes are quarantined by digest before the next append. The reader
checks dated coverage evidence separately for every instrument and split/distribution stream;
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
