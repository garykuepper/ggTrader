# C8 SPY and SSO data source decision

**Owner selection (2026-12-09): Option A — Free prospective only (`Massive Stocks Basic`, `$0/month` + `State Street`/`ProShares` issuer supplements).** The owner approved pursuing Option A for forward capture through `2027-09-30`. Under Option A, the `2006-06-21–2026-09-29` historical diagnostic execution opens remain unverified and outside scope. Verified execution prices, complete actions and evidence of when each revision was available are still required from live/licensed endpoints before accounting acceptance or prospective scoring.

| Option | Cost | What it could support | Evidence still required |
|---|---:|---|---|
| A. Free prospective only | $0/month | Massive Stocks Basic plus issuer supplements. Evaluate forward capture from a separately approved prospective start through 2027-09-30. | Basic's rolling two years cannot verify execution opens for the 2006-06-21–2026-09-29 diagnostic. For the forward window, verify open and close construction, availability before orders, action completeness and issuer tax coverage. Retention depends on the applicable license. |
| B. Paid historical and prospective | EODHD All-World $19.99/month or Tiingo Power $30/month | Both document raw daily prices with enough advertised depth to investigate the diagnostic and forward capture. EODHD documents private retention after cancellation and a separate dividend and split feed. | Exact ETF rows, listing-venue price construction and original revision timing remain unverified. Tiingo Power requires deletion when paid access ends and restricts cross-checking other datasets. Its EOD feed lacks payable dates and issuer tax character. |
| C. Read-only and synthetic verification | $0/month | Public documentation, read-only issuer checks and synthetic fixtures. | Historical and forward scoring remain unavailable. |

[Massive stock plans](https://massive.com/pricing), [Massive Market Data Terms, §§1 and 8](https://massive.com/legal/market-data-terms-of-service), [EODHD pricing](https://eodhd.com/pricing), [EODHD retention FAQ](https://eodhd.com/help/storage), [Tiingo pricing](https://www.tiingo.com/pricing), [Tiingo Terms, §1.6](https://www.tiingo.com/tos/)

## Read-only source evidence

**Massive Basic.** Its two-year rolling window covers dates in 2025–2026 as of 2026-12-09 and
can support fetching each new session through 2027-09-30 if the entitlement continues. A request
first made on 2027-09-30 would only reach approximately 2025-09-30, so early 2025 rows would need
to be obtained earlier if needed. A current historical download can supply warm-up values
available by a later decision if verified. It cannot show when the exact historical rows first
appeared. The Dec. 4 review recorded next Eastern midnight. The current FAQ specifies 20:15
Eastern on the session date for Basic REST bars. Either schedule can allow a prior close to
inform the next open or close, provided the exact captured revision is available before the
order cutoff. The same rule covers a schedule with a `t-1` close and `t+1` execution, where
`t` is the intervening trading session. Both reported release times miss a same-session
20:00 Eastern cutoff. Actual SPY and SSO delivery times remain unmeasured.
[History limits](https://massive.com/knowledge-base/article/how-much-historical-stock-data-does-massive-have), [Basic REST timing](https://massive.com/knowledge-base/article/on-the-free-basic-plan-when-can-i-pull-the-previous-trading-days-data)

The aggregate `o` and `c` fields with `adjusted=false` are split-unadjusted. Massive says its
aggregate close may differ from the official listing-exchange close and directs users to the
trades endpoint for the official close. Its Custom Bars documentation says that from 2026-12-07
the daily timestamp denotes 21:00 Eastern on the preceding evening. Map a row to the
requested exchange session explicitly. Basic exposes dividend `ex_dividend_date`,
`pay_date` and unadjusted `cash_amount`, and split `execution_date`, `split_from` and `split_to`.
The vendor describes a two-year Basic window for both action endpoints. Section 1 permits storage
for private, noncommercial use while licensed. Section 8 requires deletion if the license to the
data ends. [Custom Bars](https://massive.com/docs/rest/stocks/aggregates/custom-bars), [official close FAQ](https://massive.com/knowledge-base/categories/trades), [dividends](https://massive.com/docs/rest/stocks/corporate-actions/dividends), [dividend history limits](https://massive.com/knowledge-base/article/does-massive-adjust-historic-dividends-for-splits), [splits](https://massive.com/docs/rest/stocks/corporate-actions/splits), [split history limits](https://massive.com/knowledge-base/article/does-massive-support-normal-and-reverse-splits), [Market Data Terms, §§1 and 8](https://massive.com/legal/market-data-terms-of-service)

**EODHD personal.** The plan lists 30+ years of end-of-day (EOD) prices where available. It
documents regular-session `open` and `close` as raw. Use the JSON dividend fields `date` (ex-date),
`unadjustedValue` (cash per share), `currency` and `paymentDate`, with declaration and record
dates when supplied. The dates can be null. The split endpoint supplies date and ratio. EODHD
permits private storage and comparison for quality checks and states that storage may continue
after cancellation. Public documentation gives general update times. It does not establish that
the two ETF fields represent the required auction prices or expose the exact historical release
of each revision. EODHD's terms also describe indicative prices for contracts for difference,
including those that reference ETFs. Confirm the construction of the specific ETF EOD series
before treating it as an execution reference. [Pricing and history depth](https://eodhd.com/pricing), [EOD schema and timing](https://eodhd.com/financial-apis/api-for-historical-data-and-volumes), [price methodology](https://eodhd.com/help/methodology), [action schema](https://eodhd.com/financial-apis/api-splits-dividends), [terms](https://eodhd.com/financial-apis/terms-conditions), [personal use](https://eodhd.com/help/personal-use), [retention](https://eodhd.com/help/storage)

**Tiingo Power.** EOD documents `open`, `close`, `splitFactor` and `divCash`, and a general
evening update schedule. It provides no separately timed payable or tax classification fields
in the checked schema. Section 1.6(a) prohibits durable storage on Starter. For Power, §1.6(b)
requires deletion when paid access ends, and §1.6(c) restricts using the data to validate,
reconcile or confirm another dataset. No fresh Tiingo API comparison was run. The Dec. 5
transient check is prior evidence under the account-specific circumstances recorded at the time.
[EOD schema](https://www.tiingo.com/documentation/end-of-day), [Terms, §1.6(a)–(c)](https://www.tiingo.com/tos/), [Dec. 5 check](2026-12-04-etf-price-provider-follow-up.md#in-memory-api-feasibility-check--2026-12-05)

**UPRO availability for B13.** ProShares lists inception on 2009-06-23 and EODHD catalogs
`UPRO.US`. That limits any real-fund history to June 2009 or later. Massive Basic can at most
offer its rolling two-year entitlement. A Massive request without credentials returned HTTP 401
and an EODHD public demo request returned HTTP 403. Full as-traded price, action and revision
coverage from inception remains unverified. UPRO is outside the C8 SPY/SSO source contract.
[ProShares UPRO factsheet](https://prod.proshares.com/globalassets/proshares/fact-sheet/prosharesfactsheetupro.pdf#page=1), [EODHD UPRO catalog](https://eodhd.com/financial-summary/UPRO.US)

## Issuer and vendor reconciliation

The inclusive check window is **2006-06-21–2026-09-29** for both ETFs. Public issuer responses
were processed in memory. For distributions, the intended comparison joins instrument and
ex-date, then compares the original cash per share within $0.000005 and checks payable dates
where both sources provide them. For splits, compare effective session and new-to-old share ratio.

| Evidence | What was checked | Result |
|---|---|---|
| SPY issuer distributions | Select SPY in the State Street workbook's `dividend` sheet, filter by ex-date and count nonzero dividends and missing payable dates. | 81 nonzero rows with payable dates, from 2006-09-15 to 2026-09-18. The Dec. 9 workbook SHA-256 is `8a040bab43d28f3207ef5d9d9af67483909800e17766201f548e9f9aa8e571c6`. The Dec. 3 workbook hash in the contract identifies a different file version. |
| SPY issuer versus vendor | Prior Dec. 5 in-memory comparison for 2011-03-01–2026-04-30. | All 61 SPY ex-dates and amounts matched within $0.000005. No discrepancy was found in that comparison. The full-window comparison remains unverified. |
| SSO issuer distributions | Query the fund page's annual distribution-summary endpoint for each year 2006–2026. Filter on `ExDate` and count distinct dates with nonzero `CashDividendPerShare`. | 46 rows on distinct ex-dates, all with payable dates, from 2013-03-20 to 2026-09-23. The endpoint returned empty arrays for 2006–2012. This leaves the full 71-row comparison against the Dec. 5 Tiingo count unresolved. Comparing counts alone cannot identify missing or differing payments. |
| SSO issuer versus vendor splits | Filter the ProShares CSV by SSO and compare dates and ratios to the prior Dec. 5 Tiingo observations. | The re-fetched CSV matches the Dec. 3 hash. The four issuer dates match the prior vendor observations: 2015-05-20, 2020-08-18, 2022-01-13 and 2025-11-20. The issuer lists all four as 2:1 forward splits. The prior note explicitly records the vendor factor of 2.0 for 2025-11-20. The other three vendor factors and historical release times remain unverified. |

[State Street workbook](https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-etf-historical-distributions.xlsx), [ProShares SSO distributions](https://www.proshares.com/our-etfs/leveraged-and-inverse/sso), [issuer endpoint example](https://www.proshares.com/api/distributionsummary/?fund=SSO&year=2025), [ProShares splits CSV](https://accounts.profunds.com/etfdata/etf_splits.csv), [Dec. 5 vendor observations](2026-12-04-etf-price-provider-follow-up.md#in-memory-api-feasibility-check--2026-12-05)

Massive daily bars for SPY/SSO, dividends for both, and SSO splits returned HTTP 401 without
credentials. The same request types returned HTTP 403 for the public EODHD demo token, which
does not cover these symbols. The denials establish an access boundary. Full issuer-to-vendor
reconciliation, a complete SPY split claim, exact execution-price semantics and revision timing
remain unverified. Annual issuer tax classifications have their own release dates. The ProShares
public ICI archive lists 2014–2025 and does not cover the entire diagnostic period.
[EODHD demo scope](https://eodhd.com/help/plans), [ProShares issuer tax supplements](https://www.proshares.com/resources/tax-and-filing-documents/tax-supplements)

## Approval and source pin

Record the owner's explicit option and tier before any purchase or durable capture. A or B
still requires the provider and issuer checks in the linked `C8DataSpec`. An approved revision
must pin the endpoints and terms, trade-session rules, exact evidence hashes and ledger head.
The prospective start remains subject to separate approval and must follow registration.
[C8 source schema](2026-12-03-prospective-capture-contract.md#c8-spy-and-sso-source-contract)

## Authenticated Option A pilot verification — 2026-12-09

Following owner authorization of the Option A pilot, authenticated live verification ran on
**2026-12-09** (`2026-12-10T01:12Z`, before Massive Basic's 20:15 ET release for `2026-12-09`):

- **Access & rate limit:** Stocks Basic (`$0/month`) enforces a 5 requests/minute cap (`HTTP 429`
  without `>= 13 s` request spacing). Public ProShares distribution and split endpoints require a
  standard non-default `User-Agent` header (`HTTP 403` against default `Python-urllib`).
- **2-year OHLC & calendar alignment (`2024-12-09–2026-12-08`):** `v2/aggs/ticker/{SPY,SSO}` with
  `adjusted=false` returned **501 / 501** NYSE trading sessions with zero missing or extra dates
  against `pandas_market_calendars` `"NYSE"`. Custom Bars timestamps shifted from `00:00 ET`
  (through `2026-12-04`) to `21:00 ET` prior evening starting `2026-12-07` (`UTC` date equals the
  NYSE session across all 501 bars), whereas `v2/aggs/grouped/.../2026-12-08` returns `20:00 ET`
  close (`01:00Z` next UTC date). `v1/open-close/{SPY,SSO}/2026-12-08?adjusted=false` returned
  exact raw `open`/`close` matching `v2/aggs` identically to the cent for both `SPY` and `SSO`,
  and `SSO`'s `2025-11-20` `2:1` split remained raw (unadjusted ~0.5x step across the ex-date).
- **Distributions & splits reconciliation:** All 8 `SPY` cash dividends (`2024-12-20–2026-09-18`)
  matched the State Street workbook (`sha256: 8a040bab43d28f3207ef5d9d9af67483909800e17766201f548e9f9aa8e571c6`)
  to 6 decimal places on ex-date, payable date, and nominal amount. All 4 `SSO` `2:1` forward splits
  matched ProShares (`sha256: 0b5de5b7...`). Massive `v3/reference/dividends` returned nominal
  unadjusted `SSO` amounts (`2024-12-23–2026-09-23`), while ProShares' `distributionsummary` API
  retro-adjusts pre-`2025-11-20` amounts by cumulative future split factor `2.0`; dividing Massive's
  nominal cash by future split factors reconciled all 8 `SSO` payouts to within `$1e-6`.
- **Q4 `SPY` declaration-date finding:** Massive places State Street's January annual distribution
  schedule date (`2024-01-05`, `2025-01-09`, `2026-01-02`) in `declaration_date` for `SPY`. Because
  cross-year January-paid RIC recognition under IRC §852(b)(7) requires an October–December declaration,
  prospective capture must attach an explicit attested issuer `declaration` record for December `SPY`
  Q4 payouts (upcoming around `2026-12-18`), and the Option A runner fails closed without one.
- **Pinned local pilot ledger:** Captured 3,039 records under `.gitignore`d `data/c8_option_a/`
  (`final_record_sha256: 7b0914af4e212b0724c7dccaa0a51d2486c8b5f720c50fb5ae55ac4179e6c983`); see the
  [pilot summary](../../allocation/sso-allocation-review/_sso_allocation_option_a_pilot.json). Historical
  `2006-06-21–2024-12-06` execution opens remain outside Option A's 2-year window and unverified.
