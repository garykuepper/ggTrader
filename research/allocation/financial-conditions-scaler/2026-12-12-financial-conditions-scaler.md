# B12 financial conditions scaler input check

- **Classification** Internal quantitative research
- **Date** 2026-12-12
- **Audience** ggTrader owner and research collaborators

This records the first input checks and the failed price reconstruction. The [subsequent score using direct as-traded prices](2026-12-13-financial-conditions-scaler.md) is recorded separately.

## 1. Executive Summary & Core Engine Audit

B12 remains unscored for June 13, 2011 through December 4, 2026. Reversing the dividend adjustments in the SPY price data missed the allowed $0.02 per share on four of five reference dates. The first close came out $0.5550 above the reference, and the largest measured gap was $1.4619. The owner approved stopping before scoring if this check failed. [Registered brief](2026-12-11-financial-conditions-scaler-brief.md) · [Raw reconstruction check](_b12_price_reconstruction_check.json)

The rule keeps 25% in cash when the Chicago Fed's National Financial Conditions Index is above zero and rising, and otherwise uses the target specified in the brief. The dated index readings cover all 808 Thursday decisions under the owner's four-date carry-forward amendment. The benchmark is holding SPY, the fund that tracks the S&P 500. [Registered brief](2026-12-11-financial-conditions-scaler-brief.md) · [Raw input-check JSON](_b12_score_input_check.json)

## 2. Quantitative Performance Context

| Required input | Measured result for 2011-06-13 through 2026-12-04 |
|---|---|
| Thursday decisions | 808 total. 804 have a new release with consecutive readings. On 2012-11-01, 2020-01-02, 2022-12-22 and 2022-12-29, the approved rule keeps the prior target. |
| Regular SPY open and close | 3,874 of 3,894 sessions in Yahoo daily bars through the repository's read-only loader. The 20 missing sessions run from 2026-11-06 through 2026-12-04. |
| Opening-date SPY close cross-check | The database has $97.85 on 2011-06-13 and the saved A23 close is $127.70. The saved file has no opening prices and ends on 2026-10-23. |
| State Street SPY cash payouts | 62 payouts with dates when ownership qualified for payment from 2011-06-17 through 2026-09-18. The last payment is 2026-10-30. Fifteen payouts cross a calendar year between entitlement and payment. |
| Split and dividend tax evidence | Complete split coverage remains unverified. The payout workbook supplies no breakdown of the portion eligible for the lower qualified-dividend tax rate for any of its 62 rows. |

The exact missing sessions, payout dates and input hashes are in the [raw input-check JSON](_b12_score_input_check.json). The historical [ETF source audit](../../audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md) separately found four SPY records in the issuer's 2025 tax workbook and did not verify a complete calendar-year tax series. The issuer's fiscal 2026 report says complete information will accompany its 2026 tax reporting. [SPY fiscal 2026 annual report, U.S. federal tax information](https://www.sec.gov/Archives/edgar/data/884394/000119312526480231/d149828dn30d.htm)

### Owner-approved reconstruction check, 2026-12-12/13

The check used all 62 SPY payouts from the pinned State Street workbook to reverse Yahoo's published dividend adjustments for opens and closes. It began with the last database bar on 2026-11-05, after the last payout's entitlement date, and worked backwards. Two public action histories report zero SPY splits. A split changes the number of shares without changing the value held. [Yahoo adjustment method](https://help.yahoo.com/kb/SLN28256.html) · [Finabase split history](https://finabase.io/symbol/spy/dividends#stock-splits) · [QuoteLinks split history](https://www.quotelinks.com/chart/spy.html)

| Session | Reconstructed close | Saved A23 close | Difference per share | Within $0.02 |
|---|---:|---:|---:|---|
| 2011-06-13 | $128.2550 | $127.7000 | +$0.5550 | No |
| 2016-06-13 | $208.8898 | $208.4500 | +$0.4398 | No |
| 2021-06-14 | $426.2474 | $425.2600 | +$0.9874 | No |
| 2025-06-13 | $598.4619 | $597.0000 | +$1.4619 | No |
| 2026-10-23 | $759.9700 | $759.9700 | $0.0000 | Yes |

The prescribed stop came before fetching the 20 missing sessions or replaying either portfolio. Under the amendment, a future score would treat every SPY cash payout as a qualified dividend taxed at 20% in both portfolios. That assumption replaces the requirement to verify the issuer's dated dividend tax classifications for this comparison. [Accounting amendment](2026-12-11-financial-conditions-scaler-brief.md#owner-approved-accounting-amendment-2026-12-1213) · [Raw reconstruction check](_b12_price_reconstruction_check.json)

No B12 or SPY portfolio was scored for this comparison. Annualized return, the equivalent compound return per year, and its difference from SPY are unavailable. The same applies to the worst fall from a prior peak, Sharpe ratio (return relative to day-to-day variability), terminal account value, portfolio trades, costs, taxes, and the share of replayed weeks at 75% SPY. Whether B12 beat SPY remains unknown.

## 3. Actionable Research Directions

The input checker selects the two newest consecutive Friday readings from the latest release dated on or before each Thursday. It carries the prior target during the four approved weeks or when two positive readings tie. It maps the resulting target to the first regular opening of the following exchange week, including Tuesday after a Monday holiday. Synthetic tests exercise these boundaries and detect an unapproved missing release. [Input checker](code/check_score_inputs.py) · [Synthetic tests](code/tests/test_check_score_inputs.py)

## 4. Completed Research Work

The dated index input passed under the owner's amendment. The older input audit preserves the four fresh-release failures as originally measured. The amended SPY reconstruction check blocked the comparison before any portfolio trades were calculated. The registered window has zero scored runs. [Original NFCI input audit](_nfci_input_audit.json) · [B12 reconstruction check](_b12_price_reconstruction_check.json)

## 5. Operational Roadmap

The registered score requires usable as-traded SPY openings and closes for the full window. The reconstruction failed the owner's price check. The study-specific accounting integration and synthetic execution checks remain to be built once the price evidence can support the brief. [Accounting amendment](2026-12-11-financial-conditions-scaler-brief.md#owner-approved-accounting-amendment-2026-12-1213)

## 6. Contrarian Evaluation & Parked Research

The price series already in the database could produce a return comparison on a shorter window. That would omit 20 registered sessions. Combining the dividend-adjusted history with explicit payouts would also risk counting the same payouts twice. The brief requires the full window and explicit payouts, so there is no substitute performance result.

This report and the accompanying evidence were self-reviewed. Research used the database's read-only connection and saved files. No database writes or broker orders were made.
