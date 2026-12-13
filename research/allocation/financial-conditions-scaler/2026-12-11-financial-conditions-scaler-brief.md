# Brief for the B12 financial conditions scaler

**Status** The approved comparison was scored once. The first price reconstruction failed, and the direct Yahoo capture matched the saved close on every reference date. [Scored result](2026-12-13-financial-conditions-scaler.md) · [Failed reconstruction](_b12_price_reconstruction_check.json)

**Study** Allocation, one fixed comparison, written 2026-12-11.

**Decision** The owner decides whether one weekly rule for reducing exposure to SPY, the ETF that tracks the S&P 500, earns further research after a taxable comparison with holding SPY.

## 0. Registered parameters

- eval_start: 2011-06-13
- eval_end: 2026-12-04
- max_leverage: 1.0
- benchmark: SPY buy and hold on identical dates with the same trading cost and tax rules
- costs: 5 basis points in fees plus 5 basis points of adverse price movement per purchase or sale
- family_size: 1
- seed: none

## 1. Question and fixed comparison

Does holding less SPY as financial conditions tighten increase the annualized return, the equivalent compound return per year, after trading costs and taxes? Compare one rule with holding SPY. The input is the Chicago Fed National Financial Conditions Index (NFCI), a weekly measure of financial conditions across markets and banks. A positive number means conditions are tighter than their historical average. The comparison excludes ANFCI, the version of the index adjusted for the economy, and high-yield spreads, the extra yield lower-rated corporate debt pays over safer debt. It also excludes the B5 volatility rule, which changes exposure based on the size of recent price swings. [Chicago Fed explanation](https://www.chicagofed.org/research/data/nfci/about) · [B12 backlog entry](../../candidates/credit-financial-conditions-exposure-scaler-anfci-or-hy-oas.md)

## 2. Data and coverage required before scoring

Use archived NFCI vintages, the versions published on specific dates, from the St. Louis Fed's ALFRED archive. The dated archive begins on 2011-05-25. Earlier values inside a dated file were accessible from the date of that file. The Chicago Fed normally publishes on Wednesday morning Eastern time for the week ending on the previous Friday, and moves some releases to Thursday around federal holidays. [ALFRED series record](https://alfred.stlouisfed.org/series?seid=NFCI) · [ALFRED download help](https://alfred.stlouisfed.org/help/downloaddata) · [Chicago Fed release schedule](https://www.chicagofed.org/research/data/nfci/current-data)

The [sample input table](_nfci_vintage_table.csv) was rebuilt from the five early snapshots retained by the [source audit](../../audits/data-source-verification/_phase5_nfci_vintages.json). Their hashes were checked against the audit's download manifest. New attempts to retrieve the archive dates and dated CSVs failed before receiving an HTTP response. The publisher's public download list provides the current series and supporting files. [Chicago Fed download center](https://api.data.chicagofed.org/NFCI/nfci-download-center.json)

| What the sample contains | Measured from the dated files |
|---|---:|
| Release weeks, from 2011-05-25 through 2011-06-22 | 5 |
| Observation weeks, from 2011-04-01 through 2011-06-17 | 12 |
| Readings keyed by release date and observation week | 49 |
| Observation weeks appearing in more than one release | 11 |
| Average absolute change between the first and last sample release for those 11 weeks | 0.022727 index units |
| Largest absolute change, for the week ending 2011-05-27 | 0.04 index units |

The sample covered 3 of the 808 weekly decisions in the pinned comparison, ending on the 2011-06-23 decision. That sample result is retained as history.

On 2026-12-12, the FRED API returned 807 published vintage dates and 333,178 readings from 2011-05-25 through 2026-12-02, for observation weeks 2011-04-01 through 2026-11-27. The [full table](_nfci_vintage_table.csv) includes only dates in FRED's published vintage list, excluding an additional end-date snapshot that is not a listed release. The [audit JSON](_nfci_input_audit.json) records the source and table hashes, dates and complete failures. Raw, key-free responses and their manifests are held in `/media/thesix/ggTrader-data/fred-nfci-api-2026-12-12/` and `/media/thesix/ggTrader-data/fred-nfci-observations-2026-12-12/`. [FRED observations API](https://fred.stlouisfed.org/docs/api/fred/series_observations.html) · [FRED vintage dates API](https://fred.stlouisfed.org/docs/api/fred/series_vintagedates.html)

| Check over the pinned window | Result |
|---|---:|
| Thursday decisions with a latest dated reading | 808 of 808 |
| Decisions also meeting the registered new-release and two-consecutive-readings checks | 804 of 808 |
| Observation weeks appearing in more than one release | 817 of 818 |
| Weeks whose first and last available readings differ | 817 of 818 |
| Mean absolute first-to-last change for those 817 weeks | 0.154163 index units |
| Largest absolute first-to-last change, week ending 2020-03-06 | 0.537 index units |

The new-release check failed on 2012-11-01, 2020-01-02, 2022-12-22 and 2022-12-29: FRED's list has no release after the preceding Thursday and on or before each decision. A dated reading existed on all four dates, but carrying it forward would change the registered rule. The FRED list excludes releases that did not change data, and same-day release times have not been independently verified; these are limitations of this check. First-to-last changes compare the first version in the retrieved interval with the last version through 2026-12-04, not every individual intermediate revision. Older weeks may have been published before the first archived vintage. The input table is restricted to observations from 2011-04-01 onward, enough for the pinned decision inputs but not the full historical NFCI series.

The amendment below resolves how to handle the four failed new-release checks. Freeze the hash of the dated SPY data used for both portfolios, including regular-session prices, splits and cash distributions. The market data and distribution coverage remain unverified.

## 3. Registered rule

Every Thursday at the end of the day Eastern time, use the newest NFCI release dated on or before that Thursday. Compare the two most recent consecutive Friday observation weeks inside that single release. Check that the newest release date falls after the prior Thursday cutoff. Both observations must come from the archive as it stood at the decision cutoff. A missing release or missing consecutive reading fails the coverage check.

Set the stock target to 75% if the latest reading is above zero and higher than the prior week's reading in that release. Set it to 100% if the latest reading is zero or below or if it is lower than the prior reading. If the two readings are equal and above zero, keep the preceding target. Start with a 100% target before evaluating the first signal. Use one 25-percentage-point trim to make the effect of the rule meaningful while keeping three quarters of the portfolio in SPY. The trim and restore conditions were chosen without using return data.

## 4. Portfolio and accounting

Use `--eval-start 2011-06-13 --eval-end 2026-12-04`. The archived 2011-06-08 release supplies the two most recent consecutive observations for the first Thursday decision, and the first fill is on 2011-06-13. The end is the last complete exchange week before the current week when the rule was written. This is a historical test of the fixed rule, with dates chosen from data availability and the calendar. It overlaps dates used by earlier studies of other rules. The pinned window is used up by the first scored run.

At the first regular-session open of the following exchange week, trade at that session's SPY opening price plus the stated costs. Trade to target at the initial purchase and on a change in target. Otherwise let the existing shares and cash move with prices and payments. Both portfolios start at the same dollar value and hold idle cash at a zero yield. Use a leverage cap of 1.0, meaning stock exposure cannot exceed account value. The production paper trader assumes the same cap. [Production paper trader](../../../src/ggTrader/paper/trader.py#L252)

Charge fees equal to 0.05% of the filled trade value and shift the fill price against the portfolio by 0.05% on each side. A basis point is one hundredth of a percentage point. Apply costs to initial purchases, rebalances, tax-funding sales and final sales. Mark both portfolios at the same final close and liquidate both at that close for the after-tax comparison.

Use the same illustrative U.S. federal tax rates in both portfolios. Apply 37% to short-term gains and ordinary dividends and 20% to gains on shares held more than one year and to qualified dividends, the dividends eligible for the lower rate. Model zero state and additional investment-income tax. Apply actual dated splits and cash distributions once and use the issuer's dated classifications to determine dividend treatment. After a cash distribution is paid, reinvest it in SPY at the next regular-session open in both portfolios with the stated trading costs. If a target change is due at the same open, include the distribution cash in that trade. Use the same lot accounting in both portfolios. Sell shares with the highest original cost after adjustments first, break ties by earliest purchase, and apply the wash-sale rule, which generally delays a claimed loss if replacement shares are bought within 30 days before or after a loss sale. Apply capital losses against gains and carry unused losses forward. Settle annual tax from portfolio cash or sell enough SPY to cover it at the first regular open after year-end, then subtract all outstanding taxes and fees from terminal proceeds. Reuse the repository's taxable lot accounting, which tracks the tax basis of each purchase, and establish data coverage for the full replay before scoring. [Existing tax assumptions](../b5-volatility-overlay/2026-12-03-b5-volatility-overlay-brief.md) · [Tax lot accounting](../../../src/ggTrader/lab/research_tax_lots_v1.py)

## 5. Frozen output plan

Save raw JSON with source hashes, pinned dates, settings and both portfolios' results. Report annualized after-tax return and the difference from SPY in percentage points, final after-tax dollars, maximum drawdown, the largest fall from a prior portfolio peak, dollars traded, costs, taxes, missing inputs and any halted run.

## 6. How to read the result

The rule beats SPY only if its annualized return after trading costs and taxes is strictly higher than SPY's over the same dates. If the difference is zero or negative, report that it did not beat SPY and give the difference and dates. Report any drawdown improvement alongside the return result. If the data or accounting checks fail, report the failure and any measured outcome with its dates. Leave the comparison unscored if the required dated data cannot be verified before running.

## 7. Owner and execution boundary

### Owner-approved amendment, 2026-12-12

The owner approved scoring the rule once from 2011-06-13 through 2026-12-04 against SPY on the same dates after costs and taxes. For the Thursday decisions on 2012-11-01, 2020-01-02, 2022-12-22 and 2022-12-29, carry forward the previous week's target because there was no new release. This creates no target-change trade. Use only information available by each Thursday cutoff. The new-release check still applies on every other decision date, and the other registered checks still apply.

### Owner-approved accounting amendment, 2026-12-12/13

The owner approved the following changes to the price sources and dividend tax treatment. The weekly rule, evaluation dates, trading costs, tax rates and single-score limit stay as registered.

1. Reconstruct the actual SPY opening and closing prices from the database's dividend-adjusted Yahoo bars by reversing the cash adjustments using the 62 State Street distributions and the dates on which entitlement began. Confirm that SPY had no share splits in the window. Compare the reconstructed close on 2011-06-13 with the saved A23 reference of $127.70 and check several additional saved closes. Use a tolerance of $0.02 per share. Stop and report the measured gaps if the reconstruction fails verification.
2. Fill the 20 missing trading sessions from 2026-11-06 through 2026-12-04 with as-traded opens and closes from the repository's free market-data providers. Cross-check one or two overlapping sessions against the database. Use read-only access and retain the response data and its SHA-256 hash in a new dated folder under `/media/thesix/ggTrader-data/` with a `MANIFEST.json`.
3. Treat every SPY cash distribution as a qualified dividend taxed at 20% in both portfolios. This is a modeling assumption without verification against the issuer's dated tax classifications. Apply the other portfolio and accounting rules in §4, including reinvestment at the next open, the highest-cost-first tax lots, wash sales, annual tax payment, zero yield on idle cash and liquidation at the same closing price.

### Direct as-traded price source, 2026-12-12 Pacific / 2026-12-13 UTC

The reconstruction in the preceding amendment failed its $0.02 close check. Use unadjusted Yahoo Finance opens and closes directly for the whole window, including the 20 sessions absent from the database. The as-traded Yahoo closes must match every saved reference close within $0.02 per share. Check Yahoo's cash adjustment ratios against its dividends and against the database's adjusted prices, record the largest difference, and confirm no split in the Yahoo split series. Keep the failed reconstruction as evidence. The capture manifest SHA-256 is `76d431d817f77e5d6d20821ed314a8fa18dd867822b835f053b31dbfb777bc80`.

Use Yahoo's dividend amounts and ex-dates. The payout amounts from State Street disagreed with Yahoo, so use the issuer workbook for payable dates only after matching each Yahoo ex-date one-to-one. Book qualified dividend income in the ex-date year and release its cash on the payable date. The December distributions paid in January thus belong to the prior year for this model. Reinvest payable cash at the following open, or include it in a target change at that open. The 20% dividend tax remains an assumption for both portfolios.

Use illustrative starting cash of $100,000 and allow fractional SPY shares so the targets can be compared on the same basis. Count each purchase or sale as one trade, including tax-funding sales and terminal liquidation. Track dividends owed in the account value, and use only available cash for purchases. Pay the prior calendar year's assessed tax before any scheduled trading at the first open of the new year. Report the cost-free and tax-free curves alongside the taxable comparison, using the same target schedule and execution dates. For the taxable daily equity curve, mark the proceeds if all SPY were sold that day, including exit costs and estimated taxes. Use the actual settled liquidation on the last close.
