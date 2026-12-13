# B12 financial conditions scaler result

- **Classification** Internal quantitative research
- **Date** 2026-12-13 UTC
- **Audience** ggTrader owner and research collaborators

## 1. Executive Summary & Core Engine Audit

B12 did not beat SPY after trading costs and taxes from 2011-06-13 through 2026-12-04. It earned 12.030% a year versus 12.227% for holding SPY on the same dates, a gap of 0.198 percentage points a year. From $100,000, B12 finished at $578,525.05 versus $594,501.24 for SPY, or $15,976.20 less using unrounded values. The largest decline from a previous peak was 30.524% for both portfolios on the after-tax measure. [Raw score](_b12_score_20110613_20261204.json)

B12 sets its SPY target to 75% when the dated Chicago Fed National Financial Conditions Index is positive and higher than the prior reading in the same release. The lower target applied for two of 808 weeks, or 0.248%. Both were in April 2020. The rule trimmed at the April 6 open and restored its full target at the April 20 open. The four dates without a new release carried forward the prior target under the owner's amendment. This was the single registered historical score. [Registered brief](2026-12-11-financial-conditions-scaler-brief.md) · [Raw decisions and fills](_b12_score_20110613_20261204.json)

## 2. Quantitative Performance Context

Annualized return is the equivalent compound growth per year. Maximum drawdown is the largest fall from a previous portfolio peak. Sharpe ratio measures return relative to daily swings, scaled to a year with a zero cash rate. Trades count purchases and sales, including dividend reinvestments, sales to pay taxes, and the final sale. The after-tax curve estimates what would be left after a sale each day, including applicable taxes and exit costs, and uses the settled sale on the last day.

| Accounting | Portfolio | Annualized return | Maximum drawdown | Sharpe | Terminal value | Trades | Weeks at 75% SPY |
|---|---|---:|---:|---:|---:|---:|---:|
| After costs and taxes | B12 | 12.030% | −30.524% | 0.817 | $578,525.05 | 81 | 2 of 808 (0.248%) |
| After costs and taxes | SPY buy and hold | 12.227% | −30.524% | 0.823 | $594,501.24 | 79 | 0 of 808 (0%) |
| Before costs and taxes | B12 | 13.696% | −33.689% | 0.836 | $726,730.06 | 66 | 2 of 808 (0.248%) |
| Before costs and taxes | SPY buy and hold | 13.855% | −33.689% | 0.843 | $742,658.35 | 64 | 0 of 808 (0%) |

Before costs and taxes, B12 trailed SPY by 0.160 percentage points per year and $15,928.29 in ending value. In the taxable comparison, B12 traded $983,753.65 in total measured at the reference prices, paid $983.62 in trading costs and $119,732.57 in taxes. SPY traded $891,190.67, paid $891.05 in trading costs and $123,688.37 in taxes. Both portfolios made 15 sales to fund annual taxes. [Raw score](_b12_score_20110613_20261204.json)

## 3. Actionable Research Directions

The registered comparison is complete. The two weeks at 75% SPY provide evidence about one historical episode of reduced exposure. This result leaves performance in other episodes unmeasured.

## 4. Completed Research Work and Input Checks

- **Initial price reconstruction failed.** Reversing the database adjustment using the State Street payout amounts missed four of five saved reference closes at the $0.02 tolerance. The misses were +$0.5550 on 2011-06-13, +$0.4398 on 2016-06-13, +$0.9874 on 2021-06-14 and +$1.4619 on 2025-06-13. The 2026-10-23 close matched exactly. No portfolios were scored on that price series. [Failed reconstruction evidence](_b12_price_reconstruction_check.json)
- **Direct Yahoo price check passed.** The as-traded capture matched all five saved closes exactly and covered all 3,894 evaluation sessions, including the 20 absent from the database. The Yahoo splits series contained zero events. The archived capture has 3,902 bars including eight sessions before the evaluation start. [Pinned sources and exact checks](_b12_score_20110613_20261204.json)
- **The database and direct Yahoo adjusted prices differed.** The ratio of adjusted close to raw close is the fraction Yahoo applies to past prices to account for payouts. On the direct capture, Yahoo's payouts reproduced its own reported ratio with a maximum difference of 0.000058 percentage points. The database's ratio differed from the payout-implied ratio by up to 0.407228 percentage points and from Yahoo's reported ratio by up to 0.407263 percentage points on 2013-10-31. The largest adjusted-close dollar difference across overlapping sessions was $1.9268. The database was used for this diagnostic only. All fills and marks used the direct as-traded Yahoo prices. [Yahoo adjustment method](https://help.yahoo.com/kb/SLN28256.html) · [Raw checks](_b12_score_20110613_20261204.json)
- **Dividend inputs.** The score used Yahoo's ex-dates and amounts for all 62 distributions. State Street amounts differed on 60 rows by more than $0.000001 per share, with a maximum difference of $0.003431. The State Street workbook supplied payable dates for all 62 exact ex-date matches. Both portfolios assumed that every payout qualified for the 20% rate. The issuer's dated tax classifications were unverified. [Raw payout checks](_b12_score_20110613_20261204.json)

## 5. Operational Roadmap

The one registered score ran once at commit `aa24450e`. Both portfolios completed and reconciled the taxable liquidation and cash flows. No trading halt occurred. The result is historical research. No database writes or orders were made.

## 6. Contrarian Evaluation & Parked Research

The screen asked whether briefly moving to cash increased after-tax growth. On the pinned dates it lowered growth and left the worst drawdown unchanged. The cost-free comparison also trailed SPY. The two weeks at 75% were in the same episode, so this test gives limited evidence about how the rule would behave when future conditions tighten.

The reported numbers were checked against the raw JSON and its fill arithmetic by the author. Independent review remains pending.
