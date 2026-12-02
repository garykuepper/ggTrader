# Cost-driven candidates: rules where trading cost is the main question (desk list)

2026-12-02. This is a reading exercise, not a test. It computes no return on any rule, registers nothing and picks no dates. It covers steps 2 to 4 of the milestone "List candidates from the new predictors and spread data" in [Phase 1: Find ideas](../../docs/phases/find-ideas.md#candidates-from-the-new-data). Step 1 is the [desk list of the 209 predictor measures](predictor-candidates-2026-12-02.md).

SPY is the fund that tracks the S&P 500. A spread is the gap between the price to buy and the price to sell, and the spread file holds monthly estimates of it worked out from prices, not observed quotes. A candidate here is an idea with a reason it could beat SPY after costs and tax. The reason is a hypothesis. None of it is evidence yet.

## What the spread file can and cannot say

The table `market.spread_monthly` (load 10) holds several spread estimates per stock and month. These figures use its `spread` column, read on 2026-12-02, for stocks matched to a CRSP stock number (the unmatched keys are left out) and for months with a value. The yearly median and 90th percentile are computed over those stock-months. The unit is assumed to be a fraction of the price (0.0026 means 0.26%), which the load has not confirmed. Some estimates are negative (24.0% of the 1990 rows, 10.5% in 2001, 5.1% in 2005, 1.4% in 2015 and 0.8% in 2021). They stay in the medians below, and how to treat them is part of any cost model.

| Year | Stocks | Median spread | 90th percentile |
|---|---|---|---|
| 1990 | 6,303 | 3.08% | 17.49% |
| 2001 | 6,577 | 1.08% | 6.52% |
| 2002 | 5,863 | 0.78% | 5.59% |
| 2005 | 5,202 | 0.31% | 2.45% |
| 2015 | 4,089 | 0.26% | 1.85% |
| 2021 | 4,692 | 0.29% | 1.15% |

- The typical stock got much cheaper to trade after about 2003, and the costly tail shrank too. A flat cost guess for the whole history therefore overstates cost in the recent years and understates it in 1990, the one 1990s year in the table.
- The estimate shows the price of a small trade. It does not show how many shares could actually be bought or sold, so any rule that leans on thinly traded stocks needs separate evidence about trade size before a conclusion about capacity.
- The flat cost reading used so far in this project is 0.183% per purchase or sale, with 0.5% as the harsher case. Earlier screens often used 1% a year as a flat candidate cost.

## The candidates

Each row says the rule in plain words, why cost is the main question, the reason it could beat SPY after costs and tax, and what the research snapshot already says.

### 1. Buy the least traded stocks and hold them a year or longer

- Rule: each year, buy the tenth of stocks that are hardest to trade, measured by the spread file or by the `illiquidity` measure in the predictor file. Hold them for at least a year.
- Why cost is the question: this rule aims to collect a reward for accepting costly trading, so the whole result depends on whether the reward is bigger than the spread.
- Reason it could beat SPY after costs and tax (a hypothesis): trading once a year pays the spread once a year. Gains held over a year are taxed at 15% instead of 24%. The idea is that hard-to-trade stocks may pay more to make up for the cost, which this project has not tested or sourced. A paper summarized in an earlier backlog entry (Asquith, Pathak and Ritter, 2005; [candidate backlog, card 3](../WEB_RESEARCH_CANDIDATES.md)) found a short-selling effect concentrated in small and illiquid stocks. Our own test of that card did not meet its bar.
- Snapshot check: no row in the [research snapshot](../RESEARCH_SNAPSHOT.md) tests this rule. The nearest rows (monthly reversal, low variance, company measures) are different rules. It is new.
- Main risk: the spread file does not show how many shares could be traded, and the stocks it favors are where thin trading and sudden price drops are most likely, so dead stocks matter most here.

### 2. Short-term reversal with per-stock costs

- Rule: each month, buy the large stocks that fell most over the last month.
- Why cost is the question: the rule trades every month.
- Reason it could beat SPY after costs and tax (a hypothesis): the earlier screen charged a flat cost that is far above what large stocks pay today (median spread about 0.3%). That 0.3% is a cost per trade and the earlier screen's 1% was a cost per year, so the two are not directly comparable.
- Snapshot check: the [monthly reversal screen](../stock-signals/feasibility/2026-11-11-short-term-reversal-results.md) found 7.76% a year against 10.87% for the market since 1994, a gap of −3.11 points a year, before tax. Its 2% cost run gave 6.69%, so each extra percentage point of cost took about 1.07 points off the yearly return (a straight-line reading of two published points). The line is extrapolated below the published 1% to 2% range. Cutting the yearly cost from 1% to 0.3% would add roughly 0.75 points and leave most of the gap. A rule that trades every month pays the spread many times a year, so its real yearly cost is probably above 0.3%. Cost realism alone does not rescue this rule.
- Verdict for this list: low priority. Keep it only as a check on the cost reading.

### 3. The 52-week-high portfolio with per-stock costs

- Rule: hold the stocks closest to their 52-week high.
- Why cost is the question: the earlier screen ended close to the market once cost was charged.
- Reason it could beat SPY after costs and tax (a hypothesis): the [52-week-high screen](../stock-signals/feasibility/2026-11-10-high52-screen-results.md) since 1994 gave 9.86% against 10.81% for the market, −0.95 points a year, and fell to −2.03 points at a 2% cost. That is about 1.08 points per extra percentage point of cost. The 0.3% median spread is a cost per trade, not a yearly cost, and the portfolio is reassigned about every six months, so the yearly cost is higher than 0.3%. Even a yearly cost of 0.3%, which was not measured, would leave a gap of about 0.2 points a year before tax.
- Snapshot check: the roster row says neither preset threshold was met, the comparison was against the broad US market series from Ken French's data library and not SPY, and the result was before tax. Tax would reopen the gap.
- Verdict for this list: low priority. Closing the gap before tax is not beating SPY after tax.

### 4. Slow value, profit and quality rules with a spread cap

- Rule: rebalance once a year, buy the cheapest or most profitable tenth, and skip stocks whose spread is above a cap.
- Why cost is the question: yearly trading with a cap keeps cost small.
- Reason it could beat SPY after costs and tax (a hypothesis): low turnover (few purchases and sales) keeps both cost and tax low.
- Snapshot check: the [factor screen](../stock-signals/factor-screen/2026-10-21-factor-screen-nogo.md) (profitability, value, investment and a value plus past-return mix), the accounting score, low accruals and earnings consistency screens did not meet their thresholds. Its best slow-factor t-statistic (a measure of how far a result sits from chance, where bigger is stronger) was 1.01 for value, and the mix with past returns reached 1.34. Cost matters for some of the other screens, since the accounting score and low accruals screens read differently at zero cost, so lower cost could move those. This repeats tested ideas, and the only new part is the cap.
- Verdict for this list: repeat. Do not send it forward unless a new reason appears.

### 5. Check whether the two 2001 to 2002 leads could have been traded

- Rule: none. This is a check on an old result, not a new rule.
- Why cost is the question: the [company-measures screen](../stock-signals/company-measures/2026-11-29-company-measures.md) found two apparent leads over SPY, both in 2001 and 2002, and both trailed from 2003 on.
- Reason it could matter: the median spread was 1.08% in 2001 and 0.78% in 2002, about two and a half to four times the 2005 to 2021 level (0.26% to 0.31%). If the leads came from costly stocks, they may have been untradable.
- Snapshot check: the snapshot row says both leads arose in 2001 to 2002. Nothing in it checks the cost of the stocks behind them.
- Verdict for this list: a check, not a way to beat SPY. Those dates are already used, so it cannot be a fresh test.

## Where each one goes

| # | Candidate | Reason to continue | Route |
|---|---|---|---|
| 1 | Least traded stocks, held a year or longer | Yes, and it is untested | [Spread-cost test](../../docs/phases/fast-screen.md#spread-cost-test) and [predictors screen](../../docs/phases/fast-screen.md#predictors-screen) |
| 2 | Short-term reversal with per-stock costs | Cost alone cannot close the gap | Stays here as a check |
| 3 | 52-week high with per-stock costs | Gap shrinks to about 0.2 points before tax | Stays here as a check |
| 4 | Slow value and quality with a spread cap | Repeats tested ideas | Stays here as a repeat |
| 5 | Could the 2001 to 2002 leads trade? | Check of an old result | Stays here as a check |

Only candidate 1 goes to the outlines. It needs the dates, the cost model and the dead-stock loss readings fixed in writing first, and the [window-use ledger](window-use-ledger.md) says which dates are already used.

## What this list does not settle

- No return was computed, and no rule is registered.
- The spread unit and the meaning of negative or filled-in estimates are not confirmed.
- The reasons are hypotheses. Several earlier ideas that looked sound on paper did not meet their thresholds.
