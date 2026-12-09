# SPY and SSO allocation review brief

**Status** — Frozen for fixture verification on 2026-12-09. Prospective registration is pending.
**Study** — `allocation/sso-allocation-review`, prospective.
**Decision** — At the 2027-09-30 review the owner considers keeping 70/30 or
moving to 85/15. The advisory tool checks the 70/30 band monthly and its
annual reminder lists hold, rebalance or step down to 100% SPY. The calendar's
annual-review wording also names 15% SSO. The 85/15 and existing-lot transition
are research scenarios. [Advisory tool](../../../scripts/a23_rebalance_check.py)
and [owner calendar](../../../docs/next_steps.md#calendar-actions-done-by-hand).

## 0. Frozen parameters

- eval_start: 2025-12-29
- eval_end: 2026-01-08
- max_leverage: 2.0
- benchmark: SPY buy-and-hold on the same dates, at the same cost and tax settings
- costs: USD 0.02 per share spread allowance plus USD 0.01 per share fee per side, doubled in cost sensitivity
- family_size: 8
- seed: none

Section 0 dates are inclusive bounds for the main fictional fixture. The stress
fixtures use the separate inclusive bounds in §5. Production's leverage setting
is 1.0x. Arms above 1.0x are research comparisons.

## 1. Question and fixed arms

What is the after-cost, after-tax return and drawdown trade-off between the
two mixes versus same-date SPY and the static ladder? Start each fresh-cash arm
with $10,000 and use synthetic USD prices.

| Arm | SPY / SSO | Approximate target exposure | SSO band |
|---|---:|---:|---:|
| SPY buy-and-hold | 100 / 0 | 1.00x | None |
| 70/30 | 70 / 30 | 1.30x | 22–38% |
| 85/15 | 85 / 15 | 1.15x | 7–23% |
| Static 1.25x | 75 / 25 | 1.25x | 17–33% |
| Static 1.50x | 50 / 50 | 1.50x | 40–60% |
| SSO buy-and-hold | 0 / 100 | 2.00x | None |
| Existing 70/30 control | 70 / 30 | 1.30x | 22–38% |
| Existing 70/30 → 85/15 | 85 / 15 target | 1.15x target | 7–23% |

The final two arms inherit the same fictional 70 SPY shares at $80 basis and 30
SSO shares at $70 basis, acquired 2024-01-02, with $0 cash. Their prior-close
value is $10,000. The transition sells SSO and buys SPY at the first fixture
open and holds back enough of the sale proceeds for the modeled tax on that
sale. The control keeps 70/30 and applies its ordinary band checks. Report the
transition beside its control and keep both separate from the fresh-cash pair.

## 2. Data freeze

Use a deterministic, invented tape on NYSE calendar dates. The file-backed
capture and journal hold synthetic rows in the same shapes as Option A.
Both instruments have explicit fixture claims of zero splits and distributions.
No market prices, investor positions, DB data or live provider calls enter the
fixture. Option A uses unadjusted Massive Stocks Basic and State Street and
ProShares issuer supplements when capture is authorized. Real historical
execution opens for 2006-06-21–2026-09-29 are unverified under that option.
[Option A decision](../../audits/b5-c8-programme/2026-12-09-c8-spy-sso-source-decision.md).

## 3. Execution

Use the verified prior NYSE session close for the share ceilings and fill at
the next verified open. Outside the inclusive bands, restore the target on
the next session after the last NYSE close of the month. The weight is SSO
value divided by SPY plus SSO value. Sizing uses prior-close equity and liquid
cash, less earmarked tax and the share fees. Keep one hundred-millionth of a dollar as a rounding buffer. Sell first. At the open reduce
buys if proceeds after costs cannot cover the prior-close share ceilings.
Sale proceeds are immediately available in this fixture. Prices for a later
session, an unavailable prior signal or a missing required session stop the
case. A matched market-on-close (MOC) sensitivity needs licensed, verified
closing prices and the same prior-session signal. Trading the completed close
on a signal calculated using that close is prohibited without a verified
approximately 15:50 Eastern snapshot and matching execution convention.
The fixture precommits liquidation of all remaining shares at the last verified
close. There is no new allocation order that day.

## 4. Costs, taxes and return accounting

Charge positive finite spread and fees for every actual buy or sale. Compare
the base cost with twice that cost. Test federal short/long-term rates of
24%/15% and 40.8%/23.8% and both wash modes in the version 25 journal. The
paired policy tests whether SPY and SSO purchases defer each other's losses,
while the same-symbol policy matches each fund to itself. These are modeling
assumptions. Use actual lot holding periods for all sales, including terminal
sales. Pay the prior-year amount at the first modeled January session from
portfolio cash. Record each accrued-tax-adjusted daily mark, the scoring-day
mark and its provisional flag, and settled actual-lot terminal cash separately.
Pending distributions, tax character and other unsettled evidence can delay
the terminal result beyond the prospective score date.

For fixture attribution, normalize all quote legs to the same initial close.
Apply hypothetical annual expense rates of 0.10% (SPY) and 0.90% (SSO) and
annual SSO financing of 4.75% (4.00% bill input plus 0.75% spread) using 252
trading bars. For each quote, multiply the expense-free quote by
`(1 - expense / 252)^n`, then by `(1 - financing / 252)^n`, compounding once
per fixture session. These are invented inputs. Reprice the actual signed
shares, including opening lots and terminal sales, on each of the three quote
legs. Purchases are negative cash flows. This holds shares fixed and isolates
the effect of the quote changes. Report in dollars and reconcile to the journal.

```text
gross P&L − expense drag − financing drag − trading costs − taxes paid
    = settled terminal cash − opening marked wealth

excess after tax = arm net P&L − same-window SPY net P&L
```

The gross leg includes the benefit or opportunity cost of the chosen
allocation relative to SPY. Daily drawdown and Sharpe use the interim
accrued-tax-adjusted wealth path, with the pre-trade value as its base and
the scoring mark on the last day. Use
252 trading bars for Sharpe. Suppress fixture CAGR because the sample is short.

## 5. Stress and covariance outputs

Run each six-arm fresh-cash ladder on the following short fictional paths
with base costs, 24%/15% rates and same-symbol wash. The proxy dates
locate a fixture, while historical dates specify the intended real panels.

| Label | Intended panel, inclusive | Fixture bounds, inclusive |
|---|---|---|
| 2000–02 synthetic | 2000-01-01–2002-12-31 | 2000-03-29–2000-04-05 |
| 2008 | 2008-01-01–2008-12-31 | 2008-09-26–2008-10-03 |
| 2011 | 2011-01-01–2011-12-31 | 2011-07-27–2011-08-03 |
| 2015–16 | 2015-01-01–2016-12-31 | 2015-08-27–2015-09-03 |
| 2020 | 2020-01-01–2020-12-31 | 2020-03-26–2020-04-02 |
| 2022 | 2022-01-01–2022-12-31 | 2022-09-28–2022-10-05 |

Record maximum drawdown, number of band resets, signed short-term realized
gains before wash adjustments and terminal sales, calendar days from the
maximum drawdown trough to its prior peak value (blank if unrecovered), and
return gap to the static 1.25x arm. Keep real historical panel results blocked.
The longer 1993-02-01–2006-06-20 pre-SSO diagnostic would be synthetic.

Use the covariance between `fund daily return / index daily return − 2` and
the index daily return, on matching dates with nonzero index return, divided
by the observation count. Subtract the synthetic estimate from the observed
estimate and report both with the available count and excluded zero days.
Exercise the calculator on two fictional fund series and the same fictional
index returns. A separately verified, date-matched observed SSO series would
be needed for the real comparison. [Goldberg and Bianchi, “The impact of timing,”
DOI 10.1057/s41260-026-00473-z](https://doi.org/10.1057/s41260-026-00473-z).

## 6. Decision boundary

Fixture acceptance requires reproducible cash and lot arithmetic, a reconciled
decomposition, and refusal of late or missing inputs. Preserve every negative
and inconclusive result. No return hurdle or market verdict is assigned to the
fixture. The prospective end remains 2027-09-30, with first scored session
strictly after approved registration and an authorized, verified capture start.
A short or calm forward window leaves long-run and severe-drawdown claims open.

## 7. Execution authorization

Task 4 records fixture verification and hands the prospective study to Task 5.
Live Option A capture requires explicit owner authorization. The paper trading
freeze applies throughout.
