# Brief: Company measures

**Status:** Registered 2026-11-28, with the owner's approval before scoring.
**Decision:** The owner will decide whether any measure merits a later-data check.

## 0. Registered parameters

- eval_start: 2001-02-01
- eval_end: 2023-12-29
- max_leverage: 1.0
- benchmark: SPY buy and hold, same dates, no costs, 15% tax on final sale
- costs: 0.183% per purchase or sale; 0.5% per purchase or sale as a second reading
- family_size: 66
- seed: none; selection is deterministic

## 1. Question and measures

Does any one of 11 price-based McGill measures, used to pick the top 50 stocks each month,
beat SPY after costs and taxes? A measure is a number used to rank stocks. Buy the highest
values for `ret_12_1`, `ret_6_1`, `resff3_12_1`, and `prc_highprc_252d`. Buy the lowest
values for `ret_1_0`, `market_equity`, `rvol_21d`, `ivol_capm_252d`, `beta_60m`,
`rmax1_21d`, and `dolvol_126d`. Each measure has two cost and three loss readings: 66
results. No settings will be tuned. All 66 results and the count of 11 measures will be shown.
`ret_60_12` is excluded because coverage was below 90% until 2004; no accounting measures
are included.

## 2. Data and dates

Use McGill load 2 and combined CRSP plus Yahoo release 1 for trading prices. Use database
SPY daily Yahoo prices from 2000-01-03 for comparison. The first decision is 2001-01-31,
the first trade is at the next session's close, and the last decision is 2023-11-30. Liquidate
at the 2023-12-29 close. This is exploratory: these dates overlap windows already used by
other rules. McGill covers large stocks only. No Gu–Kelly–Xiu import is authorized here.

## 3. Selection and execution

At each McGill month-end, use only information dated on or before the decision. Eligible rows
have share code 10 or 11, exchange code 1 or 3, absolute price at least $5, and a present
measure. Skip a stock whose latest row is older than 35 days or whose measure is missing;
never fill missing values. Rank eligible stocks in the registered direction, select up to 50,
and weight them equally. Trade at the next session's close.

## 4. Accounting

Use no leverage above 1.0. Apply the two per-side cost readings above. Tax gains held a year
or less at 24% and longer gains at 15%. For stocks that stop trading, test loss assumptions
of 0.0, 0.5, and 1.0, meaning the fraction of the last price lost. Compare SPY over the same
dates with no costs and 15% tax on its final sale.

## 5. Output and decision

Save raw JSON with provenance and all 66 results. Report every measure and setting against
SPY on the same dates, including the number of measures tried, and explain the data limits.
Any apparent winner is a lead for a later-data check, not an instruction to trade. The owner
makes the next decision. This work reads the database and does not write to it or trade.

**2026-11-29 amendment:** The registration did not specify a cutoff tie-break. Before any scoring result existed (no scoring has completed), ties are fixed to ascending permno.

**2026-11-29 correction:** The statement that no scoring result existed was not strictly true: a smoke run had already scored `ret_12_1` on these dates before the amendment commit. The lowest-permno-first tie-break is mechanical and independent of that result. See the [report](2026-11-29-company-measures.md).
