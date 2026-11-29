# Company measures: exploratory screen (11 measures, 66 cells)

## Summary (11 measures, 66 cells)

From 2001-02-01 to 2023-12-29, we tried 11 measures: numbers used to rank companies. Each month the rule selected up to 50 of the loaded large stocks, gave each an equal weight and traded at the next session's close. Gains on shares held a year or less were taxed at 24%; longer-held gains were taxed at 15%. SPY, a fund tracking the S&P 500, earned 6.92% a year after tax over the same dates. With 11 measures and 66 settings, a lucky apparent winner is likely. A measure ahead of SPY is a lead for a later-data check, not a result to trade.

At the 0.183% cost per purchase or sale, low dollar trading volume (`dolvol_126d`) returned 9.01%, 8.50%, and 7.99% per year for the three loss readings; all exceeded SPY. At 0.5% cost these became 7.88%, 7.37%, and 6.86%: the last falls below SPY. Low stock-specific volatility (`ivol_capm_252d`, the portion of price movement not explained by the market) returned 8.69%, 7.80%, and 6.89% at the lower cost; the last is below SPY. At the higher cost it returned 7.80%, 6.91%, and 6.01%, with only the first ahead. These figures correct the brief's suggestion that both were ahead in all three lower-cost readings.

The remaining measures are shown below in full. At the lower cost and total dead-stock loss, several fell far behind SPY: recent one-day maximum return (`rmax1_21d`) returned -21.07% a year, recent volatility (`rvol_21d`) -24.56%, and price relative to its recent high (`prc_highprc_252d`) -12.41%. These are exploratory comparisons, not estimates of future performance.

## All results (11 measures, 66 cells)

Annual return is the compounded annual growth rate after tax; difference is percentage points per year versus SPY. Drawdown is the largest peak-to-trough account decline. Tax and costs are dollars on the simulated $100,000 starting account. A dead exit is a sale when a stock's recorded trading ends. The loss reading is the fraction of the last recorded price assumed lost: 0%, 50%, or 100%; it is an assumption, not a measured payout. Table generated directly from [_screen.json](_screen.json) using [the table script](code/cm_report_tables.py).

| Measure | Cost % | Loss % | Annual return % | Difference points | Drawdown % | Trades | Dead exits | Tax $ | Costs $ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ret_12_1 | 0.183 | 0 | 4.80 | -2.12 | -70.31 | 18,489 | 133 | 53,284.45 | 46,283.90 |
| ret_12_1 | 0.183 | 50 | -0.15 | -7.07 | -71.53 | 18,190 | 133 | 21.01 | 22,346.89 |
| ret_12_1 | 0.183 | 100 | -5.96 | -12.88 | -88.85 | 18,140 | 133 | 0.00 | 12,117.59 |
| ret_12_1 | 0.500 | 0 | 2.53 | -4.39 | -70.69 | 18,340 | 133 | 23,411.39 | 92,370.44 |
| ret_12_1 | 0.500 | 50 | -2.76 | -9.68 | -77.18 | 18,140 | 133 | 0.00 | 45,589.99 |
| ret_12_1 | 0.500 | 100 | -8.42 | -15.34 | -93.26 | 18,140 | 133 | 0.00 | 26,878.92 |
| ret_6_1 | 0.183 | 0 | 5.53 | -1.39 | -69.69 | 20,452 | 194 | 80,455.79 | 71,282.05 |
| ret_6_1 | 0.183 | 50 | -1.74 | -8.66 | -76.41 | 20,102 | 194 | 0.00 | 26,787.27 |
| ret_6_1 | 0.183 | 100 | -10.01 | -16.93 | -95.58 | 20,102 | 194 | 0.00 | 13,555.50 |
| ret_6_1 | 0.500 | 0 | 2.39 | -4.52 | -70.57 | 20,352 | 194 | 29,437.81 | 126,932.49 |
| ret_6_1 | 0.500 | 50 | -5.32 | -12.24 | -86.74 | 20,102 | 194 | 0.00 | 51,226.13 |
| ret_6_1 | 0.500 | 100 | -13.28 | -20.20 | -97.81 | 20,102 | 194 | 0.00 | 29,818.12 |
| resff3_12_1 | 0.183 | 0 | 5.97 | -0.95 | -55.87 | 20,694 | 54 | 86,636.11 | 100,672.81 |
| resff3_12_1 | 0.183 | 50 | 4.00 | -2.92 | -58.82 | 20,544 | 54 | 45,213.25 | 75,798.43 |
| resff3_12_1 | 0.183 | 100 | 2.05 | -4.87 | -62.07 | 20,344 | 54 | 18,387.45 | 57,418.89 |
| resff3_12_1 | 0.500 | 0 | 2.95 | -3.96 | -59.46 | 20,544 | 54 | 29,282.15 | 185,221.82 |
| resff3_12_1 | 0.500 | 50 | 1.02 | -5.90 | -62.61 | 20,294 | 54 | 9,594.02 | 140,809.39 |
| resff3_12_1 | 0.500 | 100 | -1.26 | -8.18 | -72.43 | 20,294 | 54 | 5,871.43 | 107,924.20 |
| prc_highprc_252d | 0.183 | 0 | 3.80 | -3.12 | -50.87 | 25,238 | 203 | 42,944.45 | 119,854.20 |
| prc_highprc_252d | 0.183 | 50 | -4.03 | -10.95 | -69.49 | 24,789 | 203 | 0.00 | 48,636.18 |
| prc_highprc_252d | 0.183 | 100 | -12.41 | -19.33 | -95.52 | 24,789 | 203 | 0.00 | 24,469.81 |
| prc_highprc_252d | 0.500 | 0 | -1.39 | -8.31 | -54.43 | 24,839 | 203 | 1,475.06 | 173,762.72 |
| prc_highprc_252d | 0.500 | 50 | -9.79 | -16.71 | -91.22 | 24,789 | 203 | 0.00 | 79,585.58 |
| prc_highprc_252d | 0.500 | 100 | -17.67 | -24.59 | -98.90 | 24,789 | 203 | 0.00 | 47,939.05 |
| ret_1_0 | 0.183 | 0 | -0.73 | -7.65 | -81.80 | 26,027 | 13 | 4,098.49 | 70,100.50 |
| ret_1_0 | 0.183 | 50 | -1.20 | -8.12 | -82.63 | 25,927 | 13 | 1,916.25 | 65,993.87 |
| ret_1_0 | 0.183 | 100 | -1.69 | -8.61 | -83.44 | 25,927 | 13 | 210.62 | 62,126.23 |
| ret_1_0 | 0.500 | 0 | -7.07 | -13.99 | -89.02 | 25,877 | 13 | 0.00 | 93,088.01 |
| ret_1_0 | 0.500 | 50 | -7.59 | -14.51 | -89.52 | 25,877 | 13 | 0.00 | 88,157.23 |
| ret_1_0 | 0.500 | 100 | -8.12 | -15.03 | -90.01 | 25,877 | 13 | 0.00 | 83,518.98 |
| market_equity | 0.183 | 0 | 6.27 | -0.65 | -67.97 | 21,360 | 64 | 95,498.81 | 95,061.12 |
| market_equity | 0.183 | 50 | 3.92 | -3.00 | -69.55 | 21,111 | 64 | 47,633.74 | 67,965.63 |
| market_equity | 0.183 | 100 | 1.60 | -5.32 | -71.38 | 20,711 | 64 | 17,486.79 | 49,176.54 |
| market_equity | 0.500 | 0 | 2.96 | -3.96 | -69.94 | 21,160 | 64 | 35,836.30 | 166,422.75 |
| market_equity | 0.500 | 50 | 0.70 | -6.22 | -71.52 | 20,662 | 64 | 10,608.36 | 121,575.34 |
| market_equity | 0.500 | 100 | -1.78 | -8.70 | -78.39 | 20,562 | 64 | 0.00 | 87,104.81 |
| rvol_21d | 0.183 | 0 | 5.30 | -1.62 | -39.05 | 23,038 | 387 | 72,097.07 | 135,224.02 |
| rvol_21d | 0.183 | 50 | -10.00 | -16.92 | -92.40 | 22,690 | 387 | 822.87 | 29,785.11 |
| rvol_21d | 0.183 | 100 | -24.56 | -31.48 | -99.85 | 22,690 | 387 | 0.00 | 14,413.10 |
| rvol_21d | 0.500 | 0 | 1.18 | -5.74 | -43.78 | 22,839 | 387 | 13,887.70 | 218,666.05 |
| rvol_21d | 0.500 | 50 | -14.41 | -21.33 | -97.41 | 22,690 | 387 | 0.00 | 59,182.65 |
| rvol_21d | 0.500 | 100 | -28.31 | -35.23 | -99.95 | 22,690 | 387 | 0.00 | 32,903.94 |
| ivol_capm_252d | 0.183 | 0 | 8.69 | +1.77 | -41.47 | 16,462 | 23 | 125,263.02 | 40,219.33 |
| ivol_capm_252d | 0.183 | 50 | 7.80 | +0.88 | -42.52 | 16,511 | 23 | 98,086.54 | 35,677.74 |
| ivol_capm_252d | 0.183 | 100 | 6.89 | -0.03 | -43.60 | 16,361 | 23 | 76,326.61 | 31,661.89 |
| ivol_capm_252d | 0.500 | 0 | 7.80 | +0.88 | -42.44 | 16,462 | 23 | 97,704.15 | 96,674.73 |
| ivol_capm_252d | 0.500 | 50 | 6.91 | -0.01 | -43.48 | 16,511 | 23 | 76,090.76 | 85,912.81 |
| ivol_capm_252d | 0.500 | 100 | 6.01 | -0.91 | -44.55 | 16,361 | 23 | 58,102.07 | 76,427.50 |
| beta_60m | 0.183 | 0 | 5.86 | -1.06 | -49.60 | 15,735 | 47 | 54,904.46 | 24,599.22 |
| beta_60m | 0.183 | 50 | 3.99 | -2.93 | -53.08 | 15,735 | 47 | 28,417.74 | 19,208.53 |
| beta_60m | 0.183 | 100 | 2.10 | -4.82 | -57.71 | 15,485 | 47 | 11,565.78 | 15,173.81 |
| beta_60m | 0.500 | 0 | 5.09 | -1.83 | -50.80 | 15,735 | 47 | 42,269.22 | 60,442.54 |
| beta_60m | 0.500 | 50 | 3.24 | -3.68 | -54.52 | 15,685 | 47 | 20,420.95 | 47,480.22 |
| beta_60m | 0.500 | 100 | 1.35 | -5.57 | -59.04 | 15,385 | 47 | 6,814.15 | 37,630.37 |
| rmax1_21d | 0.183 | 0 | 5.55 | -1.37 | -42.86 | 24,689 | 340 | 77,118.58 | 152,343.39 |
| rmax1_21d | 0.183 | 50 | -7.84 | -14.76 | -87.78 | 24,194 | 340 | 669.71 | 40,279.43 |
| rmax1_21d | 0.183 | 100 | -21.07 | -27.99 | -99.61 | 24,094 | 340 | 0.00 | 19,989.04 |
| rmax1_21d | 0.500 | 0 | 0.86 | -6.06 | -47.58 | 24,244 | 340 | 9,015.07 | 228,686.41 |
| rmax1_21d | 0.500 | 50 | -13.03 | -19.95 | -96.44 | 24,094 | 340 | 0.00 | 73,564.42 |
| rmax1_21d | 0.500 | 100 | -25.57 | -32.49 | -99.90 | 24,094 | 340 | 0.00 | 43,188.85 |
| dolvol_126d | 0.183 | 0 | 9.01 | +2.09 | -47.37 | 16,831 | 13 | 164,533.21 | 59,690.20 |
| dolvol_126d | 0.183 | 50 | 8.50 | +1.59 | -47.37 | 16,831 | 13 | 144,631.35 | 55,551.40 |
| dolvol_126d | 0.183 | 100 | 7.99 | +1.07 | -47.37 | 16,731 | 13 | 127,008.95 | 51,671.65 |
| dolvol_126d | 0.500 | 0 | 7.88 | +0.96 | -48.25 | 16,831 | 13 | 125,903.28 | 139,262.10 |
| dolvol_126d | 0.500 | 50 | 7.37 | +0.45 | -48.25 | 16,781 | 13 | 110,417.71 | 129,723.00 |
| dolvol_126d | 0.500 | 100 | 6.86 | -0.06 | -48.25 | 16,731 | 13 | 96,340.11 | 120,711.35 |

## Concentration and limitations (11 measures, 66 cells)

At the lower cost and zero loss reading, the dollar-volume rule traded 763 distinct stock identifiers and had 13 dead exits; the stock-specific-volatility rule traded 473 and had 23. Those counts do not prove returns were diversified. Their annual returns change by 1.02 and 1.80 percentage points respectively between zero and total loss, showing sensitivity to the assumed recovery. A stock-level attribution remains to be completed; saved trade flows alone do not establish contributions after tax and costs.

The following calendar-year account changes use the lower cost and zero loss reading, versus SPY. The first year begins on 2001-02-01; the final year includes liquidation and tax. These are account changes, including any taxes paid during the year.

| Year | SPY | Low dollar volume | Low stock-specific volatility |
| --- | ---: | ---: | ---: |
| 2001 | -16.07% | 17.26% | 12.20% |
| 2002 | -21.58% | -7.34% | -1.55% |
| 2003 | 28.18% | 28.60% | 24.72% |
| 2004 | 10.70% | 21.88% | 13.36% |
| 2005 | 4.83% | 0.04% | -0.67% |
| 2006 | 15.85% | 10.36% | 15.73% |
| 2007 | 5.15% | 3.87% | -3.10% |
| 2008 | -36.80% | -23.85% | -22.42% |
| 2009 | 26.35% | 22.96% | 16.53% |
| 2010 | 15.06% | 23.91% | 14.97% |
| 2011 | 1.89% | 5.75% | 14.60% |
| 2012 | 15.99% | 7.17% | 8.22% |
| 2013 | 31.97% | 40.44% | 24.76% |
| 2014 | 13.46% | 4.98% | 11.88% |
| 2015 | 1.23% | 6.44% | 1.98% |
| 2016 | 12.00% | 16.22% | 14.91% |
| 2017 | 21.71% | 12.25% | 18.71% |
| 2018 | -4.57% | -6.71% | -6.05% |
| 2019 | 31.22% | 20.54% | 27.17% |
| 2020 | 18.33% | 17.91% | 5.12% |
| 2021 | 28.73% | 20.53% | 27.69% |
| 2022 | -18.18% | -22.68% | -8.46% |
| 2023 | 10.84% | 11.12% | 5.50% |

McGill covers large stocks only. This 2000–2023 data period overlaps windows already used by other tests and is exploratory, not untouched. The Gu–Kelly–Xiu file was not used. The prices use combined CRSP and Yahoo release 1 and McGill load 2. Eligibility required share code 10 or 11, exchange 1 or 3, price at least $5, a present measure and a row no more than 35 days old. Missing values were not filled. Leverage was capped at 1.0. SPY was bought and held with no costs and 15% tax on final sale. The first decision was 2001-01-31; the final decision was 2023-11-30, with liquidation on 2023-12-29. The registered directions and definitions are in the [brief](2026-11-28-company-measures-brief.md).

## What went wrong first (11 measures, 66 cells)

The first overnight attempt at 23:00 on 2026-11-28 wrote its one-shot claim, then failed before scoring any cell because the SPY check mixed date time zones. Two independent reviews and a real-data smoke test found a second hidden mismatch in the monthly planner and an unspecified cutoff tie-break. A dated amendment fixed ties to the lowest permanent stock identifier first before any scoring result existed. The owner explicitly approved clearing the claim; the failed attempt was archived at `/home/flynn/logs/cm_failed_attempt_1/`. The scored run used commit `b8b01600`; the regression guard matched exactly on that commit.

The saved regression proof originally had no provenance block. A copy was saved as `/home/flynn/logs/cm_failed_attempt_1/_regression_final_backup.json` before adding a block reconstructed from the proof and driver. Its exact invocation was not recorded. All previously saved fields and cell values were verified unchanged.

A later-data check would require the owner's choice of agenda item 5, forward collection started 2026-11-30, and resolution of the corporate-action and payout gaps in [the data-gaps record](../../programme/data-gaps-free-sources-2026-11-28.md). No trading action follows from this screen. Builder and author: Codex Terra. Independent reviews by Gemini and Claude Opus follow; they have not yet been completed.
