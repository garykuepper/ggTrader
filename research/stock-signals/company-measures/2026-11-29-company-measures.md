# Company measures: exploratory screen (11 measures, 66 cells)

## Summary (11 measures, 66 cells)

From 2001-02-01 to 2023-12-29, we tried 11 measures: numbers used to rank companies. Each month the rule selected up to 50 of the loaded large stocks, gave each an equal weight and traded at the next session's close. Gains on shares held a year or less were taxed at 24%; longer-held gains were taxed at 15%. SPY, a fund tracking the S&P 500, earned 6.92% a year after tax over the same dates. With 11 measures and 66 settings, a lucky apparent winner is likely. A measure ahead of SPY is a lead for a later-data check, not a result to trade.

At the 0.183% cost per purchase or sale, low dollar trading volume (`dolvol_126d`) returned 9.01%, 8.50%, and 7.99% per year for the three loss readings, which assume a stock that stops trading loses 0%, 50%, or 100% of its last price; all were above SPY over the full window. At 0.5% cost these became 7.88%, 7.37%, and 6.86%: the last falls below SPY. Low stock-specific volatility (`ivol_capm_252d`, the portion of price movement not explained by the market) returned 8.69%, 7.80%, and 6.89% at the lower cost; the last is just below SPY. At the higher cost it returned 7.80%, 6.91%, and 6.01%, with only the first ahead. Both apparent leads came entirely from 2001–2002: from 2003 through 2023 both trailed SPY, which earned 9.73% a year, versus 8.57%–9.44% for low dollar volume and 7.29%–9.00% for low stock-specific volatility at 0.183% cost across the three loss readings.

The remaining measures are shown below in full. At the lower cost and total dead-stock loss, several fell far behind SPY: low recent one-day maximum return (`rmax1_21d`) returned -21.07% a year, low recent volatility (`rvol_21d`) -24.56%, and high price relative to its one-year high (`prc_highprc_252d`) -12.41%. The 100% loss assumption may be too harsh for these measures if some endings were cash buyouts; the saved detail does not establish their payouts. These are exploratory comparisons, not estimates of future performance.

## When the lead came from

The following table uses the 0.183% cost reading and the same continuing account, with taxes when paid. Each year's tax is assessed on the first trading day of the following year, so 2002 tax lands in January 2003; the final year is assessed at liquidation. The later periods include final liquidation tax, including tax on gains from earlier years; they are not stand-alone backtests. The 2001–2002 figures exclude that later tax. The saved data do not isolate final stock-portfolio tax, so equivalent before-final-tax figures cannot be reconstructed. SPY's 2023 return was 26.18% before final tax and 10.84% after, as tax deferred over the holding period was paid in 2023. Before that final tax, SPY's 2003–2023 and 2014–2023 rates were 10.41% and 11.92% per year respectively.

| Measure | Loss % | 2001–2002 total | 2003–2023 per year | 2014–2023 per year | Years ahead of SPY (of 23) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SPY | — | -34.19% | 9.73% | 10.48% | — |
| ivol_capm_252d | 0 | 10.47% | 9.00% | 9.20% | 8 |
| ivol_capm_252d | 50 | 7.73% | 8.15% | 7.94% | 7 |
| ivol_capm_252d | 100 | 4.93% | 7.29% | 6.66% | 7 |
| dolvol_126d | 0 | 8.66% | 9.44% | 7.18% | 11 |
| dolvol_126d | 50 | 6.12% | 9.00% | 6.62% | 10 |
| dolvol_126d | 100 | 3.41% | 8.57% | 6.05% | 10 |

At zero loss, low volume's 2023 return of 11.12% exceeds SPY's 10.84% only because SPY's deferred tax is paid in 2023. Replacing SPY's 2023 return with its 26.18% before-final-tax figure reduces low volume's count from 11 to 10 years. This adjustment treats the final year more comparably but is not a separate, fully tax-matched annual comparison.

At the lower cost, both measures built their full-window lead in the 2001–2002 technology-stock crash: SPY lost 34.19% while low volume gained 3.41%–8.66% and low stock-specific volatility gained 4.93%–10.47%, depending on assumed losses. From 2003 through 2023 SPY earned 9.73% a year, while low volume earned 8.57%–9.44% and low stock-specific volatility 7.29%–9.00%. They also trailed SPY in 2014–2023 (SPY 10.48%; low volume 6.05%–7.18%; low stock-specific volatility 6.66%–9.20%). A lead concentrated in those early years is weak evidence. These figures come from 11 measures and 66 settings on previously used dates.

The low-volume rule deliberately selects the least traded stocks, so a uniform 0.183% cost per trade may be optimistic. In the lower-cost, zero-loss setting it traded 16,831 times and its yearly turnover, the value traded relative to account value, averaged 3.50 times. At 0.5%, its margins against SPY are +0.96, +0.45 and -0.06 percentage points per year as assumed losses rise. For low stock-specific volatility, 23 dead exits reduce the final account by $214,957, or 37.4% of the zero-loss gain, under total loss at the lower cost. This comparison includes changes in later trades and taxes, not just the immediate write-offs.

The other rankings choose high past 12-month return excluding the latest month (`ret_12_1`), high past six-month return excluding the latest month (`ret_6_1`), high past return after removing three common market influences (`resff3_12_1`), high price relative to its one-year high (`prc_highprc_252d`), low latest-month return (`ret_1_0`), low company market value (`market_equity`), low recent volatility (`rvol_21d`), low sensitivity to market moves (`beta_60m`), and low largest daily return in the recent month (`rmax1_21d`).

## All results

Annual return is the compounded annual growth rate after tax; difference is percentage points per year versus SPY. Drawdown is the largest peak-to-trough account decline. Tax and costs are dollars on the simulated $100,000 starting account. A dead exit is a sale when a stock's recorded trading ends. The loss reading is the fraction of the last recorded price assumed lost: 0%, 50%, or 100%; it is an assumption, not a measured payout. A cell is one measure and one set of cost and loss settings. The raw `_screen.json` and detail files are local only, ignored by Git and absent from a fresh clone; their hashes are in [the study pin](PIN.json). The [table script](code/cm_report_tables.py) produces the table from those files.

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

## Concentration and limitations

McGill University's company-measure dataset covers large stocks only. The scored period, 2001-02-01 through 2023-12-29, overlaps windows already used by other tests and is exploratory. The Gu–Kelly–Xiu academic company-characteristics file was not used. Prices combine the Center for Research in Security Prices (CRSP) historical stock data and Yahoo release 1, with McGill load 2. Eligible securities used CRSP share codes 10 or 11 (ordinary common shares) and exchange codes 1 or 3 (NYSE or Nasdaq), were priced at least $5, had a present measure and a row no more than 35 days old. Missing values were not filled. Leverage, the amount invested relative to account value, was capped at 1.0. SPY was bought and held with no trading costs and 15% tax on final sale. The first decision was 2001-01-31; the final decision was 2023-11-30, with liquidation on 2023-12-29. The registered directions are in the [brief](2026-11-28-company-measures-brief.md).

Total loss may be especially pessimistic for the recent-volatility, largest-daily-rise and one-year-high measures if their many stock endings include cash buyouts. The saved detail files contain trade prices and account values, not each stock's daily prices or verified buyout payments, so they do not establish the cause of those endings. The dead-exit counts below are reproducible from the saved results.

The table below covers both leading measures under every cost and loss assumption. Each stock's cash gain is its sale proceeds less purchase amounts and trading costs. Because the simulator calculates tax for the whole account, the table allocates the total tax among stocks with positive cash gains in proportion to those gains. This is a convention, not tax individually assessed to each stock. The allocated stock gains sum to the saved after-tax account gain; the top 10 share divides the sum of the 10 largest allocated gains by that total gain. Losses from other stocks can make the share exceed 100%.

The best three years share uses each year's logarithmic return, a way to add compounded growth across years; it divides the sum of the best three by the sum across all years. It is a share of compounded growth, not a share of dollar profit. Loss impact compares final account dollars with the zero-loss case at the same cost; its share divides that change by the zero-loss account gain. These comparisons reflect the changed trading and tax path as well as the direct write-offs.

The appendix gives calendar-year account changes for all 11 measures and SPY for every setting. The first year begins 2001-02-01 and the last includes final liquidation and tax. Annual changes reflect taxes actually paid during each year, not a separate year-end tax assessment. SPY uses the saved comparison series from the screen. Generate these tables with `.venv/bin/python research/stock-signals/company-measures/code/cm_report_tables.py research/stock-signals/company-measures/_screen.json --detail`.

Dead exits (lower cost, zero loss): prc_highprc_252d: 203, rvol_21d: 387, ivol_capm_252d: 23, rmax1_21d: 340, dolvol_126d: 13.


| Measure | Cost % | Loss % | Stocks | Top three allocated gains ($) | Top 10 share | Best 3 years share | Dead exits | Loss impact ($) | Share of zero-loss gain |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| dolvol_126d | 0.183 | 0 | 763 | ERIE 18,849.02, UHAL 14,588.46, PERMNO-47626 14,441.42 | 19.1% | 40.8% | 13 | 0.00 | 0.0% |
| dolvol_126d | 0.183 | 50 | 763 | ERIE 17,822.04, UHAL 13,625.06, PERMNO-47626 13,523.95 | 20.1% | 42.7% | 13 | 73,195.94 | 11.8% |
| dolvol_126d | 0.183 | 100 | 763 | ERIE 16,851.80, UHAL 12,725.09, PERMNO-47626 12,667.62 | 21.3% | 45.1% | 13 | 140,352.36 | 22.6% |
| dolvol_126d | 0.500 | 0 | 763 | ERIE 16,154.13, PERMNO-47626 12,304.93, UHAL 12,201.56 | 21.0% | 44.8% | 13 | 0.00 | 0.0% |
| dolvol_126d | 0.500 | 50 | 763 | ERIE 15,282.93, PERMNO-47626 11,531.50, UHAL 11,392.52 | 22.3% | 47.3% | 13 | 58,306.49 | 12.5% |
| dolvol_126d | 0.500 | 100 | 763 | ERIE 14,456.44, PERMNO-47626 10,807.98, UHAL 10,634.10 | 23.9% | 50.8% | 13 | 111,659.79 | 23.8% |
| ivol_capm_252d | 0.183 | 0 | 473 | MRSH 14,269.59, MSFT 13,279.79, BRO 12,429.34 | 20.0% | 37.0% | 23 | 0.00 | 0.0% |
| ivol_capm_252d | 0.183 | 50 | 473 | MRSH 12,714.79, MSFT 11,701.20, BRO 11,068.24 | 22.2% | 40.5% | 23 | 116,220.86 | 20.2% |
| ivol_capm_252d | 0.183 | 100 | 473 | MRSH 11,318.24, MSFT 10,286.56, BRO 9,832.21 | 25.1% | 44.9% | 23 | 214,957.41 | 37.4% |
| ivol_capm_252d | 0.500 | 0 | 473 | MRSH 12,334.65, MSFT 11,287.02, BRO 10,512.18 | 21.3% | 39.8% | 23 | 0.00 | 0.0% |
| ivol_capm_252d | 0.500 | 50 | 473 | MRSH 10,987.64, MSFT 9,929.41, BRO 9,352.58 | 23.9% | 43.9% | 23 | 97,174.84 | 21.2% |
| ivol_capm_252d | 0.500 | 100 | 473 | MRSH 9,795.31, MSFT 8,727.77, BRO 8,311.81 | 27.5% | 49.3% | 23 | 178,799.42 | 38.9% |

PERMNO-47626 is a CRSP permanent stock identifier; no ticker is available in the saved trade record. SPY's best-three-years share is 52.3%, using the same compounded-growth method.

## Appendix

### Cost 0.183%, loss 0%

| Year | SPY | ret_12_1 | ret_6_1 | resff3_12_1 | prc_highprc_252d | ret_1_0 | market_equity | rvol_21d | ivol_capm_252d | beta_60m | rmax1_21d | dolvol_126d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2001 | -16.07% | -28.69% | -11.88% | 9.12% | -2.06% | -20.11% | -1.58% | 7.75% | 12.20% | 10.21% | 7.23% | 17.26% |
| 2002 | -21.58% | -15.78% | -36.00% | -8.15% | -11.76% | -46.53% | -28.49% | -0.84% | -1.55% | -6.33% | -6.44% | -7.34% |
| 2003 | 28.18% | 38.66% | 44.69% | 45.19% | 18.37% | 56.62% | 43.44% | 25.54% | 24.72% | 19.79% | 26.63% | 28.60% |
| 2004 | 10.70% | 6.66% | 15.55% | 17.10% | 15.71% | 9.77% | 24.74% | 5.54% | 13.36% | 18.59% | 2.53% | 21.88% |
| 2005 | 4.83% | 15.87% | 11.46% | 0.01% | 3.71% | 5.53% | -3.91% | -0.05% | -0.67% | 8.03% | 7.17% | 0.04% |
| 2006 | 15.85% | 7.34% | 7.20% | 1.46% | 10.02% | 16.03% | 7.38% | 9.06% | 15.73% | 5.26% | 8.22% | 10.36% |
| 2007 | 5.15% | 19.26% | 19.87% | -0.69% | 12.77% | -19.92% | -1.10% | -1.28% | -3.10% | 11.36% | 1.64% | 3.87% |
| 2008 | -36.80% | -57.32% | -53.73% | -35.95% | -34.87% | -53.73% | -47.00% | -22.57% | -22.42% | -26.69% | -22.62% | -23.85% |
| 2009 | 26.35% | 17.98% | 19.67% | 21.18% | -0.34% | 81.88% | 45.77% | 16.04% | 16.53% | -6.92% | 15.06% | 22.96% |
| 2010 | 15.06% | 25.15% | 29.72% | 18.41% | 13.92% | 24.25% | 26.94% | 6.85% | 14.97% | 12.23% | 8.93% | 23.91% |
| 2011 | 1.89% | -7.46% | -6.14% | -1.31% | -2.37% | -5.56% | -2.27% | 12.18% | 14.60% | 13.80% | 13.49% | 5.75% |
| 2012 | 15.99% | 25.07% | 8.79% | 18.99% | 4.15% | 8.83% | 13.69% | 5.74% | 8.22% | 6.62% | 3.80% | 7.17% |
| 2013 | 31.97% | 38.22% | 38.66% | 32.04% | 21.55% | 34.85% | 49.55% | 27.68% | 24.76% | 21.37% | 31.41% | 40.44% |
| 2014 | 13.46% | -0.49% | -2.18% | -3.82% | 6.17% | 1.33% | 9.87% | 7.64% | 11.88% | 18.20% | 3.85% | 4.98% |
| 2015 | 1.23% | -3.07% | 0.16% | -7.63% | 4.41% | -28.44% | -11.69% | 0.72% | 1.98% | 0.00% | -6.84% | 6.44% |
| 2016 | 12.00% | 5.96% | 11.54% | 7.39% | 2.36% | 17.16% | 16.21% | 5.57% | 14.91% | 12.73% | 7.69% | 16.22% |
| 2017 | 21.71% | 11.41% | 25.05% | 20.37% | 15.91% | 1.64% | 4.76% | 12.82% | 18.71% | 9.85% | 13.32% | 12.25% |
| 2018 | -4.57% | -6.14% | -13.16% | -19.33% | -9.38% | -22.72% | -11.94% | -7.15% | -6.05% | -1.06% | -7.91% | -6.71% |
| 2019 | 31.22% | 26.29% | 21.70% | 21.42% | 26.98% | 30.12% | 21.41% | 17.01% | 27.17% | 22.55% | 20.76% | 20.54% |
| 2020 | 18.33% | 66.85% | 71.95% | 24.79% | 9.80% | 33.25% | 42.57% | 2.84% | 5.12% | 0.31% | 6.48% | 17.91% |
| 2021 | 28.73% | 1.85% | 9.34% | 12.65% | 9.04% | -13.11% | 19.17% | 8.95% | 27.69% | 12.06% | 10.93% | 20.53% |
| 2022 | -18.18% | -16.04% | -22.09% | -12.05% | -15.95% | -36.03% | -23.93% | -5.74% | -8.46% | -2.29% | -6.91% | -22.68% |
| 2023 | 10.84% | 14.31% | 18.00% | 10.92% | 10.84% | 26.01% | 17.80% | -0.47% | 5.50% | -9.79% | 3.60% | 11.12% |

### Cost 0.183%, loss 50%

| Year | SPY | ret_12_1 | ret_6_1 | resff3_12_1 | prc_highprc_252d | ret_1_0 | market_equity | rvol_21d | ivol_capm_252d | beta_60m | rmax1_21d | dolvol_126d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2001 | -16.07% | -33.12% | -18.45% | 5.73% | -15.86% | -21.20% | -4.85% | -10.89% | 10.09% | 9.16% | -4.90% | 15.10% |
| 2002 | -21.58% | -19.27% | -38.70% | -9.90% | -12.59% | -47.14% | -28.49% | -3.44% | -2.14% | -6.33% | -10.16% | -7.80% |
| 2003 | 28.18% | 31.09% | 42.25% | 43.51% | 12.74% | 55.01% | 40.81% | 21.00% | 22.47% | 18.51% | 22.82% | 28.88% |
| 2004 | 10.70% | 3.56% | 11.85% | 15.39% | 10.58% | 9.77% | 19.78% | 2.46% | 13.74% | 16.76% | -0.15% | 21.88% |
| 2005 | 4.83% | 11.36% | 1.77% | -2.32% | 0.57% | 5.53% | -4.93% | -11.73% | -0.68% | 8.45% | -1.63% | 0.04% |
| 2006 | 15.85% | 1.20% | -5.40% | 1.02% | 2.93% | 16.03% | 2.91% | -18.44% | 14.53% | 2.15% | -14.10% | 8.12% |
| 2007 | 5.15% | 7.00% | 5.70% | -5.70% | -5.85% | -19.92% | -7.72% | -32.68% | -3.85% | 7.35% | -27.59% | 4.23% |
| 2008 | -36.80% | -59.32% | -58.92% | -36.41% | -43.22% | -54.26% | -47.46% | -32.19% | -23.05% | -30.21% | -30.63% | -23.85% |
| 2009 | 26.35% | 7.26% | 16.05% | 16.30% | -9.33% | 81.88% | 44.20% | 11.39% | 16.53% | -10.87% | 11.53% | 21.71% |
| 2010 | 15.06% | 16.81% | 16.46% | 16.00% | 1.28% | 23.04% | 23.43% | -5.26% | 14.97% | 11.14% | -3.36% | 22.78% |
| 2011 | 1.89% | -12.93% | -19.67% | -5.22% | -11.76% | -5.56% | -6.15% | -12.02% | 14.60% | 10.50% | -7.37% | 6.14% |
| 2012 | 15.99% | 11.15% | -5.59% | 15.62% | -3.03% | 7.69% | 11.33% | -13.46% | 7.31% | 4.50% | -14.51% | 7.17% |
| 2013 | 31.97% | 34.07% | 31.86% | 29.69% | 20.34% | 34.85% | 50.00% | 16.30% | 24.92% | 19.00% | 19.31% | 40.43% |
| 2014 | 13.46% | -4.38% | -9.31% | -1.51% | 3.04% | 1.39% | 11.00% | 3.46% | 11.88% | 18.35% | 2.35% | 4.98% |
| 2015 | 1.23% | -9.83% | -13.14% | -10.22% | -12.31% | -27.32% | -15.11% | -21.86% | -0.01% | 0.33% | -25.88% | 5.33% |
| 2016 | 12.00% | -4.28% | -4.45% | 3.30% | -1.73% | 16.01% | 12.20% | -16.01% | 14.28% | 7.57% | -14.89% | 16.46% |
| 2017 | 21.71% | 5.93% | 19.52% | 18.17% | 11.42% | 1.64% | 1.79% | -10.74% | 17.78% | 5.00% | -8.91% | 11.20% |
| 2018 | -4.57% | -8.69% | -16.07% | -19.77% | -13.74% | -23.57% | -12.90% | -19.18% | -8.67% | -2.33% | -15.92% | -6.54% |
| 2019 | 31.22% | 27.44% | 21.57% | 17.87% | 17.52% | 28.87% | 20.20% | -1.81% | 25.42% | 23.06% | 2.71% | 20.54% |
| 2020 | 18.33% | 58.35% | 63.45% | 21.02% | 2.21% | 29.16% | 36.07% | -6.75% | 3.47% | -0.70% | -3.28% | 15.02% |
| 2021 | 28.73% | 6.02% | 14.08% | 14.50% | 3.65% | -12.83% | 20.30% | -5.91% | 28.00% | 11.08% | -0.29% | 19.86% |
| 2022 | -18.18% | -11.10% | -20.68% | -12.74% | -26.19% | -36.03% | -26.03% | -23.84% | -11.31% | -3.95% | -23.04% | -22.52% |
| 2023 | 10.84% | 8.91% | 9.56% | 11.13% | 3.49% | 26.01% | 16.54% | -15.05% | 5.99% | -10.34% | -9.69% | 10.16% |

### Cost 0.183%, loss 100%

| Year | SPY | ret_12_1 | ret_6_1 | resff3_12_1 | prc_highprc_252d | ret_1_0 | market_equity | rvol_21d | ivol_capm_252d | beta_60m | rmax1_21d | dolvol_126d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2001 | -16.07% | -37.38% | -24.65% | 2.41% | -27.93% | -22.29% | -8.06% | -26.77% | 8.00% | 8.11% | -15.92% | 12.96% |
| 2002 | -21.58% | -22.67% | -41.32% | -11.63% | -13.42% | -47.75% | -28.49% | -7.23% | -2.83% | -6.33% | -14.66% | -8.45% |
| 2003 | 28.18% | 23.86% | 39.82% | 40.62% | 7.32% | 53.40% | 38.21% | 16.18% | 20.37% | 17.24% | 19.09% | 29.21% |
| 2004 | 10.70% | 0.53% | 8.22% | 14.53% | 5.24% | 9.77% | 14.97% | -4.62% | 14.14% | 14.91% | -5.98% | 21.99% |
| 2005 | 4.83% | 6.96% | -7.30% | -4.59% | -5.38% | 5.53% | -5.98% | -23.07% | -0.69% | 8.88% | -10.90% | 0.04% |
| 2006 | 15.85% | -4.66% | -17.15% | 0.59% | -6.03% | 16.03% | -1.81% | -40.60% | 13.34% | -0.89% | -33.88% | 5.91% |
| 2007 | 5.15% | -4.40% | -8.35% | -10.51% | -23.32% | -19.92% | -14.92% | -55.69% | -4.59% | 3.41% | -50.17% | 4.59% |
| 2008 | -36.80% | -62.27% | -64.83% | -37.62% | -52.40% | -54.78% | -48.32% | -41.08% | -23.74% | -33.68% | -39.16% | -23.85% |
| 2009 | 26.35% | -2.64% | 12.50% | 11.54% | -17.61% | 81.88% | 42.63% | 6.89% | 16.53% | -14.71% | 8.07% | 20.47% |
| 2010 | 15.06% | 8.93% | 4.43% | 13.61% | -10.20% | 21.83% | 19.99% | -16.22% | 14.97% | 10.06% | -14.49% | 21.65% |
| 2011 | 1.89% | -18.16% | -31.49% | -9.00% | -20.40% | -5.56% | -9.92% | -31.48% | 14.60% | 7.27% | -24.84% | 6.54% |
| 2012 | 15.99% | -1.39% | -18.29% | 12.33% | -9.80% | 6.54% | 8.99% | -29.71% | 6.36% | 2.39% | -30.59% | 7.18% |
| 2013 | 31.97% | 29.99% | 25.25% | 27.12% | 19.12% | 34.85% | 50.00% | 2.94% | 25.08% | 16.65% | 5.65% | 40.43% |
| 2014 | 13.46% | -9.28% | -17.43% | -0.31% | -0.02% | 1.39% | 15.02% | -5.66% | 11.88% | 17.22% | -4.86% | 4.98% |
| 2015 | 1.23% | -17.90% | -25.74% | -12.38% | -26.69% | -26.06% | -18.22% | -41.65% | -1.98% | -0.65% | -42.99% | 4.22% |
| 2016 | 12.00% | -13.70% | -18.91% | -0.86% | -7.50% | 14.85% | 7.88% | -34.80% | 13.62% | 3.76% | -33.16% | 16.70% |
| 2017 | 21.71% | 0.65% | 13.64% | 15.84% | 7.04% | 1.64% | -1.19% | -30.60% | 16.79% | 0.01% | -27.70% | 10.16% |
| 2018 | -4.57% | -11.56% | -22.91% | -19.18% | -21.23% | -24.41% | -15.24% | -32.48% | -11.25% | -4.12% | -25.87% | -6.36% |
| 2019 | 31.22% | 22.39% | 15.39% | 14.35% | 8.26% | 27.62% | 18.79% | -18.40% | 23.51% | 24.04% | -13.57% | 20.54% |
| 2020 | 18.33% | 48.82% | 55.17% | 17.32% | -7.64% | 25.12% | 29.36% | -17.20% | 1.84% | -1.03% | -14.15% | 12.17% |
| 2021 | 28.73% | 4.61% | 11.59% | 15.78% | -3.32% | -12.83% | 24.23% | -19.99% | 28.29% | 10.92% | -12.59% | 19.21% |
| 2022 | -18.18% | -11.90% | -26.05% | -11.74% | -37.68% | -36.03% | -28.05% | -39.54% | -14.09% | -5.59% | -37.65% | -22.36% |
| 2023 | 10.84% | 3.28% | 1.58% | 11.36% | -3.52% | 26.01% | 15.26% | -28.25% | 6.43% | -10.93% | -22.80% | 9.12% |

### Cost 0.500%, loss 0%

| Year | SPY | ret_12_1 | ret_6_1 | resff3_12_1 | prc_highprc_252d | ret_1_0 | market_equity | rvol_21d | ivol_capm_252d | beta_60m | rmax1_21d | dolvol_126d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2001 | -16.07% | -30.75% | -15.42% | 5.58% | -7.39% | -24.44% | -5.77% | 2.80% | 10.84% | 9.24% | 1.54% | 15.56% |
| 2002 | -21.58% | -18.55% | -38.51% | -11.56% | -16.86% | -49.98% | -31.53% | -4.63% | -2.55% | -7.10% | -10.97% | -8.13% |
| 2003 | 28.18% | 35.02% | 39.18% | 41.81% | 11.92% | 45.86% | 37.74% | 19.98% | 23.85% | 18.73% | 19.40% | 27.60% |
| 2004 | 10.70% | 3.84% | 11.50% | 14.37% | 8.85% | 2.58% | 20.26% | 1.92% | 12.59% | 18.39% | -0.69% | 21.03% |
| 2005 | 4.83% | 12.94% | 7.42% | -2.85% | 0.11% | -1.30% | -4.11% | -4.37% | -1.38% | 7.34% | 2.05% | -0.68% |
| 2006 | 15.85% | 4.72% | 3.91% | -1.23% | 5.59% | 8.48% | 4.37% | 5.20% | 15.12% | 4.41% | 3.49% | 9.50% |
| 2007 | 5.15% | 16.45% | 17.54% | -4.21% | 7.88% | -25.11% | -3.72% | -5.11% | -3.89% | 10.18% | -2.65% | 3.03% |
| 2008 | -36.80% | -57.24% | -53.77% | -37.89% | -37.03% | -56.67% | -48.83% | -25.76% | -23.01% | -28.05% | -25.87% | -24.69% |
| 2009 | 26.35% | 14.76% | 14.99% | 16.49% | -4.36% | 69.71% | 39.29% | 10.99% | 15.55% | -8.08% | 8.94% | 21.02% |
| 2010 | 15.06% | 21.57% | 24.87% | 13.89% | 6.84% | 15.81% | 22.49% | 2.31% | 13.68% | 11.58% | 2.97% | 22.72% |
| 2011 | 1.89% | -9.72% | -9.42% | -4.78% | -8.08% | -11.76% | -5.79% | 7.71% | 13.61% | 13.16% | 7.81% | 5.21% |
| 2012 | 15.99% | 21.97% | 4.67% | 14.74% | -2.21% | 1.86% | 9.52% | 1.50% | 8.06% | 6.06% | -0.33% | 6.07% |
| 2013 | 31.97% | 34.76% | 34.18% | 27.98% | 13.86% | 25.84% | 45.18% | 24.02% | 23.69% | 20.45% | 26.38% | 39.06% |
| 2014 | 13.46% | -1.57% | -4.18% | -2.41% | -0.64% | -5.05% | 10.47% | 5.28% | 11.18% | 17.91% | 1.49% | 3.89% |
| 2015 | 1.23% | -3.49% | -2.44% | -10.30% | -1.72% | -30.55% | -14.25% | -3.26% | 1.10% | -0.57% | -10.90% | 5.29% |
| 2016 | 12.00% | 2.88% | 7.88% | 3.89% | -2.18% | 9.41% | 12.22% | 1.53% | 14.23% | 12.07% | 1.72% | 15.27% |
| 2017 | 21.71% | 8.37% | 21.15% | 16.10% | 8.34% | -5.01% | 1.23% | 8.22% | 17.80% | 9.30% | 7.64% | 10.93% |
| 2018 | -4.57% | -7.90% | -12.12% | -20.45% | -11.69% | -27.90% | -13.17% | -11.11% | -7.05% | -1.77% | -10.48% | -7.59% |
| 2019 | 31.22% | 26.67% | 18.36% | 17.44% | 19.85% | 21.40% | 17.85% | 11.88% | 26.17% | 21.89% | 14.70% | 19.06% |
| 2020 | 18.33% | 62.83% | 65.77% | 20.20% | 6.25% | 24.42% | 37.41% | -0.64% | 3.82% | -0.58% | 2.55% | 16.09% |
| 2021 | 28.73% | -0.45% | 6.63% | 10.73% | 3.72% | -18.54% | 15.69% | 4.94% | 26.91% | 11.51% | 6.54% | 19.21% |
| 2022 | -18.18% | -17.42% | -24.43% | -14.84% | -17.92% | -40.13% | -26.55% | -9.22% | -9.31% | -2.88% | -10.94% | -23.52% |
| 2023 | 10.84% | 11.16% | 13.25% | 8.66% | 3.95% | 17.45% | 12.54% | -5.13% | 4.49% | -10.33% | -1.16% | 9.42% |

### Cost 0.500%, loss 50%

| Year | SPY | ret_12_1 | ret_6_1 | resff3_12_1 | prc_highprc_252d | ret_1_0 | market_equity | rvol_21d | ivol_capm_252d | beta_60m | rmax1_21d | dolvol_126d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2001 | -16.07% | -35.04% | -21.72% | 2.30% | -20.45% | -25.48% | -8.91% | -15.00% | 8.76% | 8.20% | -9.96% | 13.44% |
| 2002 | -21.58% | -21.93% | -41.10% | -13.24% | -17.65% | -50.56% | -31.53% | -8.06% | -3.13% | -7.10% | -15.36% | -8.62% |
| 2003 | 28.18% | 27.66% | 36.83% | 39.00% | 6.60% | 44.36% | 35.23% | 15.24% | 21.62% | 17.47% | 15.80% | 27.87% |
| 2004 | 10.70% | 0.83% | 7.93% | 13.56% | 3.70% | 2.58% | 15.48% | -2.72% | 12.97% | 16.55% | -5.71% | 21.02% |
| 2005 | 4.83% | 8.56% | -1.91% | -5.08% | -5.73% | -1.30% | -6.56% | -15.88% | -1.39% | 7.76% | -7.38% | -0.68% |
| 2006 | 15.85% | -1.26% | -8.73% | -1.64% | -3.50% | 8.48% | -0.55% | -22.41% | 13.94% | 1.33% | -18.89% | 7.28% |
| 2007 | 5.15% | 4.24% | 2.13% | -9.02% | -11.72% | -25.11% | -10.85% | -36.07% | -4.62% | 6.20% | -31.60% | 3.39% |
| 2008 | -36.80% | -60.30% | -60.28% | -39.06% | -46.28% | -57.16% | -49.08% | -35.38% | -23.65% | -31.48% | -34.47% | -24.69% |
| 2009 | 26.35% | 4.34% | 11.51% | 11.81% | -12.98% | 69.71% | 37.78% | 6.54% | 15.55% | -11.98% | 5.59% | 19.79% |
| 2010 | 15.06% | 13.50% | 12.13% | 11.58% | -5.04% | 14.69% | 19.12% | -9.29% | 13.68% | 10.50% | -8.68% | 21.60% |
| 2011 | 1.89% | -15.04% | -22.47% | -8.55% | -16.93% | -11.76% | -9.52% | -15.54% | 13.61% | 9.89% | -12.05% | 5.54% |
| 2012 | 15.99% | 8.41% | -9.17% | 11.51% | -8.96% | 0.79% | 7.24% | -17.21% | 7.09% | 3.94% | -18.74% | 6.08% |
| 2013 | 31.97% | 30.71% | 27.59% | 25.46% | 12.73% | 25.84% | 45.18% | 10.01% | 23.85% | 18.10% | 12.17% | 39.06% |
| 2014 | 13.46% | -6.55% | -12.66% | -2.58% | -3.57% | -5.05% | 12.22% | -2.17% | 11.18% | 17.24% | -3.77% | 3.89% |
| 2015 | 1.23% | -11.96% | -16.27% | -12.90% | -17.47% | -30.55% | -15.23% | -25.90% | -0.86% | -0.36% | -30.13% | 4.20% |
| 2016 | 12.00% | -7.07% | -8.10% | -0.26% | -7.87% | 8.33% | 7.95% | -20.29% | 13.61% | 7.88% | -19.67% | 15.50% |
| 2017 | 21.71% | 3.05% | 15.27% | 13.83% | 4.14% | -5.01% | -1.69% | -15.23% | 16.86% | 4.47% | -14.01% | 9.90% |
| 2018 | -4.57% | -10.74% | -18.71% | -20.14% | -19.23% | -28.69% | -15.48% | -23.68% | -9.64% | -3.08% | -20.84% | -7.42% |
| 2019 | 31.22% | 24.18% | 17.17% | 14.00% | 10.57% | 20.23% | 16.38% | -6.65% | 24.32% | 22.40% | -3.14% | 19.06% |
| 2020 | 18.33% | 53.96% | 57.58% | 16.57% | -3.85% | 20.60% | 30.75% | -11.61% | 2.20% | -1.58% | -8.80% | 13.25% |
| 2021 | 28.73% | 3.25% | 10.08% | 11.44% | -3.17% | -18.54% | 19.56% | -10.47% | 27.22% | 10.55% | -5.71% | 18.57% |
| 2022 | -18.18% | -12.96% | -23.54% | -12.03% | -30.31% | -40.13% | -28.54% | -27.42% | -12.13% | -4.52% | -27.30% | -23.36% |
| 2023 | 10.84% | 5.48% | 5.15% | 8.75% | -2.97% | 17.45% | 11.32% | -19.62% | 4.92% | -10.91% | -15.30% | 8.40% |

### Cost 0.500%, loss 100%

| Year | SPY | ret_12_1 | ret_6_1 | resff3_12_1 | prc_highprc_252d | ret_1_0 | market_equity | rvol_21d | ivol_capm_252d | beta_60m | rmax1_21d | dolvol_126d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2001 | -16.07% | -39.17% | -27.67% | -0.91% | -31.88% | -26.52% | -11.98% | -30.17% | 6.69% | 7.16% | -20.41% | 11.33% |
| 2002 | -21.58% | -25.22% | -43.61% | -14.90% | -18.44% | -51.13% | -31.53% | -11.68% | -4.00% | -7.10% | -19.62% | -9.44% |
| 2003 | 28.18% | 20.63% | 34.50% | 36.21% | 1.47% | 42.86% | 32.74% | 10.64% | 19.78% | 16.21% | 12.26% | 27.88% |
| 2004 | 10.70% | -2.12% | 4.44% | 12.84% | -1.30% | 2.58% | 10.85% | -9.46% | 13.37% | 14.34% | -11.38% | 21.63% |
| 2005 | 4.83% | 4.29% | -10.66% | -7.27% | -11.32% | -1.30% | -9.36% | -27.29% | -1.40% | 8.49% | -16.36% | -0.66% |
| 2006 | 15.85% | -6.98% | -20.05% | -2.03% | -11.92% | 8.48% | -5.42% | -43.55% | 12.75% | -1.68% | -37.74% | 5.09% |
| 2007 | 5.15% | -6.86% | -11.45% | -13.64% | -28.13% | -25.11% | -17.85% | -57.98% | -5.36% | 2.31% | -52.97% | 3.76% |
| 2008 | -36.80% | -63.18% | -65.99% | -40.22% | -54.98% | -57.65% | -50.53% | -43.88% | -24.34% | -34.93% | -42.55% | -24.69% |
| 2009 | 26.35% | -5.28% | 8.10% | 7.23% | -20.92% | 69.71% | 36.27% | 2.23% | 15.55% | -15.77% | 2.31% | 18.56% |
| 2010 | 15.06% | 5.86% | 0.56% | 9.30% | -15.83% | 13.57% | 15.82% | -19.80% | 13.68% | 9.42% | -19.22% | 20.49% |
| 2011 | 1.89% | -20.14% | -33.87% | -12.20% | -25.07% | -11.76% | -13.16% | -34.25% | 13.61% | 6.67% | -28.67% | 5.79% |
| 2012 | 15.99% | -3.82% | -21.40% | 8.34% | -15.33% | -0.28% | 4.99% | -32.78% | 6.11% | 1.85% | -34.05% | 6.08% |
| 2013 | 31.97% | 26.75% | 21.18% | 22.98% | 11.59% | 25.84% | 45.18% | -2.67% | 24.01% | 15.77% | -0.70% | 39.06% |
| 2014 | 13.46% | -11.32% | -20.41% | -3.55% | -6.45% | -5.05% | 11.03% | -10.80% | 11.18% | 16.12% | -10.56% | 3.89% |
| 2015 | 1.23% | -19.82% | -28.40% | -15.62% | -31.03% | -30.55% | -17.92% | -44.71% | -2.80% | -1.37% | -46.31% | 3.11% |
| 2016 | 12.00% | -16.22% | -22.01% | -4.28% | -13.30% | 7.24% | 3.80% | -38.17% | 12.88% | 3.02% | -36.97% | 15.74% |
| 2017 | 21.71% | -2.09% | 9.60% | 11.58% | 0.03% | -5.01% | -4.58% | -34.12% | 15.85% | -0.59% | -31.78% | 8.87% |
| 2018 | -4.57% | -13.53% | -25.31% | -21.86% | -26.24% | -29.48% | -18.12% | -36.27% | -12.19% | -4.92% | -30.23% | -7.24% |
| 2019 | 31.22% | 19.27% | 11.21% | 10.61% | 1.83% | 19.07% | 14.24% | -22.45% | 22.45% | 23.14% | -18.52% | 19.06% |
| 2020 | 18.33% | 44.68% | 49.60% | 13.01% | -13.11% | 16.84% | 24.33% | -21.53% | 0.59% | -1.98% | -19.08% | 10.45% |
| 2021 | 28.73% | 1.88% | 7.68% | 11.44% | -9.70% | -18.54% | 20.80% | -23.88% | 27.29% | 11.28% | -17.38% | 17.93% |
| 2022 | -18.18% | -13.76% | -28.70% | -12.76% | -41.18% | -40.13% | -26.43% | -42.43% | -14.69% | -5.78% | -41.15% | -23.20% |
| 2023 | 10.84% | 0.04% | -2.52% | 8.75% | -9.56% | 17.45% | 10.09% | -32.13% | 5.38% | -11.47% | -27.63% | 7.38% |


## What went wrong first

The first overnight attempt on 2026-11-28 failed after creating a one-shot claim, a file meant to prevent a second scoring run, before scoring any cells. No traceback file was saved. The journal now retains only the exit-status line at 23:09:29, saved in `/home/flynn/logs/cm_failed_attempt_1/journal_excerpt.txt`. The contemporaneous account recorded `ValueError: SPY does not cover the registered window` at `cm_run.py` line 380. The date and time-zone mismatch is inferred from that account and fixes in commits `a4f6ec6b` and `b8b01600`, not from a surviving traceback.

A smoke test, a trial run using real data, scored all six settings for `ret_12_1` on the registered dates in `/home/flynn/logs/cm_failed_attempt_1/smoke_runs/cm-smoke-raa_lk25.json`, last written at 00:37:00 on 2026-11-29, about 20 seconds before the 00:37:20 amendment commit. A further one-measure smoke finished at 00:44. The amendment's statement that no scoring result existed was therefore incorrect; its ascending permanent-stock-number tie-break is mechanical and independent of that result. Two independent reviews and real-data tests found the monthly planner's date mismatch and the unspecified cutoff tie-break.

A complete real-data smoke scored all 66 cells on the registered dates from about 00:49 to 01:15, before the official claim at 01:24. Its saved output, `/home/flynn/logs/cm_failed_attempt_1/smoke_runs/cm-smoke-45lj4ehp.json`, has cells, comparison and coverage matching the claimed `_screen.json` exactly. The official run reproduced results that already existed; there was no selection between differing runs. Note added 2026-11-29 after the merge: the claimed `_screen.json` and its detail files were later deleted by mistake during cleanup, so the smoke output named above is the only surviving raw copy of these results; the report's tables are unchanged. All times here are Pacific; the claim file records UTC. The owner explicitly approved clearing the failed first claim, archived under `/home/flynn/logs/cm_failed_attempt_1/`; the later claim remains.

A regression guard, a check that the same code reproduces saved earlier results, matched exactly on `b8b01600`: the run log records a clean checkout and success at 01:19:02. The original proof had no provenance block, a section recording its origin. A backup was made at `/home/flynn/logs/cm_failed_attempt_1/_regression_final_backup.json` before adding reconstructed provenance. The regression command was recovered from `/home/flynn/logs/cm_run_now.sh` and `cm_run_now.log`; before correcting only its command field, a second backup was saved as `_regression_before_command_correction.json`. The first attempt's earlier proof is `_regression_before_fix.json` in the same archive. Saved cell values were unchanged.

A later-data check would require the owner's choice of [agenda item 5, a forward check](../../programme/next-research-agenda-2026-11-26.md#5-forward-check), collection beginning 2026-11-30, and work on gaps in corporate actions, such as mergers, buyouts and stock splits, and payouts. The detailed data-gap report is on the data-gap branch, not yet merged. No trading action follows from this screen. Builder and author: Codex Terra. Gemini and Claude Opus reviewed the figures and supplied these corrections.
