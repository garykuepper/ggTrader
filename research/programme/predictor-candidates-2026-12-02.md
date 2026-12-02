# Predictor candidates: the 209 measures, grouped (desk list)

2026-12-02. This is a reading exercise, not a test. It computes no return and registers no rule. It lists the 209 company measures loaded on 2026-11-29, groups them by what each one claims to capture, and marks the ones earlier screens already touched. It is the first step of the milestone "List candidates from the new predictors and spread data" in [Phase 1: Find ideas](../../docs/phases/find-ideas.md#candidates-from-the-new-data).

The groups come from the measure names and the way the Open Source Asset Pricing project (a free academic collection of published stock signals) usually labels them. No measure was checked against that project's documentation, so a group may be wrong for a measure whose name is unclear. Read the group as a starting point for a candidate, not as a fact about the measure.

## What the file holds

- 209 measures for each stock and month, in the table `kaggle_chars.oap_predictors` (load 12).
- 5,544,521 rows, 40,518 stocks, and month labels from 1925-12 to 2027-11.
- The load record marks its coverage as "not audited".

## Two problems to settle before any screen

1. Some month labels are in the future. Today is 2026-12-02, yet the file has rows labelled every month through 2027-11. The count falls from 11,131 stocks in 2025-12 to about 5,200 a month in 2026 and 4,900 in early 2027. It drops under 500 a month from 2027-07 onward. A row labelled with a future month cannot hold a price or a report that existed then. A follow-up check on 2026-12-02 found that price-based measures such as 12-month momentum and book-to-market stop at 2025-12, while accounting-based measures such as return on equity and asset growth run on to 2027-10. In 2027-01 only 50 of the 209 measures have any value, against 178 in 2025-12. So the future rows come from accounting measures that were carried forward past the last real month. The load does not say what the month label means. Until it is documented, treat any month after 2025-12 as unusable, and see the [predictors screen](../../docs/phases/fast-screen.md#predictors-screen) step on when each measure became public.
2. Many measures are thin. In June 2015, 88 of the 209 measures had a value for at least half of the stocks in the file, 100 had a value for between a tenth and a half, and 21 had a value for under a tenth. A measure with a value for few stocks can only rank those stocks, which may not be the large, tradable ones. The tables below show each measure's share of stocks with a value in June 2005 and June 2015.

## How to read the tables

- Share with a value is the percentage of the stocks in the file that have a value for that measure in the month, shown for June 2005 and June 2015.
- Earlier screens names a report only when its measure looks close to this one. The earlier screens built their own versions of these measures, so "related" means the idea was tried, not that this exact column was.


## Past returns and momentum (27)

| Measure | Share with a value (2005 / 2015) | Earlier screens |
|---|---|---|
| `mom12m` | 67% / 53% | Related: past 12-month return in the [company-measures screen](../stock-signals/company-measures/2026-11-29-company-measures.md) (`ret_12_1`), the [factor screen](../stock-signals/factor-screen/2026-10-21-factor-screen-nogo.md) and the [momentum screen](../stock-signals/momentum/2026-10-20-momentum-french-screen-nogo.md) |
| `mom6m` | 69% / 55% | Related: past six-month return in the [company-measures screen](../stock-signals/company-measures/2026-11-29-company-measures.md) (`ret_6_1`) |
| `mom6mjunk` | 12% / 11% |  |
| `mom12moffseason` | 71% / 56% |  |
| `momoffseason` | 67% / 53% |  |
| `momoffseason06yrplus` | 56% / 42% |  |
| `momoffseason11yrplus` | 36% / 34% |  |
| `momoffseason16yrplus` | 24% / 28% |  |
| `momseason` | 63% / 49% |  |
| `momseason06yrplus` | 52% / 40% |  |
| `momseason11yrplus` | 34% / 32% |  |
| `momseason16yrplus` | 23% / 26% |  |
| `momseasonshort` | 67% / 53% |  |
| `momrev` | 6% / 4% |  |
| `momvol` | 22% / 17% |  |
| `residualmomentum` | 74% / 71% | Related: `resff3_12_1` in the [company-measures screen](../stock-signals/company-measures/2026-11-29-company-measures.md) |
| `indmom` | 71% / 57% |  |
| `intmom` | 66% / 53% |  |
| `iomom_cust` | 47% / 37% |  |
| `iomom_supp` | 47% / 37% |  |
| `customermomentum` | 12% / 11% |  |
| `firmagemom` | 9% / 7% |  |
| `trendfactor` | 33% / 31% |  |
| `high52` | 92% / 95% | Related: `prc_highprc_252d` in the [company-measures screen](../stock-signals/company-measures/2026-11-29-company-measures.md) and the [52-week-high screen](../stock-signals/feasibility/2026-11-10-high52-screen-results.md) |
| `mrreversal` | 64% / 50% |  |
| `lrreversal` | 60% / 46% |  |
| `indretbig` | 49% / 39% |  |

## Value (price against accounting numbers) (17)

| Measure | Share with a value (2005 / 2015) | Earlier screens |
|---|---|---|
| `am` | 67% / 53% |  |
| `bm` | 59% / 43% | Related: value in the [factor screen](../stock-signals/factor-screen/2026-10-21-factor-screen-nogo.md) |
| `bmdec` | 70% / 57% |  |
| `bpebm` | 66% / 53% |  |
| `ebm` | 66% / 53% |  |
| `ep` | 48% / 35% |  |
| `cfp` | 67% / 53% |  |
| `cf` | 67% / 53% |  |
| `sp` | 67% / 53% |  |
| `entmult` | 53% / 40% |  |
| `intanbm` | 47% / 37% |  |
| `intancfp` | 37% / 26% |  |
| `intanep` | 32% / 21% |  |
| `intansp` | 49% / 38% |  |
| `accrualsbm` | 4% / 3% |  |
| `equityduration` | 74% / 59% |  |
| `analystvalue` | 38% / 34% |  |

## Profitability and quality (10)

| Measure | Share with a value (2005 / 2015) | Earlier screens |
|---|---|---|
| `gp` | 61% / 50% |  |
| `operprof` | 30% / 25% | Related: profitability in the [factor screen](../stock-signals/factor-screen/2026-10-21-factor-screen-nogo.md) |
| `operprofrd` | 45% / 34% |  |
| `cboperprof` | 47% / 35% |  |
| `roe` | 78% / 65% |  |
| `roaq` | 60% / 47% |  |
| `ps` | 11% / 8% | Related: the Piotroski-style accounting score in the [accounting-score screen](../stock-signals/feasibility/2026-11-11-accounting-score-results.md) |
| `ms` | 12% / 9% |  |
| `oscore` | 26% / 21% |  |
| `credratdg` | 67% / 53% |  |

## Investment and growth (33)

| Measure | Share with a value (2005 / 2015) | Earlier screens |
|---|---|---|
| `assetgrowth` | 73% / 59% | Related: conservative investment in the [factor screen](../stock-signals/factor-screen/2026-10-21-factor-screen-nogo.md) |
| `investment` | 55% / 48% | Related: conservative investment in the [factor screen](../stock-signals/factor-screen/2026-10-21-factor-screen-nogo.md) |
| `invgrowth` | 40% / 30% |  |
| `investppeinv` | 61% / 50% |  |
| `grcapx` | 57% / 44% |  |
| `grcapx3y` | 55% / 42% |  |
| `chinv` | 73% / 59% |  |
| `chinvia` | 60% / 47% |  |
| `grltnoa` | 71% / 56% |  |
| `noa` | 73% / 58% |  |
| `dnoa` | 73% / 59% |  |
| `chnncoa` | 73% / 58% |  |
| `chnwc` | 73% / 59% |  |
| `delcoa` | 73% / 59% |  |
| `delcol` | 73% / 59% |  |
| `delequ` | 73% / 59% |  |
| `delfinl` | 73% / 58% |  |
| `dellti` | 73% / 59% |  |
| `delnetfin` | 73% / 58% |  |
| `deldrc` | 19% / 20% |  |
| `chassetturnover` | 56% / 42% |  |
| `hire` | 78% / 63% |  |
| `cheq` | 70% / 56% |  |
| `grsaletogrinv` | 54% / 41% |  |
| `grsaletogroverhead` | 60% / 49% |  |
| `xfin` | 71% / 62% |  |
| `opleverage` | 78% / 65% |  |
| `orderbacklog` | 12% / 9% |  |
| `orderbacklogchg` | 11% / 8% |  |
| `realestate` | 37% / 29% |  |
| `tang` | 29% / 23% |  |
| `exclexp` | 54% / 46% |  |
| `gradexp` | 23% / 21% |  |

## Research, advertising and intangible spending (10)

| Measure | Share with a value (2005 / 2015) | Earlier screens |
|---|---|---|
| `rd` | 34% / 28% | Related: R&D to market value in the [R&D screen](../stock-signals/feasibility/2026-11-10-rd-exploratory-screen.md) |
| `rdcap` | 18% / 13% |  |
| `rds` | 71% / 57% |  |
| `rdipo` | 78% / 65% |  |
| `rdability` | 6% / 5% |  |
| `patentsrd` | 17% / 13% |  |
| `citationsrd` | 16% / 13% |  |
| `orgcap` | 31% / 27% |  |
| `adexp` | 27% / 23% |  |
| `brandinvest` | 13% / 11% |  |

## Accruals and earnings quality (12)

| Measure | Share with a value (2005 / 2015) | Earlier screens |
|---|---|---|
| `abnormalaccruals` | 68% / 54% |  |
| `accruals` | 73% / 59% | Related: the [low-accruals screen](../stock-signals/feasibility/2026-11-02-accruals-feasibility.md) |
| `totalaccruals` | 71% / 58% |  |
| `pctacc` | 78% / 65% |  |
| `pcttotacc` | 78% / 64% |  |
| `chforecastaccrual` | 11% / 12% |  |
| `earningsconsistency` | 35% / 25% | Related: the [earnings-consistency screen](../stock-signals/feasibility/2026-11-10-earnings-consistency-screen.md) |
| `varcf` | 61% / 45% |  |
| `tax` | 67% / 57% |  |
| `chtax` | 69% / 56% |  |
| `cashprod` | 66% / 53% |  |
| `cash` | 65% / 52% |  |

## Financing, payouts and corporate events (27)

| Measure | Share with a value (2005 / 2015) | Earlier screens |
|---|---|---|
| `shareiss1y` | 64% / 50% | Related: the [net-issuance screen](../stock-signals/net-issuance/2026-10-23-net-issuance-screen-nogo.md) |
| `shareiss5y` | 53% / 41% | Related: the [net-issuance screen](../stock-signals/net-issuance/2026-10-23-net-issuance-screen-nogo.md) |
| `sharerepurchase` | 78% / 65% |  |
| `netequityfinance` | 71% / 57% | Related: the [net-issuance screen](../stock-signals/net-issuance/2026-10-23-net-issuance-screen-nogo.md) |
| `netdebtfinance` | 67% / 56% |  |
| `netdebtprice` | 30% / 24% |  |
| `debtissuance` | 61% / 46% |  |
| `compositedebtissuance` | 47% / 36% |  |
| `compequiss` | 55% / 42% |  |
| `convdebt` | 78% / 65% |  |
| `divinit` | 71% / 57% |  |
| `divomit` | 71% / 57% |  |
| `divseason` | 26% / 22% |  |
| `divyieldst` | 25% / 22% |  |
| `payoutyield` | 23% / 23% |  |
| `netpayoutyield` | 44% / 32% |  |
| `spinoff` | 71% / 57% |  |
| `indipo` | 71% / 57% |  |
| `ageipo` | 4% / 6% |  |
| `exchswitch` | 71% / 57% |  |
| `leverage` | 66% / 53% |  |
| `bookleverage` | 78% / 65% |  |
| `retconglomerate` | 30% / 25% |  |
| `herf` | 60% / 46% |  |
| `herfasset` | 57% / 42% |  |
| `herfbe` | 57% / 42% |  |
| `firmage` | 71% / 57% |  |

## Earnings news and analyst views (22)

| Measure | Share with a value (2005 / 2015) | Earlier screens |
|---|---|---|
| `earningssurprise` | 58% / 44% | Related: the [post-earnings-drift study](../stock-signals/pead/2026-07-17-pead-nogo.md) |
| `earnsupbig` | 49% / 39% |  |
| `revenuesurprise` | 51% / 39% |  |
| `surpriserd` | 38% / 30% |  |
| `announcementreturn` | 77% / 64% |  |
| `numearnincrease` | 66% / 53% |  |
| `earningsstreak` | 35% / 34% |  |
| `earningsforecastdisparity` | 36% / 24% |  |
| `analystrevision` | 49% / 45% |  |
| `aop` | 38% / 34% |  |
| `chnanalyst` | 10% / 13% |  |
| `forecastdispersion` | 42% / 41% |  |
| `feps` | 50% / 46% |  |
| `sfe` | 17% / 16% |  |
| `fgr5yrlag` | 28% / 21% |  |
| `consrecomm` | 6% / 3% |  |
| `changeinrecommendation` | 17% / 12% |  |
| `downrecomm` | 18% / 13% |  |
| `uprecomm` | 18% / 13% |  |
| `rev6` | 45% / 43% |  |
| `meanrankrevgrowth` | 53% / 44% |  |
| `predictedfe` | 24% / 16% |  |

## Risk and volatility (15)

| Measure | Share with a value (2005 / 2015) | Earlier screens |
|---|---|---|
| `beta` | 84% / 84% | Related: `beta_60m` in the [company-measures screen](../stock-signals/company-measures/2026-11-29-company-measures.md) |
| `betafp` | 80% / 79% |  |
| `betaliquidityps` | 79% / 76% |  |
| `betatailrisk` | 50% / 37% |  |
| `betavix` | 94% / 95% |  |
| `coskewacx` | 85% / 87% |  |
| `coskewness` | 87% / 88% |  |
| `idiovol3f` | 91% / 94% | Related: `ivol_capm_252d` in the [company-measures screen](../stock-signals/company-measures/2026-11-29-company-measures.md) |
| `idiovolaht` | 90% / 92% |  |
| `realizedvol` | 91% / 94% | Related: `rvol_21d` in the [company-measures screen](../stock-signals/company-measures/2026-11-29-company-measures.md) and the [low-variance screen](../stock-signals/feasibility/2026-11-11-low-variance-results.md) |
| `returnskew` | 91% / 94% |  |
| `returnskew3f` | 91% / 94% |  |
| `volsd` | 80% / 80% |  |
| `volmkt` | 87% / 89% |  |
| `maxret` | 92% / 95% | Related: `rmax1_21d` in the [company-measures screen](../stock-signals/company-measures/2026-11-29-company-measures.md), and the [MAX-effect study](../stock-signals/max-effect/2026-07-17-max-effect-nogo.md) |

## Trading activity and liquidity (14)

| Measure | Share with a value (2005 / 2015) | Earlier screens |
|---|---|---|
| `dolvol` | 91% / 93% | Related: `dolvol_126d` in the [company-measures screen](../stock-signals/company-measures/2026-11-29-company-measures.md) |
| `illiquidity` | 86% / 88% |  |
| `bidaskspread` | 91% / 94% |  |
| `sharevol` | 10% / 8% |  |
| `std_turn` | 47% / 46% |  |
| `volumetrend` | 78% / 76% |  |
| `zerotrade1m` | 91% / 94% |  |
| `zerotrade6m` | 89% / 91% |  |
| `zerotrade12m` | 86% / 87% |  |
| `pricedelayrsq` | 87% / 87% |  |
| `pricedelayslope` | 87% / 87% |  |
| `pricedelaytstat` | 87% / 87% |  |
| `probinformedtrading` | 2% / 0% |  |
| `delbreadth` | 24% / 25% |  |

## Short interest and options (12)

| Measure | Share with a value (2005 / 2015) | Earlier screens |
|---|---|---|
| `shortinterest` | 66% / 53% | Related: the [short-interest study](../stock-signals/short-interest/2026-07-17-short-interest-nogo.md) |
| `io_shortinterest` | 1% / 1% |  |
| `recomm_shortinterest` | 4% / 3% |  |
| `optionvolume1` | 27% / 34% |  |
| `optionvolume2` | 27% / 33% |  |
| `dvolcall` | 29% / 38% |  |
| `dvolput` | 29% / 38% |  |
| `cpvolspread` | 26% / 29% |  |
| `dcpvolspread` | 29% / 38% |  |
| `rivolspread` | 28% / 32% |  |
| `skew1` | 14% / 23% |  |
| `smileslope` | 30% / 38% |  |

## Institutions, governance and other (10)

| Measure | Share with a value (2005 / 2015) | Earlier screens |
|---|---|---|
| `rio_disp` | 15% / 12% |  |
| `rio_mb` | 9% / 6% |  |
| `rio_turnover` | 10% / 7% |  |
| `rio_volatility` | 9% / 7% |  |
| `governance` | 28% / 0% |  |
| `activism1` | 8% / 0% |  |
| `activism2` | 2% / 0% |  |
| `sinalgo` | 4% / 3% |  |
| `frontier` | 32% / 25% |  |
| `fr` | 19% / 16% |  |

## Earlier screens, in one place

Twenty-two of the 209 measures have a related idea in an earlier report: the `company-measures` screen tried 11 measures, and the factor, momentum, MAX-effect, net-issuance, short-interest, post-earnings-drift, accounting-score, R&D, accruals, earnings-consistency, 52-week-high and low-variance studies each touched one or more. The company-measures screen found two measures that beat SPY (the fund that tracks the S&P 500) after costs and taxes over its whole test window at some settings, but only because of 2001 and 2002. Both trailed from 2003 on. The other studies did not meet their preset thresholds. The other 187 measures have no related earlier screen that this list knows of. That is not evidence they work. Most of them have not been tried, and the list does not say whether the ideas behind them are plausible after costs and tax.

## What comes next in the milestone

The other three steps of the milestone are done. They are in the [cost-driven list](cost-driven-candidates-2026-12-02.md):

1. List rules where trading cost is the main question, using the spread file.
2. Give each candidate a plain reason it could beat SPY after costs and tax.
3. Check each candidate against the [research snapshot](../RESEARCH_SNAPSHOT.md) before spending any effort.
