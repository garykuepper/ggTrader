# Free data for six gaps in the stock research: what looks usable, what can only be bounded, and the order of work

**Date:** 2026-11-28 (revised the same day after an independent review)
**Kind:** consolidated source review, not a test. No rule was scored and no database was read or changed.
**Inputs:** three outside research answers to the same question ([the prompt](../prompts/data-gaps-free-sources-prompt.md)), called A (long report), B (short report) and C (cautious PDF) below; our own measurements of 2026-11-28 ([raw file](../stock-signals/forward-check/_source_pilot.json)); and the data owners' own pages, read today.
**Companion:** [claims table](data-gaps-free-sources-2026-11-28-claims.md), one row per claim the plan depends on, with the page read and a status.

Every claim carries one of four labels. **VERIFIED** means I read it today on the data owner's own page or in the paper itself. **OUR-MEASUREMENT** means we measured it ourselves. **SECONDARY** means only a review or blog says so. **UNVERIFIED** means I could not confirm it. Each measurement of ours speaks only for what it tested, so its scope is stated beside it. Only free data is considered: no purchase, subscription, paid tier or card-backed trial.

## 1. Summary

The six gaps are: (1) what shareholders received when a stock stopped trading, called the delisting outcome; (2) trading volume and real trading costs before 2000 and for dead stocks; (3) daily prices for 2025 to today including stocks that died; (4) company measures stamped with the date they became public; (5) a comparison index before 1993; (6) dividends and other corporate actions (company events such as share splits, spin-offs of a division into a new stock, and mergers) for dead stocks.

**What looks usable for free, and how far each reading goes**

- **Gap 3, prices from 2025 including dead stocks: Alpaca is promising; to be tested.** Alpaca's consolidated daily bars (the SIP feed, the official combined record of trades on all US exchanges) are free for history back to 2016. VERIFIED. What we measured is narrower than the gap:
  - 20 lookups of tickers (trading symbols) picked as dead returned bars, 10 for 2017-06-01 and 10 for 2022-06-01. None was a 2025 or 2026 death, and one, CTL, was a rename.
  - 619 matched symbols agreed with Yahoo within 0.5 percentage points, over one daily price change (2026-11-03 to 2026-11-04).
  - On one listing day, 2026-11-25, 6,974 of 7,440 listed symbols came back (93.74%) and 466 did not.

  These readings support a larger test. They do not show the 2025-onward gap is filled. **The decisive test:** build an independently dated list of 2025 to 2026 listings and exits, then measure how many of the correct securities have prices through their last trading day.
- **Gap 6 from 2016 and gap 1 from 2020: a promising lead that none of the three inputs reported.** Alpaca also publishes corporate-action records. In ten small read-only requests today, among the same 20 selected symbols, 8 securities had a final merger record with payment terms (for example $54.20 a share for Twitter, and 2.3234 Exxon shares for each Pioneer share), 2 had a "removed as worthless" record, 1 was a rename, and 9 stay unresolved. Dividend records for two dead stocks began in March 2016, the start of the window requested. Eight merger terms among 20 selected symbols and two dividend histories do not establish what fraction of all mergers, dividends or spin-offs Alpaca covers. OUR-MEASUREMENT, raw answers not yet saved.
- **Gap 5, the comparison before 1993: covered for our current tests, with a stated limit.** Our copy of CRSP (the university stock-price database our older prices came from) carries the whole-market return used in the early-decades study, and Ken French's free market series (daily from 1926-07-01) is a related series to check it against. VERIFIED. Neither could be bought. The first index fund for individuals started on 1976-08-31. VERIFIED.
- **Gaps 2 and 4, monthly only: partly covered by a file we already hold.** The Gu–Kelly–Xiu file on our disk has columns for monthly dollar volume, turnover and a spread measure among its 94 measures. OUR-MEASUREMENT (header and size inspected today). Two free downloads add a per-stock estimate of the bid-ask spread (the gap between the buying and selling price) up to 2021 and, from Open Source Asset Pricing (a free academic collection), 209 company measures, most up to 2025. VERIFIED.

**What can only be bounded with the sources checked**

- Delisting outcomes before 2020, and above all before 1994 Q3, where the SEC's online filing lists begin. There the honest answer is a set of labelled scenarios (section 6).
- Daily volume. Our CRSP copy has no volume column for any year. Our Yahoo table has volume from 2000-01-03 for the 1,443 symbols it covers. Among the sources I checked, none offers daily volume before 2016 for dead stocks.
- Accounting numbers exactly as first published before 2009. I found no structured free source; A suggests extracting them from filing text, which is untested.
- A comparison a person could actually have bought before August 1976.

**Recommended order of work** (details in section 5)

1. Save a small pilot of Alpaca's corporate-action records as raw evidence, once storage terms are settled.
2. Run the decisive coverage test for 2025 to 2026; back-fill prices only if it passes.
3. Design a collector for Alpaca corporate actions and add it to the forward collection.
4. Scope how recorded payouts and exchange-specific scenarios could enter the simulator.
5. Load the held Gu–Kelly–Xiu file, then download the spread file and the Open Source Asset Pricing file.
6. Smaller steps: the bankruptcy table, the 1994 to 1998 filing lists, a consistency check of the pre-1993 comparison.

## 2. The gaps, one by one

Effort: **small** is under a day, **medium** a few days, **large** weeks. "Dead stocks?" says whether stocks that later stopped trading are in the source.

### Gap 1. What shareholders received when a stock stopped trading

Our CRSP copy has last prices but not the final payment. The sources are ranked by how much they could cover for the least work.

| Rank and source | What it holds | Years and coverage | Dead stocks? | Bulk access and limits | Terms | Known problems | Effort |
|---|---|---|---|---|---|---|---|
| 1. Alpaca corporate-action records | Cash paid per share in a cash merger, share ratio in a stock merger, "worthless removal", name changes, dividends, splits, spin-offs | Earliest cash merger found: JMEI, 2020-04-14. A request for 1990 to 2019 returned no cash mergers and no worthless removals, only 39 share-for-share mergers with fund-style symbols, the earliest dated 2001-09-25. OUR-MEASUREMENT | Among 20 selected symbols: final merger terms for 8 securities, worthless removal for 2, 1 rename, 9 unresolved | One web request per symbol list and date range, up to 1,000 rows a page. VERIFIED | Free plan exists; the right to keep copies of answers was not found. UNVERIFIED | Both sides of a deal are returned; two records can describe one transaction; symbols are reused; Alpaca's page warns records can arrive late | Small for a pilot; medium to large for a collector |
| 2. SEC filings (EDGAR, the SEC's public filing system) | The exchange's removal notice (Form 25), merger reports (8-K), merger vote documents (DEFM14A), tender-offer documents (a tender offer is a public offer to buy shareholders' stock) | Filing lists from 1994 Q3; text search from 2001; Form 25 required electronically from 2006-04-24. VERIFIED | Yes | 10 requests a second, with a declared contact. VERIFIED | Public records | Payout sits in free text. Our hand work found a checked removal notice for 88 of 141 held dead stocks, plus 15 matched by company name only | Large |
| 3. Florida–UCLA–LoPucki bankruptcy table | About 200 fields on each large public company bankruptcy, including `DistribEquity`: estimated dollars distributed to common and preferred shareholders combined, at the plan's effective date | Cases filed since 1979-10-01, current to December 2022, no longer updated. Large companies only. The field is marked "partially complete". VERIFIED | Yes | One free zip file of 2,938,544 bytes with a CSV and the definitions | Source must be named; the makers claim copyright in the selection | An empty value is not a zero; a positive amount may belong to preferred holders; the field does not prove a total loss for common stock | Small |
| 4. Daily list from FINRA (the US brokerage regulator) for off-exchange stocks | Additions, deletions, bankruptcies, dividends and splits for stocks trading off-exchange (over the counter, OTC) | 2014-11-17 to today. VERIFIED | Yes, once they move off-exchange | A web page that needs a browser. FINRA's download specification also describes daily text files by date (its example is 2014-11-17), but that route needs an account and a client certificate. VERIFIED. Open access UNVERIFIED | UNVERIFIED | No prices and no final payout | Medium |
| 5. Alpha Vantage listing status | A dated list of delisted US stocks and funds | Any date after 2010-01-01. VERIFIED | Names and dates only | One request per date; 25 requests a day free; needs a free key. VERIFIED | Not read | Gives the date, not the payment | Small |

Not useful or not checked: the Federal Register (rules only), the Nasdaq daily list (not checked), Wikipedia lists (not checked), old off-exchange price archives (I found no free one among the sources checked), and stock-level files from the delisting papers (I found none posted; Richard Price's page offers code only, VERIFIED).

**How to read the Alpaca counts.** The counts describe the final outcome of particular securities, not symbol hits.

- The 8 with final merger terms: ATVI $95, CERN $95, NLSN $28, TWTR $54.20 (effective 2022-10-28), TIF $131.50; and per acquired share PXD 2.3234 XOM, ETFC 1.0432 MS, XLNX 1.7234 AMD.
- The 2 worthless removals: SIVBQ on 2024-11-08 and SAVEQ on 2025-03-18, after renames from SIVB and SAVE.
- The rename: CTL to LUMN on 2020-09-18.
- The 9 unresolved, with no matched final outcome: AET, MON, CELG, RTN, VIAB, DPS, FRC, SBNY, BBBY. BBBY did return rows, but for a different security: the symbol was taken over by a renamed company in 2025.
- Alpaca returns both sides of a deal. PXD appears as the buyer of PE in 2021 and as the acquired company in 2024. It can also hold two records for one transaction, as it does for TBHC into BBBY in 2026.
- So counting symbol hits or adding up rows can credit the wrong shareholder or pay twice. A collector must keep the security identifier (the CUSIP, a code that stays with the security when a ticker is reused), the role in the deal, the effective date and the payment terms.

- **One check.** For the 17 held dead stocks of 2020 to 2024 with a checked removal notice, request Alpaca's merger record and match it by security identifier and date. Compare the terms with the filing.
- **What we would do with it.** Where a recorded payout is matched to the right security, use it in every scenario. Only the unknown cases should vary between scenarios (section 6).

### Gap 2. Trading volume and real trading costs before 2000 and for dead stocks

Our CRSP copy has no volume, no daily high or low, and no quotes for any year, so we cannot build these measures from it.

| Rank and source | What it holds | Years and coverage | Dead stocks? | Bulk access and limits | Terms | Known problems | Effort |
|---|---|---|---|---|---|---|---|
| 1. Gu–Kelly–Xiu file, already on our disk | Monthly columns `dolvol` (dollar volume), `turn` (turnover), `std_dolvol`, `std_turn`, `zerotrade`, `ill` (price move per dollar traded) and `baspread` (a spread measure) | One CSV of 3,836,202,174 bytes with 97 columns: two keys, an industry code and 94 measures (inspected today). The earlier audit counted 4,117,300 stock-months for 1957 to 2021 and 25,236 of its 32,793 stock numbers in our CRSP copy; not recounted | Yes, by the audit's overlap count | Held | The author posts it freely on his university page (VERIFIED); no licence text found | Monthly, not daily; values already delayed; units, scaling and the month each `dolvol` value refers to must be validated first | Medium (load) |
| 2. Ardia–Guidotti–Kroencke spread file | A monthly estimate of the bid-ask spread for each stock | "Each stock-month in CRSP up to December 2021"; first year not stated. VERIFIED | Yes, as CRSP | One 575 MB CSV (plain table file) on Harvard Dataverse | CC BY 4.0, a licence that allows copies with credit. VERIFIED | Stock number is scrambled (with MD5, a standard one-way scrambling of text), which we can reproduce; negative estimates are flagged; missing values in the main column are filled in by a matching procedure | Small |
| 3. Open Source Asset Pricing trading measures | Monthly `BidAskSpread`, `Illiquidity`, `DolVol`, `ShareVol`, `VolMkt`, `VolSD`, `std_turn`, `zerotrade1M/6M/12M` | Most run to December 2025; first year per measure not checked. VERIFIED | Yes, as CRSP | One 1.9 GB file, no account | CC BY 4.0. VERIFIED | The measure built from real quotes (`BidAskTAQ`) is left out of the separate comparison-signals file | Small |
| 4. Alpaca consolidated bars | Daily volume, trade count and average traded price | 2016 to today by Alpaca's page. VERIFIED | Bars for 20 selected symbols on two dates. OUR-MEASUREMENT | 200 requests a minute. VERIFIED | As gap 3 | Coverage of dead stocks at scale untested | Part of gap 3 |

- **One check.** For 20 large stocks in 2020, rank them by `dolvol` from the held file and by Alpaca's summed daily dollar volume for the same months. This also settles which month each `dolvol` value describes.
- **What we would do with it.** A "could it have traded" screen and a per-stock cost reading, beside the flat 0.5% cost guess used for the early decades. A cost study must first say whether it charges the full spread or half of it per trade, how negative and filled-in estimates are treated, and which earlier month is known on the trade date. A spread estimate alone does not measure all trading costs.

### Gap 3. Daily prices for 2025 to today, including stocks that died

| Rank and source | What it holds | Years and coverage | Dead stocks? | Bulk access and limits | Terms | Known problems | Effort |
|---|---|---|---|---|---|---|---|
| 1. Alpaca consolidated daily bars | Open, high, low, close, volume | Since 2016 (VERIFIED). One listing day: 6,974 of 7,440 returned, 466 missing (OUR-MEASUREMENT) | Bars for 20 of 20 selected symbols on 2017-06-01 and 2022-06-01; the default single-exchange feed (IEX) gave 10 of 20. No 2025 or 2026 death tested | 200 requests a minute; the request must end at least 15 minutes ago. VERIFIED | Free plan; copy rules not found. UNVERIFIED | Off-exchange trading after delisting is not in the free plan (VERIFIED); one Alpaca page says IEX is the only free feed, which our measurement contradicts | Medium for fetching alone |
| 2. Massive (formerly Polygon) free plan | Daily bars; a grouped daily answer (every US stock for one date in one request); a ticker list with a delisted date | 2 years of history on the free plan. VERIFIED | Unresolved: not measured, and Massive's pages do not settle it | 5 requests a minute. VERIFIED | Personal research and local storage allowed within the licence; data must be deleted promptly, within 30 days, when the licence to it ends. VERIFIED | Needs a new account; prices are split-adjusted unless asked otherwise | Small |
| 3. Tiingo free plan | Daily prices, raw and adjusted | Not checked | Not stated on its pages | 500 symbols a month, 50 requests an hour, 1,000 a day. VERIFIED | "Internal use only". VERIFIED | Far too small for about 7,000 symbols | Not worth it |
| 4. Alpha Vantage free plan | Daily prices | Free requests return only the latest 100 days; full history is paid. VERIFIED | Not relevant | 25 requests a day. VERIFIED | Not read | Cannot back-fill | Not usable |
| 5. Stooq | Daily prices | The Stooq files we examined contain survivors only. OUR-MEASUREMENT | Not in the examined files | One scripted request was refused today | Not read | Not tested further | Not pursued |
| 6. Yahoo | Daily prices | 0 of the 20 selected symbols; an empty answer can also be a failed request. OUR-MEASUREMENT | Not in this sample | Already in use for survivors | Unchanged | The frozen copy's closes for 2026-11-04 match for only 133 of 623 | Already held |

- **One check, the decisive one.** Build a dated list of 2025 to 2026 listings and exits from sources other than Alpaca's prices: our end-2024 stock list, SEC removal notices, and, if the owner approves the accounts, Alpha Vantage's dated listing status or Massive's ticker list. Then measure, security by security, how many have Alpaca prices through their last trading day.
- **What we would do with it.** If the test passes, back-fill 2025-01-02 to today. Check the [window-use ledger](window-use-ledger.md) before calling that stretch unseen: it records the survivor data for January 2025 to 2026-11-05 as partly used by earlier studies and paper reviews, while the dead-stock runs ended on 2024-12-31.

### Gap 4. Company measures dated to when they became public

| Rank and source | What it holds | Years and coverage | Dead stocks? | Bulk access and limits | Terms | Known problems | Effort |
|---|---|---|---|---|---|---|---|
| 1. Gu–Kelly–Xiu file, held | 94 monthly company and price measures with publication delays already applied | 1957 to 2021 by the earlier audit | Yes, by the audit's overlap count | Held | As gap 2 | Probably built from later-corrected accounts, not first prints (my caution, not checked); ends 2021 | Medium |
| 2. Open Source Asset Pricing | 209 monthly measures per stock, keyed by CRSP stock number | Most to December 2025. VERIFIED | Yes, as CRSP | One 1.9 GB file, no account | CC BY 4.0. VERIFIED | 26 of 212 measures changed in the October 2026 release; three of the 212 (price, size, one-month reversal) are left out | Small |
| 3. SEC financial statement data sets | Numbers from the main statements as filed, with a `filed` date and an `accepted` date and time | 2009 Q1 to 2026 Q3; a fuller set runs to October 2026. VERIFIED | Yes | Quarterly zip files; a nightly bulk file of all company facts. VERIFIED | Public records | As filed, so errors are not corrected; the SEC warns that extraction may itself have introduced errors (VERIFIED); small-company start dates UNVERIFIED | Medium |
| 4. Yahoo shares outstanding | Share count, as observed | Forward only; 19 of 20 sampled stocks. OUR-MEASUREMENT | No | In the weekly job | Unchanged | Not history | Running |

- **One check.** Our `sec.index_entries` table stores the filing date as a date only, so it cannot confirm a time of day. For one company's 10-K (annual report), compare the SEC file's `accepted` value with the acceptance time in the header of the original filing, and the first-reported revenue with the filing text.
- **What we would do with it.** Use the acceptance time as the first moment a number may be used, and trade the next day. Following C, keep each filing's identifier, keep later corrections out until their own acceptance time, and separate single-quarter figures from year-to-date ones. Before 2009 the structured free sources I checked are the two academic files. Loading them makes columns available; it does not establish when each value was first knowable.

### Gap 5. A comparison index before 1993

| Rank and source | What it holds | Years and coverage | Could a person have bought it? | Access | Known problems | Effort |
|---|---|---|---|---|---|---|
| 1. CRSP whole-market return, held (`vwretd`) | Daily return of all stocks weighted by company size, dividends included | 1968 to 2024 | No | Held; used in the early-decades study | No costs or fees | Done |
| 2. Ken French market series | Return of all US common stocks on the NYSE, AMEX and Nasdaq weighted by size, less the Treasury bill rate, with the bill rate published beside it | Daily 1926-07-01 to 2026-09-30. VERIFIED | No | Free files, already downloaded | Revised when CRSP corrects data; no licence text on the page | Small |
| 3. Vanguard 500 Index Fund | The first index fund for individuals, launched 1976-08-31 as First Index Investment Trust. VERIFIED | 1976-08-31 on | Yes | A free daily price history was not found. UNVERIFIED | S&P 500, not the whole market | Not started |
| 4. Vanguard Extended Market Index Fund, Investor Shares | An index fund that began on 1987-12-21. VERIFIED | 1987-12-21 on | Yes | Price history not checked | What it held then was not checked | Not started |
| 5. Shiller monthly series | S&P composite price, dividends, earnings | Monthly from January 1871. VERIFIED | No | Free spreadsheet, already downloaded | Prices are monthly averages of daily closes, so monthly returns are smoothed. VERIFIED | Small |

- **One check.** Add French's Treasury bill return to his published market excess return each day, compound over one month, and compare with our `vwretd` compounded over identical dates. Both series draw on CRSP with different inclusion rules, so agreement is a consistency check with a related series. It is not independent proof of a result a person could have bought.
- **What we would do with it.** Keep the comparison the owner agreed on 2026-11-27. The held SPY table is the actual fund comparison from 1993. Index funds existed from August 1976 (S&P 500), with the Extended Market fund from December 1987 and Vanguard's whole-market fund from 1992-04-27 (VERIFIED).

### Gap 6. Dividends and corporate actions for dead stocks

| Rank and source | What it holds | Years and coverage | Dead stocks? | Access and limits | Known problems | Effort |
|---|---|---|---|---|---|---|
| 1. CRSP returns, held | Daily returns that include dividends for the dates covered | 1968 to 2024 | Yes | Held | Not confirmed stock by stock; no event history, share exchanges or final payouts | Done |
| 2. Alpaca corporate-action records | Cash and stock dividends, splits, spin-offs, mergers, with dates and rates | Dividends from 2016-03-28 (ATVI) and 2016-03-29 (PXD) in a request that began at 2016-01-01; earlier dates not tested. OUR-MEASUREMENT | Yes for those two | As gap 1 | Completeness unknown; dividend rows before 2020 carry no security identifier | Medium |
| 3. FINRA daily list | Dividends and splits for off-exchange stocks | 2014-11-17 on. VERIFIED | After delisting only | As gap 1 | Off-exchange only | Medium |
| 4. SEC filings | Spin-off and dividend announcements in text | 2001 on by search | Yes | As gap 1 | Free text | Large |

- **One check.** Take Activision's 2022 dividend in Alpaca's records ($0.47, seen today) and compare it with the gap between the raw and the dividend-adjusted price change on the ex-date (the first day a buyer no longer gets the dividend).
- **What we would do with it.** The forward collection stores raw prices, so it needs these records to turn prices into full returns. Before 2025, the CRSP returns include dividends for the dates they cover, but they do not reconstruct event histories, share exchanges or final payouts.

## 3. Where the three inputs disagreed, and how each point was settled

| Point | A | B | C | Settled by | Result |
|---|---|---|---|---|---|
| Do Alpaca's free bars cover dead tickers? | Not verified | Not covered | Not verified | Our measurement, limited | Bars came back for 20 of 20 selected symbols on two dates with the consolidated feed, 10 of 20 with the default feed. Not a test of 2025 or 2026 deaths |
| How should Alpaca be tested? | Test one 2025 delisting | Not covered | List recent exits independently first, then test | Adopted from C | The decisive test in gap 3 (plan step 2) |
| Does Massive's free plan return delisted tickers? | Not verified, "test it" | "Likely unpublished" | "No", from a third-party note | Primary page read | Unresolved. The free plan includes the ticker list with a delisted flag and 2 years of bars; nothing says dead tickers are excluded; not measured |
| Massive free limits and card | 5 a minute, 2 years, no card | 5 a second, 500,000 a month, card needed | 5 a minute, 2 years | Primary page | 5 requests a minute and 2 years. B is wrong. Card need not checked |
| Is the Open Source Asset Pricing stock-level file free? | Needs a university data account | Free | Free | Primary page | Free, no account, for 209 of 212 measures. A is wrong |
| Alpha Vantage free limits | 25 a day | 5 a minute, 500 a day | 25 a day | Primary page | 25 a day. B is out of date |
| Alpha Vantage prices for dead tickers | Disputed | Full history until last trade | Depth unknown | Primary page | Free requests return only the latest 100 days, so it cannot back-fill either way |
| Stooq | Closed to scripts; dead tickers unknown | Bulk files, dead tickers included, prices unadjusted | Survivors only | Our measurement, limited | Our inventory contradicts both of B's statements for the copy we examined: survivors only, and prices already adjusted. One scripted request was refused today |
| Gu–Kelly–Xiu file | Not verified, probably restricted | "Not released" | Not verified | Our measurement and primary page | We hold it; the author's page links it. B is wrong |
| When did online SEC filing start? | 1993 phase-in, complete by 1996-05-06 | Q3 1994 | About 1994 | Two primary sources | These answer different questions. Filing lists run from 1994 Q3. Electronic filing became required of all remaining domestic companies on 1996-05-06 |
| Source for the Form 25 date | The correct rule | A release number I could not verify | Right date, but linked to a document its own source list titles differently | Primary document | 2006-04-24, in SEC Release 34-52029 |
| Accounts before 2009 | Extract them from filing text, 1993 to 2008 | No free data | Use the academic files | Not tested | Left open; A's route is large and untested |
| Handling the SEC statement files | Use the acceptance time; first-reported values | Use fiscal period fields | Keep filing identifiers and corrections; separate quarterly from year-to-date | Adopted from A and C | Written into gap 4 and plan step 5 |
| When did the SEC notes files become monthly? | November 2020 | Not covered | October 2025 | Primary page | November 2020. C is wrong |
| How Beaver, McNichols and Price fill missing delisting returns | Average of similar delistings | A flat −30% | "Standardised −30% and −55%" | Co-author's page and a later paper | The average of similar delistings, not one fixed value. B and C are wrong |
| "Lys & Druck" and "Johnson & Zhao" | Could not find | Calls both hypothetical | Cites "Johnson and Zhao (2007)" without a reference | Not verifiable | Dropped; nothing from them is used |
| "−100% for bankruptcies and −30% for acquisitions" | Not claimed | Claimed | Not claimed | Shumway's paper | Not supported: mergers averaged about +2% |
| Is the SEC company-facts service being withdrawn? | No | "Being phased out" | No | Primary page | Described as current and rebuilt nightly. B is unsupported |
| Does Tiingo keep dead tickers? | "Reported yes" | Yes | Partly | Primary page | Not stated on Tiingo's pages; limits verified. Left open, not needed |
| First source to try for 2025 to today | Massive | Alpha Vantage plus Tiingo | Alpaca, unverified | Our measurement, limited | Alpaca is the candidate to test first |

## 4. What the free sources checked here do not cover

| Gap that stays open | Best partial substitute |
|---|---|
| What holders received, 1969 to mid-1994 | Labelled scenarios by exchange (section 6); the bankruptcy table to pick large failures from 1979 for a closer look |
| What holders received, 1994 Q3 to 2019 | Hand work on SEC filings, as already done for 141 stocks; scenarios for the rest |
| Daily volume before 2016 for dead stocks, and before 2000 for the stocks in our tables | Monthly dollar volume and turnover in the held file, once validated |
| Real buy and sell quotes before 2016 | Monthly spread estimates; estimates are not measurements |
| Accounting numbers as first published, before 2009 | The two academic files with standard delays, stated as a limit; filing-text extraction is untested |
| A buyable comparison before 1976-08-31 | The whole-market return; an assumed yearly cost can be shown as a labelled extra reading |
| Off-exchange prices after a stock leaves its exchange | I found no free source; FINRA's list says whether it kept trading, not at what price |

## 5. Action plan

Rules for every step:

- Bulk or heavy work is scheduled for the overnight slot, one job at a time, through the capped wrapper `scripts/run_capped.sh`.
- The owner confirms the backup status before any load into the live database.
- Nothing is merged or pushed until the owner says so.
- Earlier results are kept as they are. Any authorised comparison is written as new evidence.

**1. Save a pilot of Alpaca corporate-action records.**
- Owner decision: yes, on where raw answers may be kept. Alpaca's right to keep and share its answers is unresolved, so settle that before putting them in a tracked folder.
- Effort: small for the requests and a first count. Matching up to 141 past holdings to filings and security identifiers is a separate task.
- Touches: a new study folder under `research/stock-signals/`; nothing in the database.
- Changes: turns today's unsaved reading into evidence. No result changes.

**2. Run the decisive coverage test for 2025 to 2026, then back-fill prices if it passes.**
- Owner decision: yes before any bulk write; confirm backup first.
- Effort: medium for fetching prices only. A reliable dated list of listings and exits, matching of securities, an audit of missing prices and joining to our tables are extra work. A historical listing cross-check (step 10) belongs before any conclusion on completeness.
- Touches: a new price table beside `market.daily_bars`, not the `forward` tables, which hold forward observations only.
- Changes: could open a stretch after 2024-12-31 for the dead-stock rule. Check the window-use ledger before calling it unseen. No past result changes.

**3. Design a collector for Alpaca corporate actions and add it to the forward collection.**
- Owner decision: yes (schema change).
- Effort: medium, and more if done properly. It must handle late and revised records, both sides of a merger, two records for one event, shares received in the buyer, and missing payouts, and it must keep when each record was first observed.
- Touches: `sql/forward_schema.sql`, `scripts/forward_collect.py`, one new table.
- Changes: lets forward results use full returns and recorded payouts.

**4. Scope how recorded payouts and exchange-specific scenarios could enter the simulator.**
- Owner decision: yes before any registered rerun.
- Effort: not small. The simulator takes one loss fraction between 0 and 1 for every ended stock (`src/ggTrader/lab/wfo/run.py`, documented at line 557, checked at line 568). A payout above the last price cannot be expressed that way, and a share exchange needs a valuation and changes what the account holds.
- Touches: the loss handling in that file and the combined-price loader; CRSP's `exchcd` column.
- Changes: none to existing results. An authorised comparison on seen windows would be a re-score, written as new evidence.

**5. Load the held Gu–Kelly–Xiu file.**
- Owner decision: yes; it waits on the existing backup gate and owner approval.
- Effort: medium.
- Touches: a new table under the import schemas; `docs/kaggle_import_runbook.md`.
- Changes: makes the columns available. It does not establish when a value was first knowable. Validate the units and reference month of `dolvol` before using it.

**6. Download the spread file (575 MB) and the Open Source Asset Pricing file (1.9 GB).**
- Owner decision: no for the download; yes before loading.
- Effort: small for downloads and checksums. A cost study is separate and must specify the points listed under gap 2.
- Touches: `/media/thesix/ggTrader-data/`; later an import.
- Changes: none yet. Later, a per-stock cost reading beside the flat 0.5% guess.

**7. Download the bankruptcy table and list candidate matches to our dead stocks.**
- Owner decision: no.
- Effort: small for the download and candidate matches. What shareholders lost needs evidence by share class from the actual plan.
- Touches: raw-data folder; a study note.
- Changes: selects cases to check. It does not set any loss.

**8. Download the 18 quarterly SEC filing lists for 1994 Q3 to 1998 Q4.**
- Owner decision: no for the download; yes at load.
- Effort: small. Extending death labels with them needs a separate review of the documents.
- Touches: raw-data folder; later the `sec` tables.
- Changes: none by itself.

**9. Check `vwretd` against French's series for one overlapping month.**
- Owner decision: no.
- Effort: small, using the total-return calculation in gap 5.
- Touches: a study note.
- Changes: none expected; a consistency check only.

**10. Optional free accounts: Alpha Vantage and Massive.**
- Owner decision: yes. First confirm that access is free, needs no card, and has acceptable terms.
- Effort: small once approved.
- Touches: nothing until approved.
- Changes: a second dated list of exits for the test in step 2.

The merger-document search in old SEC filings is item 7 of the [research agenda](next-research-agenda-2026-11-26.md) and stays conditional; this plan does not restart it.

## 6. Labelled scenarios for missing delisting returns

A delisting return is the last gain or loss a holder takes between the final exchange price and what they finally receive. The published values are averages over many stocks. They are scenarios, not measurements of our stocks.

| Published value | Source and where in it | Status |
|---|---|---|
| NYSE and AMEX stocks removed for poor performance since 1962: of 1,029, CRSP had a return for 120 (average −41.6%). New off-exchange prices gave 577 more, averaging −23.0%. A further 84 became worthless (−100%). Those 661 new observations average −32.7% | Shumway (1997), Table V, lines 1 to 4 | VERIFIED |
| Combined: 734 stocks, 71.3% of the 1,029; average −29.9%, median −31.3%, spread of single outcomes (standard deviation) 48.9 points, from −100% to +315.9% | Shumway (1997), Table V, line 5 | VERIFIED |
| Test with −30% in place of missing performance delisting returns; an upper limit on the damage assumes −100% for every performance delisting | Shumway (1997), conclusion | VERIFIED |
| NYSE and AMEX, 1962 to 1993, by kind: mergers 2,171 stocks, average +1.94%; a group the table labels "Exchange" (codes 300 to 390) 332, −0.74%; liquidations 134, +1.00%; a second exchange-related group (codes 501 to 519) 84, −2.09%; performance 1,029, of which only 11.7% had a return | Shumway (1997), Table I, panel A | VERIFIED |
| Nasdaq by kind: mergers 2,020, +2.31%; the "Exchange" group 327, +2.29%; liquidations 137, −11.10%; the second exchange-related group 1,388, +1.36%; performance 3,750, none with a return | Shumway (1997), Table I, panel B | VERIFIED |
| −55% as the correction for missing performance-related delisting returns on Nasdaq | Shumway and Warther (1999), abstract only | VERIFIED for the abstract; sample sizes and spread UNVERIFIED |
| Replace each missing value with the average of similar delistings, not one fixed number | Beaver, McNichols and Price (2007), as described on co-author Richard Price's page | Method VERIFIED there; the paper's table of values UNVERIFIED |
| Use the average for the same delisting type and exchange over the previous 60 months; the change "has little impact" on their results | Hou, Xue and Zhang, "Replicating Anomalies", NBER version, text and appendix B | VERIFIED |
| CRSP's new file format does not set missing delisting returns to −30% | "Rewriting CRSP's History", paper on the JFQA site | VERIFIED as a statement in the paper |

**How uncertain is −30%?** A simple standard error (the likely wobble of an average) from 48.9 points across 734 stocks is 1.805 points. That is my arithmetic, not a published figure. It describes variation inside the recovered sample. It says nothing about the 28.7% of performance removals that were never recovered, and single outcomes ranged from a total loss to a large gain.

**Scenarios.** Our tests use one loss fraction for every ended stock: 0.0 (holder gets the last price), 0.5 or 1.0 (holder gets nothing). A verified payout should be used the same way in every scenario; only the unknown cases vary.

1. **Kind scenario:** 0.0 for every unknown exit.
2. **Performance-removal scenario:** 0.30 for unknown NYSE and AMEX exits and 0.55 for unknown Nasdaq exits. Applying these to every unclassified exit is an extra assumption: the published values describe removals for poor performance, not all exits.
3. **Scenario using three historical categories:** weighting mergers, liquidations and performance removals by Shumway's counts, with his category averages for the first two and −30% or −55% for the third, gives −7.956% for NYSE and AMEX and −34.384% for Nasdaq. Including the two exchange-related groups at their reported averages gives −7.19% and −26.30%. This is my arithmetic, not a published value. The counts and category averages are from Shumway (1997); the −55% is Shumway and Warther's (1999) correction. It assumes the mix of exits in data that end in 1993.
4. **Harsh scenario:** 1.0 for every unknown exit.

On that arithmetic, 0.5 for every unknown exit is harsher than either three-category scenario. That is a scenario comparison, not a finding about our stocks.

## 7. Glossary

- **Consolidated feed (SIP):** the official combined record of trades from every US exchange. **IEX** is one small exchange; Alpaca's default free feed uses it alone.
- **CRSP:** the university database of US stock prices from which our copy came. **CRSP stock number (permno):** its permanent number for each stock, which survives ticker changes.
- **CUSIP:** a code for one security that stays with it when a ticker is reused.
- **Dead stock:** a stock that stopped trading. **Survivor:** one still trading. **Exit:** the end of a stock's trading history, whatever the reason.
- **Delisting return:** the last gain or loss between the final exchange price and what the holder received.
- **EDGAR:** the SEC's public system of company filings. **Form 25:** the notice removing a stock from an exchange. **8-K:** a company's report of an important event. **DEFM14A:** the document sent to shareholders before a merger vote.
- **XBRL:** the tagging format that makes filed accounts machine-readable, in the SEC's files from 2009.
- **Point-in-time:** stamped with the date the number became public, so a test cannot use it early.
- **Bid-ask spread:** the gap between the price to buy and the price to sell. A **spread estimate** infers that gap from daily prices instead of observing quotes.
- **Dollar volume:** shares traded times price. **Turnover:** shares traded as a share of all shares.
- **Corporate action:** a company event that changes what a share is worth or what the holder owns: dividend, split, spin-off, merger.
- **Over the counter (OTC):** trading away from the exchanges, where many stocks go after delisting.
- **Whole-market return (value-weighted):** the return of all stocks, each counted by company size.
- **CC BY 4.0:** a licence that allows use and copies as long as the source is credited.

## 8. How this was checked, and its limits

- Pages were read on 2026-11-28. The SEC's site refuses scripted reads without a contact name, so its pages were read through the session's web reader, and two SEC documents from saved copies.
- The Alpaca corporate-action reading is ten read-only requests through the project's existing Alpaca connection: seven in the first pass and three for this revision. The first version of this report said five; that count was wrong. The answers were read but not saved to a file.
- The 20 symbols were not built as a clean list of deaths. Their identities and dates were not independently checked.
- An independent reviewer (Astra) checked the first version at the sources. This version applies its corrections, each re-checked by me at the source. One differs from the reviewer's note: FINRA's daily text files need an account and a certificate by the specification I read, so I did not describe them as openly downloadable. The revised version has not been reviewed again.
