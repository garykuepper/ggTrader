# B2 country ETF event inputs

**Status** Input check complete on 2026-12-11 Pacific time. Neither entry rule has enough verified
inputs for a strategy test. Both remain unregistered.

## Input dates

The machine-readable lines describe the input inventory. The two dates are the first and last
statement dates in the held workbook. The market-data sample covers 2022-03-16 through 2023-03-22,
inclusive. The leverage value is the project's usual cap on exposure relative to capital and was
unused here.

- eval_start: 1994-02-04
- eval_end: 2026-10-28
- max_leverage: 1.0
- benchmark: SPY, a fund that tracks the S&P 500, observed in the same sample windows
- costs: 0 trades in this input check. Trading costs and taxes are unmeasured.
- family_size: 2

## Statement clocks and the interest-rate surprise

The San Francisco Fed workbook has 280 dated statement rows and 280 values for MP1, the
unexpected change in the interest-rate target inferred from interest-rate futures. The workbook
uses prices from 10 minutes before to 20 minutes after the announcement. The final MP1 value
therefore uses information from after the release and cannot be used to enter immediately.
The first time the completed value was published for each historical event remains unknown.
[San Francisco Fed workbook and method][usmpd].

The Federal Reserve Board's dated releases confirmed 94 clocks, including all five audited
earlier. The confirmed dates run from 2008-10-08 through 2026-10-28. For 155 dates the dated page
had no explicit release time. For 30 older dates the Board's annual index supplied no dated
statement link. The remaining row, 2019-10-04, describes a conference call. The Board's minutes
say the public announcement was expected on 2019-10-11. The 186 unresolved dates remain in the
table with no verified clock and `coverage_ok` set to false. The checks retain the Board's title,
date, release label and response fingerprint for each retrieved statement. The workbook's
statement sheet includes other policy communications, such as announcements of temporary
liquidity arrangements. [Board calendar][board-calendar], [historical materials][board-history],
[October 2019 minutes][minutes], [clock checks](_event_calendar.json).

## Country funds and prices around the statements

The sample was fixed before inspecting the responses. It uses EWG for Germany, EWJ for Japan and
EWU for the United Kingdom. These are long-running, actively traded U.S.-listed funds that hold
stocks in one country each. The regular sessions in those countries are generally closed at a
14:00 Eastern statement. The probe also requests SPY, the intended U.S. comparison. Five dates
came from the earlier clock audit. All five clocks were rechecked against the Board releases.
[Issuer fund list][funds], [earlier clock audit](../../audits/data-source-verification/_phase5_retry_crosschecks.json).

A bar is a one-minute summary of executed trades. A two-sided quote gives a positive displayed
buy and sell price and size, with the sell price at least the buy price. For each sampled fund
and date, the coverage check requires all 32 trade bars starting one minute before the statement
and ending 31 minutes after it. It also requires at least one valid two-sided quote in each
ten-second probe starting one minute before the statement, at the statement, 15 minutes after it
and 30 minutes after it. Alpaca's SIP feed combines data across U.S. exchanges. All 25 requests
succeeded. One quote response had a next page. Its first page already contained valid quotes for
all four symbols, so the count in that probe is a lower bound. [Alpaca market-data terms][alpaca],
[request evidence](_event_calendar.json).

| Fund | One-minute bars | Windows passing the bar and quote checks |
| --- | ---: | ---: |
| EWG | 160 of 160 | 5 of 5 |
| EWJ | 160 of 160 | 5 of 5 |
| EWU | 158 of 160 | 4 of 5 |
| SPY | 160 of 160 | 5 of 5 |

EWU lacks the 14:05 and 14:06 Eastern bars on 2022-11-02. Four dates pass for all three country
funds and SPY. The 14 passing country-fund windows span five announcements, so a date with
several funds still represents one policy event. The full table contains 840 date-and-fund rows
and records incomplete or unsampled windows as false. The checks establish historical coverage
around the statements only. [Event table](_event_table.csv).

Alpaca labels each minute bar with the start of the minute. The bar cannot be complete before
the minute ends. The provider can revise a bar after a late trade. The free historical SIP
endpoint excludes the most recent 15 minutes. Every sampled bar has its minute end and the time
this check retrieved its historical response. Original availability is blank for all 638 bars
because the historical responses carry no release or revision log. The quote snapshots also
carry event timestamps without a record of when a trader received them. [Bar timing FAQ][bar-faq],
[late trades and bar updates][bar-updates], [bar timing evidence](_sampled_bar_availability.csv).

## Entry decisions

- **Immediate entry on the policy surprise.** Zero usable events with the workbook's MP1 as a
  release-time signal. Its 20-minute look into the future rules out that entry even on dates with
  complete fund coverage.
- **Entry after the first 15–30 minutes of the ETF reaction, held to its home market's next
  opening.** Five announcements have some same-window coverage, and four cover the whole fixed
  sample with SPY. Zero have a verified end-to-end window through the home market's opening,
  including an executable U.S. exit and a SPY quote on the same clock. This sample cannot
  establish whether the ETF continued moving after entry or support a return comparison.

Neither proposed test is registered. There are no scored dates, fills, strategy returns, costs,
taxes or SPY returns. The input window and symbol list were kept fixed.

[usmpd]: https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/
[board-calendar]: https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
[board-history]: https://www.federalreserve.gov/monetarypolicy/fomc_historical_year.htm
[minutes]: https://www.federalreserve.gov/monetarypolicy/fomcminutes20191030.htm
[funds]: https://www.ishares.com/us/products/etf-investments
[alpaca]: https://docs.alpaca.markets/us/docs/about-market-data-api
[bar-faq]: https://docs.alpaca.markets/us/docs/market-data-faq
[bar-updates]: https://docs.alpaca.markets/us/docs/real-time-stock-pricing-data
