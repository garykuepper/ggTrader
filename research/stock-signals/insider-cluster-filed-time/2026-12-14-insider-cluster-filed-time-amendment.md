# Insider stock price check with standard yfinance

**Classification** Internal quantitative research

**Date** 2026-12-14 UTC

**Audience** ggTrader research and project owner

## 1. Capture result

The owner requested the standard yfinance client after the earlier request
stopped during anonymous setup. The new capture used yfinance 1.8.0 with its
default `curl_cffi` HTTP client. Yahoo supplied prices for 85 of 92 planned
tickers and returned no HTTP 429 responses. The capture stopped when
`query2.finance.yahoo.com` returned HTTP 400 on WBD at 17:48:46 UTC.
AES returned a response that yfinance classified as missing prices. Five
other tickers were unattempted. The lead verified the fingerprints of all
171 retained files. [Raw capture summary](_standard_yahoo_input_check.json),
[earlier rate-limit record](2026-12-14-insider-cluster-filed-time.md).

## 2. Registered input check

The requested stock history spans 2014-12-01 through 2025-06-30. The check
matched the opening and closing dates for the 146 possible entries in the
registered 2015-01-02 through 2024-12-31 comparison. The registered threshold
is 120 entries with verified as-traded prices, meaning prices in the share
units investors traded on those dates.
[Registered brief](2026-12-12-insider-cluster-filed-time-brief.md).

| Check | Possible entries |
|---|---:|
| Yahoo had a positive opening price and exit closing price on the required dates | 134 |
| Combined release 1 supplied linked CRSP closes at both dates | 105 |
| Yahoo and CRSP closes were available at both dates | 96 |
| Both closing-price checks matched within 1% and the Yahoo open was present | 82 |
| Both closes could be compared, with at least one difference over 1% | 14 |

The comparison used the Yahoo closes as supplied and the raw linked CRSP
closes from the retained release. It excluded midpoint quotes and used
`abs(Yahoo close / CRSP close - 1) <= 0.01` at entry and exit. The 82
matches are closing-price checks with an opening price present. The share
units around splits and cash distribution accounting still need verification
for trading use. [Entry-level evidence](_standard_yahoo_input_check.json).

## 3. Scoring status

The check fell short of the verified-price threshold and produced no score
against SPY. The approved 2015-01-02 through 2024-12-31 re-score remains
unused. The lead performed the capture, fingerprint checks and read-only
comparison and self-reviewed this report. The focused suite passed 47 tests.
Ruff, formatting and the study check also passed.
