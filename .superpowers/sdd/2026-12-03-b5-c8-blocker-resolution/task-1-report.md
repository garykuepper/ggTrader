# Task 1 historical source audit

The [feasibility audit](../../../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#historical-source-audit-for-the-blocker-resolution-plan-2026-12-03-eastern) records the three blocked data gates, two spent B5 diagnostic windows, A23 real-SSO window and the conditional forward-only warm-up schedule. The audit is self-reviewed. No files were ingested into capture, no live collection or backtest ran, and no broker, database or production state was accessed. No purchase was made.

## Reproduction and checks

The scripts and downloaded responses used below were kept in scratch storage, not committed. The recorded URLs, hashes and parsing details support an independent repeat, but do not guarantee byte-identical downloads or exact scripted reproduction after scratch cleanup.

- Public requests were issued from the scratch directory `/tmp/b5-task1` using `python3 probe.py` and `python3 followup.py`. The worktree remained free of downloaded provider data. The request table below lists every URL, status, UTC retrieval time and body SHA-256. Scratch response filenames are the probe names. A body hash on an error response identifies the error response. Timeout rows have no body. To repeat a request, run `curl --location --max-time 18 --user-agent 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36' -H 'Accept: application/json,text/html,*/*' -D headers.txt -o response URL`, then `sha256sum response`. Current files may have changed.
- Ran `sha256sum data/external/a23_inputs/{SPY,SSO,BIL,DTB3}.csv` to match the project manifest. Parsed XLSX sheet 1 with `zipfile` and `xml.etree.ElementTree` in `/tmp/b5-task1/measure.py`: strings resolve from `xl/sharedStrings.xml`, State Street ticker/date/payment/amount are B/D/F/G and the ProShares 2025 ICI entries use C/G/I/J. Used inclusive ex-date bounds and counted nonempty payable dates. Parsed each vendor page's visible HTML rows and joined by ex-date, comparing payable date and decimal amount with tolerance $0.000005. The exact CUSIPs on the issuer files are SPY 78462F103, SSO 74347R107 and current BIL 78468R663. Compared current workbooks and existing historical evidence without asserting the vendor received independent upstream feeds.
- Ran `pdftotext -f 42 -l 42 -layout /tmp/b5-task1/sun /tmp/b5-task1/sun-page42.txt` and inspected BIL in the NYSE table. Used `sed -n '33,72p' /tmp/b5-task1/h15old` to verify the date, time and daily Treasury bill row. The May 1 ALFRED observation was separately visible via the web reader, so the body has no local hash. Its contemporaneous schedule and exact historical timestamp have different evidentiary weight.
- The local library returned a Georgia Tech course exercise using adjusted closes and an investor tax paper. Neither supplied historical exchange bars, action vintages or actual rate-release records, so neither was used as source evidence. Library CLI command was `research library find 'Treasury bill bank discount yield day count 360' --subject Trading --subject Mathematics-Statistics -k 2 --json`. The research workflow was queued using `research --json 'Public-source feasibility check for US ETFs SPY, BIL and SSO: look up dated primary sources only for unadjusted regular-session daily opens and closes from 2007, 2017 BIL reverse split corroboration, distribution payable dates and tax revisions, Federal Reserve H.15 DTB3 release archives for 2011 and 2021, and EODHD Historical All-World quoted price and licensing. No library acquisition needed. Distinguish advertised coverage from downloadable evidence.'`. Job `20261204-054555-83f39136` was queued during source checks and was canceled as redundant once direct evidence was sufficient. The runner marked it partial with unknown cost. No output from the job was used.
- Trading-session counts used the command below. Missing date and extra date counts were zero for each diagnostic instrument. Cross-checked the prospective schedule using `pandas_market_calendars.get_calendar("NYSE").schedule(start, "2028-03-01").index` and the exchange's published holidays.
- Ran `scripts/run_tests.sh tests/test_phase_checkboxes.py tests/test_phase_format.py tests/test_runner_docs.py` under the shared wrapper with 4 GiB and swap disabled. All 18 passed. Checked new local links, explicit Task 1 checkbox/status agreement and `git diff --check`.
- The audit commit is the commit introducing this report. Resolve its SHA with `git log --diff-filter=A -1 --format=%H -- .superpowers/sdd/2026-12-03-b5-c8-blocker-resolution/task-1-report.md`.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import exchange_calendars as xc
import pandas as pd

calendar = xc.get_calendar("XNYS", start="1993-01-01", end="2028-03-01")
root = Path("data/external/a23_inputs")
for start, end, symbols in [
    ("2011-03-01", "2026-04-30", ("SPY", "BIL")),
    ("2021-02-01", "2026-04-30", ("SPY", "BIL")),
    ("2006-06-21", "2026-09-29", ("SPY", "SSO")),
]:
    sessions = calendar.sessions_in_range(start, end)
    prefix = calendar.sessions[calendar.sessions < sessions[0]][-273:]
    print(sessions[0], sessions[-1], len(sessions), prefix[0], prefix[-1])
    for symbol in symbols:
        dates = pd.DatetimeIndex(pd.read_csv(root / f"{symbol}.csv").date)
        window = dates[(dates >= start) & (dates <= end)]
        print(symbol, len(sessions.difference(window)), len(window.difference(sessions)))
for start in ("2026-12-03", "2026-12-04"):
    sessions = calendar.sessions_in_range(start, "2028-03-01")
    print(start, sum(sessions <= "2027-09-30"), *sessions[272:275])
PY
```

## Public retrieval manifest

- `state` [state endpoint](https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-etf-historical-distributions.xlsx). HTTP 200, `2026-12-04T05:45:46.907067+00:00`, 587969 bytes, SHA-256 `8a300282cc92565346d8e0a9d0bacda343524d6c6e168fe331e8f13deb139837`.
- `sso` [sso endpoint](https://www.proshares.com/our-etfs/leveraged-and-inverse/sso). HTTP 200, `2026-12-04T05:45:47.132991+00:00`, 10661 bytes, SHA-256 `b5688cec6ff1677bdccde9e93fbd740a2dfa8e702164a420a31bc578c326e074`.
- `splits` [splits endpoint](https://accounts.profunds.com/etfdata/etf_splits.csv). HTTP 200, `2026-12-04T05:45:47.192076+00:00`, 25774 bytes, SHA-256 `0b5de5b78ccefc166a57f6c16a2da779e701bf5f8db92009b15d86383ee7d7be`.
- `form` [form endpoint](https://www.ssga.com/library-content/products/fund-docs/etfs/us/tax-documents/SPDR-Bloomberg-Barclays-1-3-Month-T-Bill-ETF-2017-Form-8937.pdf). HTTP 200, `2026-12-04T05:45:46.956479+00:00`, 2718483 bytes, SHA-256 `e1b28c61ea9e73051cd7f34a8b8d310cb37e6b54aaa2b5793805784c9308fb55`.
- `fred` [fred endpoint](https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3). The read operation timed out.
- `h15old` [h15old endpoint](https://www.federalreserve.gov/releases/h15/20110307/). HTTP 200, `2026-12-04T05:45:47.067341+00:00`, 17639 bytes, SHA-256 `370adc4a1ce1a481094bdaf116cd6417695752aa02d0e59dd4fe56ca0d2b68f7`.
- `eod` [eod endpoint](https://eodhd.com/pricing). HTTP 200, `2026-12-04T05:45:47.100525+00:00`, 329412 bytes, SHA-256 `c0ceb52bf8139c9a7a6707c56d62200ac9bea46ae87471fc41512dfd4af73e6e`.
- `sun` [sun endpoint](https://ufdcimages.uflib.ufl.edu/AA/00/05/43/97/00470/11-30-2017.pdf). HTTP 200, `2026-12-04T05:45:50.991247+00:00`, 30455354 bytes, SHA-256 `44a73c9234e92a6f9873ff365ae91f3277e70fecb0298b79848886c3a9c79d22`.
- `al11` [al11 endpoint](https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=DTB3&cosd=2011-02-25&coed=2011-03-07&vintage_date=2011-03-07). The read operation timed out.
- `al21` [al21 endpoint](https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=DTB3&cosd=2021-01-27&coed=2021-02-02&vintage_date=2021-02-02). The read operation timed out.
- `al26` [al26 endpoint](https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=DTB3&cosd=2026-04-28&coed=2026-05-01&vintage_date=2026-05-01). The read operation timed out.
- `nasSPY` [nasSPY endpoint](https://api.nasdaq.com/api/quote/SPY/dividends?assetclass=etf). HTTP 200, `2026-12-04T05:45:48.918363+00:00`, 498 bytes, SHA-256 `b89695b4db2c5ddd1a7ff40f2e2872a52096a694174195396b0fcc9097d47071`.
- `yahSPY` [yahSPY endpoint](https://query1.finance.yahoo.com/v8/finance/chart/SPY?range=max&interval=1d&events=div%2Csplits%2CcapitalGains). HTTP 429, `2026-12-04T05:45:47.131504+00:00`, 19 bytes, SHA-256 `1edef4f5a4b8726780da570619a5ffe0dd284a0096ea601b01bb8727f3f45757`.
- `stooqSPY` [stooqSPY endpoint](https://stooq.com/q/d/l/?s=spy.us&i=d). HTTP 200, `2026-12-04T05:45:47.784612+00:00`, 796 bytes, SHA-256 `16ceda3d12c6c52ec826e392fd288efec3942dda29c30b9fd95b8a1de57aebe4`.
- `nasBIL` [nasBIL endpoint](https://api.nasdaq.com/api/quote/BIL/dividends?assetclass=etf). HTTP 200, `2026-12-04T05:45:49.196402+00:00`, 498 bytes, SHA-256 `b89695b4db2c5ddd1a7ff40f2e2872a52096a694174195396b0fcc9097d47071`.
- `yahBIL` [yahBIL endpoint](https://query1.finance.yahoo.com/v8/finance/chart/BIL?range=max&interval=1d&events=div%2Csplits%2CcapitalGains). HTTP 429, `2026-12-04T05:45:47.161609+00:00`, 19 bytes, SHA-256 `1edef4f5a4b8726780da570619a5ffe0dd284a0096ea601b01bb8727f3f45757`.
- `stooqBIL` [stooqBIL endpoint](https://stooq.com/q/d/l/?s=bil.us&i=d). HTTP 200, `2026-12-04T05:45:47.797993+00:00`, 796 bytes, SHA-256 `7ee2f69cc5587ce4b0ae7ba039a8922ec9237dc5e3b9336707276812c54a938a`.
- `nasSSO` [nasSSO endpoint](https://api.nasdaq.com/api/quote/SSO/dividends?assetclass=etf). HTTP 200, `2026-12-04T05:45:48.291078+00:00`, 498 bytes, SHA-256 `b89695b4db2c5ddd1a7ff40f2e2872a52096a694174195396b0fcc9097d47071`.
- `yahSSO` [yahSSO endpoint](https://query1.finance.yahoo.com/v8/finance/chart/SSO?range=max&interval=1d&events=div%2Csplits%2CcapitalGains). HTTP 429, `2026-12-04T05:45:47.216210+00:00`, 19 bytes, SHA-256 `1edef4f5a4b8726780da570619a5ffe0dd284a0096ea601b01bb8727f3f45757`.
- `stooqSSO` [stooqSSO endpoint](https://stooq.com/q/d/l/?s=sso.us&i=d). HTTP 200, `2026-12-04T05:45:47.785637+00:00`, 796 bytes, SHA-256 `808ea44238f1259d1fb2b43860d024f16224d3aaff557eff8ca5ed02ceb71af3`.
- `twelveBIL` [twelveBIL endpoint](https://twelvedata.com/markets/407231/etf/nyse/bil/historical-data/splits). HTTP 200, `2026-12-04T05:46:53.992741+00:00`, 150204 bytes, SHA-256 `3211c4db0c59a3e4022f3e37c169cebf3fe6d915967f3f5a1aa1d84dbca73503`.
- `nyse` [nyse endpoint](https://www.nyse.com/trade/hours-calendars). HTTP 200, `2026-12-04T05:46:52.752154+00:00`, 147142 bytes, SHA-256 `1ab39d99722f673320ad192101678c1d6d1c40b9f8cdd26cbcac6c1bc4057dfd`.
- `al21html` [al21html endpoint](https://alfred.stlouisfed.org/release?rd=2021-02-02&rid=18). The read operation timed out.
- `al26html` [al26html endpoint](https://alfred.stlouisfed.org/release?rd=2026-05-01&rid=18). The read operation timed out.
- `occSSO` [occSSO endpoint](https://www.miaxglobal.com/sites/default/files/alert-files/SSO_Split_57588.pdf). HTTP 200, `2026-12-04T05:46:53.069111+00:00`, 570851 bytes, SHA-256 `8af553d46e26284fbc1657be066ed4c5bb3e7704be2171ddbefcd699ca6a247c`.
- `stockBIL` [stockBIL endpoint](https://stockanalysis.com/etf/bil/dividend/). HTTP 200, `2026-12-04T05:46:52.983121+00:00`, 90179 bytes, SHA-256 `aaa19342d9c0ede5684171c33e22fd38fe96d51a057045a0a995a351d3f1db9b`.
- `stockSPY` [stockSPY endpoint](https://stockanalysis.com/etf/spy/dividend/). HTTP 200, `2026-12-04T05:46:53.034406+00:00`, 86239 bytes, SHA-256 `d1425ea12cc191ccdc03b243e851d5dd5a5a90d7b27111a4c27d11ecdccf1e70`.
- `stockSSO` [stockSSO endpoint](https://stockanalysis.com/etf/sso/dividend/). HTTP 200, `2026-12-04T05:46:52.820668+00:00`, 83322 bytes, SHA-256 `e35d705f33502366a76d0df577db7df72c6bec470d2126e1814f66b92d8c69be`.
- `eodTerms` [eodTerms endpoint](https://eodhd.com/financial-apis/terms-conditions). HTTP 200, `2026-12-04T05:46:53.110727+00:00`, 140761 bytes, SHA-256 `963cbdcbcb7c07c45fc978614767e10c74d7689bbf82271b6c7374ce2743688f`.
- `eodActions` [eodActions endpoint](https://eodhd.com/financial-apis/api-splits-dividends). HTTP 200, `2026-12-04T05:46:53.090407+00:00`, 178435 bytes, SHA-256 `c50087f1be563bba9cf61dee71b5ac43b6187a40b90bdef6a0712a2570997b03`.
- `eodMethod` [eodMethod endpoint](https://eodhd.com/help/methodology). HTTP 200, `2026-12-04T05:46:52.780916+00:00`, 68134 bytes, SHA-256 `625a9eb5998224a72c44a90484872319d2ce31c978519d6be8401fdde2fb8e1d`.
- `eodRetention` [eodRetention endpoint](https://eodhd.com/help/retention). HTTP 404, `2026-12-04T05:46:52.703713+00:00`, 21 bytes, SHA-256 `c55f00e261c5b095715b8af0a7ff4c11055a4dbb0196a112167cbf3fec35f0cb`.
- `ssoTax` [ssoTax endpoint](https://www.proshares.com/globalassets/proshares/documents/tax/ici_primary_2025.xlsx). HTTP 200, `2026-12-04T05:46:52.772197+00:00`, 249915 bytes, SHA-256 `e0361a74e3db274b9bbf55bbfcda24e235e4de50ee19c6fa9a6b7dc48b257e3f`.
- `stateTax` [stateTax endpoint](https://www.ssga.com/library-content/products/fund-docs/etfs/us/tax-documents/SPDR_ICI_Tax_Summary_Primary.xlsx). HTTP 200, `2026-12-04T05:46:52.836318+00:00`, 292726 bytes, SHA-256 `16e471468cd1a66729837234c280799264232318bdb4b0928d6f7844b45bc3b0`.
