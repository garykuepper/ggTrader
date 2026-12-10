# Stage 1 Native-Catalog Calibration Log

**Blind Kaggle exact known-release check:** FAIL
**Unverified CRSP-named multi-file/dump candidates:** meliodaz/crsp-with-mkt-ret-68-24: crsp_data_dump_daily.csv, meliodaz/daily-crsp-df: crsp_1968_2024_daily_cleaned.parquet, meliodaz/daily-crsp-df: crsp_daily_log_returns_features.parquet, meliodaz/daily-crsp-df: crsp_daily_log_returns_features_p2.parquet, meliodaz/daily-crsp-df: crsp_daily_log_returns_features_p2_v2.parquet, meliodaz/daily-crsp-df: crsp_daily_log_returns_features_p3.parquet, meliodaz/daily-crsp-df: crsp_daily_log_returns_features_p3_v2.parquet, meliodaz/daily-crsp-df: crsp_daily_log_returns_features_p4_v2.parquet

| Channel | Query / URL | OK | Summary |
| --- | --- | --- | --- |
| `kaggle-datasets` | `PERMNO DLRET` | True | 0 dataset hits |
| `kaggle-datasets` | `DSENAMES NAMEDT NAMEENDT` | True | 0 dataset hits |
| `kaggle-datasets` | `CRSP.parquet` | True | 0 dataset hits |
| `kaggle-datasets` | `CRSP` | True | 10 dataset hits |
| `kaggle-files` | `meliodaz/crsp-with-mkt-ret-68-24` | True | 1 files listed |
| `kaggle-files` | `meliodaz/daily-crsp-df` | True | 15 files listed |
| `kaggle-files` | `sinyeesim/f2-stock-market-return-crsp` | True | 1 files listed |
| `kaggle-datasets` | `financial statements SEC` | True | 10 dataset hits |
| `kaggle-files` | `blixture/apple-stocks` | True | 6 files listed |
| `kaggle-files` | `pranjalverma08/sec-edgar-annual-financial-filings-2021` | True | 60 files listed (partial; more pages remain) |
| `kaggle-files` | `securities-exchange-commission/financial-statement-extracts` | True | 9 files listed |
| `kaggle-datasets` | `US stocks historical prices delisted` | True | 6 dataset hits |
| `datacite` | `"Anomaly-Driven Demand"` | True | 0 DOI hits |
| `datacite` | `"delisting returns" CRSP` | True | 3 DOI hits |
| `datacite` | `"excess bond premium" Favara` | True | 0 DOI hits |
| `datacite` | `prefix:10.3886 AND (stock OR "bond premium" OR commodity)` | True | 5 DOI hits |
| `huggingface` | `crsp` | True | 2 dataset hits |
| `huggingface` | `us stocks daily` | True | 3 dataset hits |
| `huggingface` | `options chain implied volatility` | True | 0 dataset hits |
| `huggingface` | `earnings estimates` | True | 2 dataset hits |
| `fraser-h15` | `https://fraser.stlouisfed.org/title/h15-selected-interest-rates-86` | True | HTTP 200: H.15 Selected Interest Rates \| Title \| FRASER \| St. Louis Fed |
| `sffed-fomc` | `https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/` | True | HTTP 200: U.S. Monetary Policy Event-Study Database - San Francisco Fed |
| `sec-nport` | `https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets` | True | HTTP 200: SEC.gov \| Form N-PORT Data Sets |
| `eia-wti` | `https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm` | True | HTTP 200: NYMEX Futures Prices (Futures prices after April 5, 2024, are not available) |
| `openicpsr-aea` | `https://www.openicpsr.org/openicpsr/search/aea/studies?q=commodity+carry` | False | HTTP Error 403: Forbidden |

## Sample Hits

### `kaggle-datasets` — `CRSP`
- ref=abdmoiz/walmart-stock-data-2025, title=Walmart Stock Data 2025, size=178869, lastUpdated=2025-03-26 00:47:09.017000, downloadCount=1877, voteCount=33, usabilityRating=1
- ref=shahlaliaquat/ibm-stock-prices-19802025, title=IBM Stock Prices (1980–2025), size=326931, lastUpdated=2025-08-21 10:53:03.527000, downloadCount=767, voteCount=13, usabilityRating=1
- ref=nikitamanaenkov/famafrench-factors-and-portfolios, title=Fama–French Factors and Portfolios, size=177539895, lastUpdated=2025-10-30 21:12:18.353000, downloadCount=447, voteCount=6, usabilityRating=0.8235294
- ref=nitirajkulkarni/crsp-stock-performance, title=Dataset: CRISPR Therapeutics AG (CRSP) Stock Pe..., size=40935, lastUpdated=2024-06-21 09:52:22.420000, downloadCount=53, voteCount=0, usabilityRating=0.5882353
- ref=meliodaz/crsp-with-mkt-ret-68-24, title=crsp_with_mkt_ret_68_24, size=1124381503, lastUpdated=2025-05-31 04:45:57.993000, downloadCount=884, voteCount=0, usabilityRating=0.23529412

### `kaggle-files` — `meliodaz/crsp-with-mkt-ret-68-24`
- name=crsp_data_dump_daily.csv, size=5263006843, creationDate=2025-05-31 04:48:19.286000

### `kaggle-files` — `meliodaz/daily-crsp-df`
- name=BAC_daily_download_dump.ipynb, size=34480, creationDate=2025-06-01 23:52:38.108000
- name=F-F_Research_Data_Factors.csv, size=34101, creationDate=2025-06-01 23:52:38.369000
- name=bac_monthly_data.parquet, size=96774971, creationDate=2025-06-01 23:52:40.411000
- name=bac_monthly_ret.parquet, size=8778, creationDate=2025-06-01 23:52:39.271000
- name=bac_monthly_retv2.parquet, size=15205, creationDate=2025-06-01 23:52:39.250000

### `kaggle-files` — `sinyeesim/f2-stock-market-return-crsp`
- name=Stock Market Return.csv, size=8123, creationDate=2025-02-18 05:35:05.377000

### `kaggle-datasets` — `financial statements SEC`
- ref=blixture/apple-stocks, title=Apple Inc. (AAPL) — SEC Financial Facts and Filing, size=1097037, lastUpdated=2026-10-20 10:39:42.227000, downloadCount=2274, voteCount=31, usabilityRating=1
- ref=pranjalverma08/sec-edgar-annual-financial-filings-2021, title=SEC Edgar Annual Financial Filings - 2021, size=65823210, lastUpdated=2022-04-14 10:23:31.763000, downloadCount=1322, voteCount=39, usabilityRating=0.875
- ref=securities-exchange-commission/financial-statement-extracts, title=Financial Statement Extracts, size=354636007, lastUpdated=2017-09-13 22:27:01.073000, downloadCount=8376, voteCount=119, usabilityRating=0.875
- ref=shreyasdasari7/top-100-saas-companiesstartups, title=Top 100 SaaS Companies/Startups 2025, size=5050, lastUpdated=2025-05-29 00:22:47.850000, downloadCount=3128, voteCount=42, usabilityRating=1
- ref=finintelligence/nasdaq-financial-fundamentals, title=NASDAQ financial fundamentals, size=1457102, lastUpdated=2017-08-07 02:09:50.873000, downloadCount=1944, voteCount=41, usabilityRating=0.8235294

### `kaggle-files` — `blixture/apple-stocks`
- name=apple_stocks_dataset/README.md, size=549, creationDate=2026-10-20 10:39:43.090000
- name=apple_stocks_dataset/company_profile.json, size=353, creationDate=2026-10-20 10:39:43.115000
- name=apple_stocks_dataset/data_dictionary.csv, size=557, creationDate=2026-10-20 10:39:43.340000
- name=apple_stocks_dataset/filings.csv, size=119742, creationDate=2026-10-20 10:39:43.312000
- name=apple_stocks_dataset/financial_facts.csv, size=10302730, creationDate=2026-10-20 10:39:43.688000

### `kaggle-files` — `pranjalverma08/sec-edgar-annual-financial-filings-2021`
- name=extracted/1001601_10K_2020_0001493152-21-008913.json, size=230764, creationDate=2022-04-14 10:24:40.900000
- name=extracted/1002517_10K_2021_0001002517-21-000052.json, size=387184, creationDate=2022-04-14 10:24:42.152000
- name=extracted/1013462_10K_2020_0001013462-21-000009.json, size=336279, creationDate=2022-04-14 10:24:42.144000
- name=extracted/1013857_10K_2020_0001013857-21-000032.json, size=219377, creationDate=2022-04-14 10:24:42.119000
- name=extracted/1015739_10K_2020_0001564590-21-006373.json, size=167455, creationDate=2022-04-14 10:24:42.150000

### `kaggle-files` — `securities-exchange-commission/financial-statement-extracts`
- name=2015q3.json, size=472260321, creationDate=2019-09-21 02:36:11.880000
- name=2015q4.json, size=468983151, creationDate=2019-09-21 02:36:11.546000
- name=2016q1.json, size=570248185, creationDate=2019-09-21 02:36:14.909000
- name=2016q2.json, size=428166190, creationDate=2019-09-21 02:36:11.708000
- name=2016q3.json, size=431137845, creationDate=2019-09-21 02:36:13.506000

### `kaggle-datasets` — `US stocks historical prices delisted`
- ref=dhrubangtalukdar/fortune-500-companies-stock-data, title=Fortune 500 Companies Stock Data, size=31134992, lastUpdated=2026-01-07 09:55:22.097000, downloadCount=3915, voteCount=49, usabilityRating=1
- ref=finzdata/us-stocks-2008-2009-with-delisted-companies, title=US Stocks 2008-2009 with Delisted Companies, size=955806, lastUpdated=2026-11-06 18:58:03.897000, downloadCount=915, voteCount=0, usabilityRating=0.64705884
- ref=ardenmcarthur/sec-red-flags-at-us-stocks-2016-2026, title=SEC Red Flags at US Stocks (2016-2026), size=228425, lastUpdated=2026-12-06 19:23:02.180000, downloadCount=6, voteCount=0, usabilityRating=0.88235295
- ref=equitai/point-in-time-us-equity-fundamental-scores, title=Point-in-Time US Equity Fundamental Scores (18-23), size=805925, lastUpdated=2026-12-06 08:36:30.287000, downloadCount=9, voteCount=0, usabilityRating=1
- ref=ardenmcarthur/insider-buying-at-us-stocks-sec-form-4-2013-2026, title=Insider Buying at US Stocks, SEC Form 4 2013-2026, size=4137527, lastUpdated=2026-12-06 19:53:35.557000, downloadCount=32, voteCount=0, usabilityRating=0.8235294

### `datacite` — `"delisting returns" CRSP`
- doi=10.17605/osf.io/k9hua, title=Phase 3: Post-Earnings Announcement Drift in Large-Cap US Equities (2003-2024), publisher=OSF Registries, year=2026, url=https://osf.io/k9hua/
- doi=10.17605/osf.io/a7dvh, title=Phase 3: Post-Earnings Announcement Drift in Large-Cap US Equities (2003-2024), publisher=OSF Registries, year=2026, url=https://osf.io/a7dvh/
- doi=10.17605/osf.io/peh9c, title=Phase 2: Cross-Sectional Momentum and Fundamentals in Survivorship-Free S&amp;P 500 Universe, publisher=OSF Registries, year=2026, url=https://osf.io/peh9c/

### `datacite` — `prefix:10.3886 AND (stock OR "bond premium" OR commodity)`
- doi=10.3886/e239798v1-226314, title=HIFLD OPEN POL Terminals, publisher=ICPSR - Interuniversity Consortium for Political and Social Research, year=2025, url=https://www.datalumos.org/datalumos/project/239798/version/V1/view?path=/datalumos/239798/fcr:versions/V1/pol-terminals-1-shapefile.zip&type=file
- doi=10.3886/icpsr319140.v5, title=National Accounts for the Stock of Human Time Replication Data and Code, publisher=ICPSR - Interuniversity Consortium for Political and Social Research, year=2026, url=https://www.icpsr.umich.edu/sites/icpsr/view/studies/319140/versions/V5
- doi=10.3886/icpsr319140, title=National Accounts for the Stock of Human Time Replication Data and Code, publisher=ICPSR - Interuniversity Consortium for Political and Social Research, year=2026, url=https://www.icpsr.umich.edu/sites/icpsr/view/studies/319140
- doi=10.3886/e261083v1, title=Estimating environmental co-benefits of U.S. low-carbon pathways using the GCAM-USA integrated assessment model, publisher=ICPSR - Interuniversity Consortium for Political and Social Research, year=2026, url=https://www.datalumos.org/datalumos/project/261083/version/V1/view
- doi=10.3886/e261083, title=Estimating environmental co-benefits of U.S. low-carbon pathways using the GCAM-USA integrated assessment model, publisher=ICPSR - Interuniversity Consortium for Political and Social Research, year=2026, url=https://www.datalumos.org/datalumos/project/261083/view

### `huggingface` — `crsp`
- id=Azikaban/CRSP-Computate-Alternative, downloads=210, likes=0, lastModified=2026-11-09T04:35:53.000Z
- id=J0eywang/CRSP, downloads=6804, likes=0, lastModified=2026-11-16T20:37:02.000Z

### `huggingface` — `us stocks daily`
- id=younginpiniti/us-stocks-daily-all, downloads=7767, likes=0, lastModified=2026-03-12T05:17:58.000Z
- id=younginpiniti/us-stocks-daily-30d, downloads=588, likes=0, lastModified=2026-03-12T05:17:59.000Z
- id=vessel888/us-stocks-daily-all, downloads=2041, likes=0, lastModified=2026-09-03T12:22:02.000Z

### `huggingface` — `earnings estimates`
- id=chuyin0321/earnings-estimate-stocks, downloads=68, likes=0, lastModified=2023-09-07T22:23:19.000Z
- id=jwigginton/earnings-estimate-sp500, downloads=145, likes=0, lastModified=2024-03-12T06:37:40.000Z

### `fraser-h15` — `https://fraser.stlouisfed.org/title/h15-selected-interest-rates-86`
- url=https://fraser.stlouisfed.org/title/h15-selected-interest-rates-86, status=200, title=H.15 Selected Interest Rates | Title | FRASER | St. Louis Fed

### `sffed-fomc` — `https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/`
- url=https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/, status=200, title=U.S. Monetary Policy Event-Study Database - San Francisco Fed

### `sec-nport` — `https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets`
- url=https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets, status=200, title=SEC.gov | Form N-PORT Data Sets

### `eia-wti` — `https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm`
- url=https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm, status=200, title=NYMEX Futures Prices (Futures prices after April 5, 2024, are not available)
