# Deep research prompt: free US equity micro-data and dead-stock extensions

Written 2026-12-09. Paste into a web deep-research tool or run through `~/scripts/research`. Portable plain text: no local file paths, no account details. Exclude crypto. Findings go into `research/WEB_RESEARCH_CANDIDATES.md` or source evaluations only after checking the retrieved files and rights.

---

I am an individual researcher testing US common-stock rules across NYSE, NYSE American/AMEX, and Nasdaq, including stocks that stopped trading. I can use ONLY FREE data: no purchase, subscription, paid tier, or payment-card trial, and no scraping forbidden by site terms.

## Baseline to extend (do NOT suppress these ecosystems)

I currently hold CRSP-style daily prices/returns for 1968-2024 (with last prices, WITHOUT delisting returns `DLRET` or daily volume), Yahoo daily survivor prices through late 2026, monthly firm-characteristics panels (Gu-Kelly-Xiu through 2021; McGill-FIAM 2000-2023), SEC EDGAR filing indexes, and recent Alpaca daily bars. Do not ignore Kaggle, Hugging Face, or Dataverse just because part of my baseline came from them — tell me about **any free dataset, API, Python tool, or MCP server** that adds the specific missing fields below:

1. **Historical security-ID links & firm fundamentals (`#7` prerequisite first):** Test/verify direct `PERMNO` overlap in Open Source Asset Pricing (`OSAP`) or related open academic datasets before hunting a full historical `PERMNO`-to-ticker (`DSENAMES`) map; also check free `PERMNO`/CUSIP/CIK linking tables and pre-2009 structured point-in-time fundamentals.
2. **Delisting outcomes & post-2024 dead stocks:** Cash-per-share mergers, stock-swap ratios, bankruptcy/liquidation payouts (`DLRET`), and 2025-present daily prices + volume for stocks that delisted.
3. **Pre-2000 / dead-stock daily volume & trading costs:** Free daily volume and spread/liquidity measures before 2016.
4. **Analyst EPS consensus revisions (`#2` / `#12`):** Historical or snapshot-dated analyst earnings estimates, revision breadth, and surprise datasets.
5. **Historical equity option chains & IV skew (`#14`):** Dated option contract listings, implied volatility, and skew.
6. **Borrow fees & trade-classified short sales (`#3` / `#5`):** Free historical stock-loan borrow fees, utilization, or liquidity-supplying vs liquidity-demanding short-sale classifications.

## Where to search (calibrated channel playbook)

Do NOT stop at retail market-data API homepages. Search across:
- **Dataset hubs:** Kaggle (search short subject keywords like `CRSP`, `delisted`, `financial statements SEC`, `earnings estimates`, `options` and inspect file lists, because Kaggle search indexes titles/tags rather than Parquet/CSV column names), Hugging Face Datasets & Hugging Face MCP, Harvard Dataverse, Zenodo, Figshare, OSF, Mendeley Data.
- **Academic replication archives:** Search exact paper titles + `"replication"` via DataCite, AEA openICPSR, Journal of Finance / JFE / RFS data appendices, and author GitHub repos.
- **Cloud open data, GitHub & MCPs:** Google BigQuery Public Datasets, AWS Open Data, GitHub Releases / `awesome-quant`, SEC Financial Statement Data Sets, FINRA / OCC / exchange archives, and open-data MCP servers.

Count each underlying release once across mirrors. Also report catalogs/queries you searched that returned zero usable hits.

## Mandatory "Usable" Gate (required for every reported source)

For every candidate source, state:
1. **Catalog & exact query:** The site/registry searched and the exact query or URL used.
2. **Versioned artifact & field sample:** Exact downloadable file URL or reproducible API/MCP endpoint, format, and an observed sample of real column/field names (mark uninspected schemas as `UNVERIFIED`).
3. **Rights & verification (keep separate):** Upstream license or terms for personal research and local copies (separate from whether the mirror is the primary data owner).
4. **Full-history retrieval & universe checks:** Bulk download vs rate limits/pagination, date span, and coverage of delisted names, ticker reuse, and CUSIP/PERMNO changes.
5. **Point-in-time & substitute honesty:** Release/revision timestamps (avoiding restated lookahead) and plain proxy labels (for example, last trade vs shareholder payout, or short-sale volume vs borrow fee).
