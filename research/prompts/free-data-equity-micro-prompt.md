# Deep research prompt: free US equity micro-data and dead-stock extensions

Written 2026-12-09. Paste into a web deep-research tool or run through `~/scripts/research`. Portable plain text: no local file paths, no account details. Exclude crypto. Findings go into `research/WEB_RESEARCH_CANDIDATES.md` or source evaluations only after checking the retrieved files and rights.

---

I am testing US common-stock rules across NYSE, NYSE American/AMEX, and Nasdaq, including delisted stocks. Use ONLY FREE data: no paid tiers, card-backed trials, or scraping forbidden by site terms.

## Baseline to extend (do NOT suppress these ecosystems)

I already hold CRSP-style daily prices/returns for 1968-2024 (last prices only, WITHOUT `DLRET` delisting returns or daily volume), Yahoo survivor prices through late 2026, monthly firm-characteristics panels (Gu-Kelly-Xiu through 2021; McGill-FIAM 2000-2023), EDGAR filing indexes, and recent Alpaca bars. Do not ignore Kaggle, Hugging Face, or Dataverse because part of my baseline came from them — find **any free dataset, API, Python tool, or MCP server** adding these missing fields:

1. **ID links & fundamentals (`#7` prerequisite first):** Do NOT hunt a full historical `PERMNO`-to-ticker (`DSENAMES`) map until I measure `PERMNO` overlap locally against my held `CRSP` release; report only which security identifier fields (`PERMNO`, `CUSIP`, `CIK`, `ticker`) and exact date spans each open predictor dataset (`OSAP` / Gu-Kelly-Xiu / others) carries, plus free linking tables and pre-2009 structured point-in-time fundamentals.
2. **Delisting outcomes & post-2024 dead stocks:** Cash mergers, stock-swap ratios, liquidation payouts (`DLRET`), and 2025-present daily prices + volume for delisted stocks.
3. **Pre-2000 / dead-stock daily volume & trading costs:** Free daily volume and spread/liquidity measures before 2016.
4. **Analyst EPS revisions (`#2` / `#12`):** Historical or snapshot-dated consensus estimates, revision breadth, and surprises.
5. **Option chains & IV skew (`#14`):** Dated historical option listings, implied volatility, and skew.
6. **Borrow fees & classified shorts (`#3` / `#5`):** Historical borrow fees, utilization, or liquidity-supplying vs liquidity-demanding short sales.

## Where to search (calibrated channel playbook)

Look beyond retail API homepages across:
- **Dataset hubs:** Kaggle (search short subject keywords like `CRSP`, `delisted`, `financial statements SEC`, `earnings estimates`, `options` and inspect file lists, since Kaggle indexes titles/tags rather than Parquet/CSV column names), Hugging Face Datasets & MCP, Harvard Dataverse, Zenodo, Figshare, OSF, Mendeley Data.
- **Academic replication:** Search exact paper titles + `"replication"` via DataCite (including ICPSR `prefix:10.3886` deposits, since direct openICPSR web search hits HTTP 403), JF/JFE/RFS appendices, and author GitHub repos.
- **Cloud, GitHub & MCPs:** BigQuery Public Datasets, AWS Open Data, GitHub Releases / `awesome-quant`, SEC Financial Statement Data Sets, FINRA/OCC archives, and open-data MCP servers.

Count each underlying release once across mirrors, and log searched catalogs that returned zero usable hits.

## Mandatory "Usable" Gate (required for every reported source)

Any hit missing a version pin, an observed field sample, clear local-research rights, or full-history retrieval details belongs in a separate **Leads only** section, NOT in Usable sources. For every **Usable** source, state all five:
1. **Catalog & exact query:** Site/registry searched and exact query or URL.
2. **Version-pinned artifact & field sample:** Release tag, DOI, commit SHA, snapshot date, or checksum (reject unpinned URLs such as `latest.csv`), format, and observed column/field names.
3. **Rights & verification (separate):** Upstream license/terms for personal research and local copies (distinct from primary-owner verification).
4. **Full-history retrieval & universe:** Full-history bulk download vs rate limits/pagination, span, and coverage of delisted names, ticker reuse, and CUSIP/PERMNO changes.
5. **Point-in-time & substitute honesty:** Release/revision timestamps and plain proxy labels (e.g., last trade vs payout, short volume vs borrow fee).
