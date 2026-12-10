# Deep research prompt: free ETF flows, bond-ETF NAVs, and retail-attention proxies

Written 2026-12-09. Paste into a web deep-research tool or run through `~/scripts/research`. Portable plain text: no local file paths, no account details. Exclude crypto. Findings go into `research/WEB_RESEARCH_CANDIDATES.md` or source evaluations only after checking the retrieved files and rights.

---

I am an individual researcher evaluating ETF flow, bond-ETF NAV/fair-value, and retail-attention strategies (`A6`, `B3`, `#8`). I can use ONLY FREE data: no purchase, subscription, paid tier, or payment-card trial, and no scraping or rate-limit circumvention (including IP rotation) forbidden by site terms.

## Baseline to extend (do NOT suppress these ecosystems)

I know issuers publish current-day ETF premiums/discounts and Google Trends throttles bulk historical pulls with HTTP 429 blocks. **Mandatory `A6` prerequisite gate:** First read Bräuer's original hedged/unhedged FX ETF paper results and sample sections directly, cite which variable predicts which (direction of forecasting), and **defer any A6 flow-history collection** while that direction dispute remains unresolved. Tell me about **any free archive, regulatory filing dataset, dataset hub dump, REST API, or MCP server** that provides:

1. **A6 paper check & conditional ETF-flow scoping (defer collection until direction resolved):** Verify Bräuer's exact specification first; separately, inventory whether SEC Form N-PORT data sets, Form N-CEN, or closed-fund archives carry dated share creations/redemptions only as a post-resolution option.
2. **Bond ETF historical NAVs, intraday/close premiums, and fair-value inputs (`B3`):** Archived historical end-of-day NAVs, closing prices, bid-ask spreads, and underlying TRACE/Treasury/credit-index inputs needed to estimate fair value independently of issuer-reported NAV.
3. **Reproducible, non-blocked retail-attention series (`#8`):** Free, timestamped historical attention measures that do not rely on aggressive Google Trends scraping—such as Wikimedia/Wikipedia daily pageview dumps, SEC EDGAR log-file / download-traffic datasets, or open financial news/social-volume archives.

## Where to search (calibrated channel playbook)

Do NOT stop at retail ETF screener pages that show today's snapshot only. Search across:
- **Regulatory & public archives:** SEC Form N-PORT Data Sets, SEC EDGAR N-CEN / N-CSR, SEC EDGAR Log File Data Set, Wikimedia REST API / pageview dumps, and FINRA TRACE aggregate/bond data.
- **Dataset hubs & academic replication packages:** Kaggle (short subject keywords like `ETF flows`, `N-PORT`, `Wikipedia pageviews`, `bond ETF`), Hugging Face Datasets & Hugging Face MCP, Harvard Dataverse, Zenodo, Figshare, OSF, and DataCite (`"hedged"` `"ETF"` or `"stale NAV"` plus ICPSR `prefix:10.3886` deposits).
- **Cloud open data, GitHub & MCPs:** Google BigQuery Public Datasets (e.g., Wikipedia pageviews), AWS Open Data, GitHub Releases, and open SEC/Wikimedia/ETF MCP servers.

Count each underlying release once across mirrors. Also report catalogs/queries you searched that returned zero usable hits.

## Mandatory "Usable" Gate (required for every reported source)

Any hit missing a version pin, an observed field sample, clear local-research rights, or full-history retrieval details belongs in a separate **Leads only** section, NOT in Usable sources. For every **Usable** source, state all five:
1. **Catalog & exact query:** The site/registry searched and the exact query or URL used.
2. **Version-pinned artifact & field sample:** A version pin (release tag, DOI, commit SHA, snapshot date, or checksum — never an unpinned URL such as `latest.csv`), format, and an observed sample of real column/field names.
3. **Rights & verification (keep separate):** Upstream license or terms for personal research and local copies (separate from primary-owner verification).
4. **Full-history retrieval & universe checks:** Full-history bulk download vs rate limits, date span, and coverage of closed/liquidated ETFs and stale NAV records.
5. **Point-in-time & substitute honesty:** Filing/publication lag (e.g., Form N-PORT monthly/quarterly public availability delay vs trade date) and plain proxy labels (for example, fund AUM growth vs true net share creations/redemptions, or Wikipedia views vs Google search volume).
