# Deep research prompt: free point-in-time macro and credit vintages

Written 2026-12-09. Paste into a web deep-research tool or run through `~/scripts/research`. Portable plain text: no local file paths, no account details. Exclude crypto. Findings go into `research/WEB_RESEARCH_CANDIDATES.md` or source evaluations only after checking the retrieved files and rights.

---

I am an individual researcher evaluating macro-conditioned US equity and Treasury allocation overlays. I can use ONLY FREE data: no purchase, subscription, paid tier, or payment-card trial, and no scraping forbidden by site terms.

## Baseline to extend (do NOT suppress these ecosystems)

I already know current revised FRED series and standard ALFRED downloads where certain credit/conditions vintages are truncated or missing. Tell me about **any free archived release, dataset hub dump, academic replication file, REST API, or MCP server** that preserves **point-in-time vintages and publication timestamps** for:

1. **Excess Bond Premium (`B7`):** Archived historical monthly vintages and release timestamps of the Gilchrist–Zakrajšek / Favara–Gilchrist Excess Bond Premium (not only the latest revised Federal Reserve CSV).
2. **Credit & financial-conditions scalers (`B12`):** Point-in-time historical vintages of ICE BofA US High Yield OAS beyond ALFRED's truncated window, and pre-2011 Chicago Fed ANFCI/NFCI vintage releases.
3. **Dated Federal Reserve H.15 & Treasury bill rates (`B5`):** Historical issue-level H.15 releases (for example via FRASER) or archived daily Treasury bill yields with verifiable publication dates/times before midnight Eastern.
4. **VIX / VIX3M term-structure history (`B6`):** Free historical `VIX3M` (formerly `VXV`) daily series and publication/close conventions from CBOE archives or open mirrors.
5. **FOMC monetary-policy surprises (`B2`):** Timestamped high-frequency or event-window policy surprises (such as the San Francisco Fed U.S. Monetary Policy Event-Study Database) with exact window end times so entry timing is free of lookahead.
6. **Emerging-market macro predictors (`A19`):** Vintage-dated macro predictors with known release lags for EM country equity-premium rules.

## Where to search (calibrated channel playbook)

Do NOT stop at live FRED API pages. Search across:
- **Central bank & archival repositories:** FRASER (St. Louis Fed dated H.15 issues), Federal Reserve Board FEDS Notes / working-paper data appendices, San Francisco Fed / Chicago Fed / BIS / IMF / ECB bulk archives, and CBOE historical CSVs.
- **Dataset hubs & replication archives:** Kaggle (short subject keywords), Hugging Face Datasets & Hugging Face MCP, Harvard Dataverse, Zenodo, Figshare, OSF, and DataCite (`"<paper title>"` and ICPSR `prefix:10.3886` deposits).
- **Mirrors, cloud buckets & MCPs:** GitHub historical-data repos (including Wayback-backed CSV snapshots where terms permit), BigQuery/AWS Open Data, and macro/FRED/FRASER MCP servers.

Count each underlying release once across mirrors. Also report catalogs/queries you searched that returned zero usable hits.

## Mandatory "Usable" Gate (required for every reported source)

Any hit missing a version pin, an observed field sample, clear local-research rights, or full-history retrieval details belongs in a separate **Leads only** section, NOT in Usable sources. For every **Usable** source, state all five:
1. **Catalog & exact query:** The site/registry searched and the exact query or URL used.
2. **Version-pinned artifact & field sample:** A version pin (release tag, DOI, commit SHA, snapshot date, or checksum — never an unpinned URL such as `latest.csv`), format, and an observed sample of real column/field names.
3. **Rights & verification (keep separate):** Upstream license or terms for personal research and local copies (separate from primary-owner verification).
4. **Full-history retrieval & universe checks:** Full-history bulk download vs rate limits, date span, frequency, and whether missing dates or discontinued series are preserved.
5. **Point-in-time & substitute honesty:** Exact vintage/release date (and whether a date lacks a clock time or needs a post-window delay like a 30-minute FOMC window), revision behavior, and plain proxy labels if a revised series is proposed as a fallback.
