# Deep research prompt: free futures curves, commodity carry, and FX rate histories

Written 2026-12-09. Paste into a web deep-research tool or run through `~/scripts/research`. Portable plain text: no local file paths, no account details. Exclude crypto. Findings go into `research/WEB_RESEARCH_CANDIDATES.md` or source evaluations only after checking the retrieved files and rights.

---

I am an individual researcher testing commodity carry, futures-basis reversal, hedging pressure, and dollar carry strategies (`A2`, `A4`, `A18`, `A20`, `A21`). I can use ONLY FREE data: no purchase, subscription, paid tier, or payment-card trial, and no scraping forbidden by site terms.

## Baseline to extend (do NOT suppress these ecosystems)

I already hold CFTC Disaggregated Commitments of Traders combined files (from 2006-06-13) and short-rate histories for the US, Euro area, and Japan, and I know that yfinance serves live contracts rather than deep continuous front/second-month settlement histories. As a verified partial lead, EIA publishes downloadable daily NYMEX WTI first- and second-contract futures prices through 2024-04-05. Tell me about **any free dataset dump, exchange/agency archive, REST API, Python library, or MCP server** that provides:

1. **Contract-level or continuous nearest + second-month futures settlements (`A2`, `A4`, `A20`):** Daily settlement prices and expiry/roll dates across energy, metals, grains, softs, and livestock—especially extending beyond EIA WTI and past April 2024.
2. **Legacy Quandl / CHRIS-era or open exchange settlement mirrors:** Publicly preserved historical futures-contract datasets on dataset hubs or academic archives with verifiable roll/expiry metadata.
3. **G10 and EM short-term interest rates (`A21`) & tradable currency-ETF histories:** Free historical 3-month / policy / forward-implied rates for non-EUR/JPY/USD currencies (e.g., BIS, OECD, central banks, FRED/FRASER) plus historical prices and distributions for currency ETFs (`UUP`, `UDN`, `USDU`) and commodity ETFs (`DBC`, `USCI`).

## Where to search (calibrated channel playbook)

Do NOT assume CME charges block every commodity or historical period. Search across:
- **Government & exchange archives:** EIA (`pet_pri_fut_s1_d.htm` and related natural gas/heating oil series), CFTC, USDA, LME/ICE/EEX/TOCOM open summaries, BIS, OECD, and central bank statistical portals.
- **Dataset hubs & academic replication packages:** Kaggle (short subject keywords like `futures`, `CHRIS`, `commodity settlements`), Hugging Face Datasets & Hugging Face MCP, Harvard Dataverse, Zenodo, Figshare, OSF, and DataCite (`"basis momentum"` or `"commodity carry"` plus ICPSR `prefix:10.3886` deposits).
- **Open code, mirrors & MCPs:** GitHub Releases / `awesome-quant` commodity-data mirrors, BigQuery/AWS Open Data, and open finance/macro MCP servers.

Count each underlying release once across mirrors. Also report catalogs/queries you searched that returned zero usable hits.

## Mandatory "Usable" Gate (required for every reported source)

Any hit missing a version pin, an observed field sample, clear local-research rights, or full-history retrieval details belongs in a separate **Leads only** section, NOT in Usable sources. For every **Usable** source, state all five:
1. **Catalog & exact query:** The site/registry searched and the exact query or URL used.
2. **Version-pinned artifact & field sample:** A version pin (release tag, DOI, commit SHA, snapshot date, or checksum — never an unpinned URL such as `latest.csv`), format, and an observed sample of real column/field names.
3. **Rights & verification (keep separate):** Upstream license or terms for personal research and local copies (separate from primary-owner verification).
4. **Full-history retrieval & universe checks:** Full-history bulk download vs rate limits, date span, exact contract/roll coverage (including closed commodity ETFs for survivorship), and missing-contract gaps.
5. **Point-in-time & substitute honesty:** Publication timing, exact expiry-switch rules (front vs 2nd-month contract alignment), and plain proxy labels (for example, ETF return minus front-month futures vs true 2nd-month curve carry).
