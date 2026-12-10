# Free Data Discovery Prompt Suite (Hybrid C -> B) — Design

**Date:** 2026-12-09
**Status:** Approved 2026-12-09
**Size:** Small change (prompt suite and calibration procedure under `research/prompts/`; no `src/`, database, or production changes)

---

## 1. Intent and Why

Previous data-discovery searches missed public dataset troves such as Kaggle (where the owner manually found CRSP-style equity data loaded on 2026-11-23). Reading [data-gaps-free-sources-prompt.md](../../research/prompts/data-gaps-free-sources-prompt.md), [data-gaps-free-sources-2026-11-28.md](../../research/programme/data-gaps-free-sources-2026-11-28.md), and [WEB_RESEARCH_CANDIDATES.md](../../research/WEB_RESEARCH_CANDIDATES.md) showed why:
- The 2026-11-28 prompt explicitly excluded the Kaggle holdings (*"I do not need any of these again"*) and only mentioned Kaggle under *post-2024* prices.
- It packed six broad gaps and five papers into one mega-prompt, causing searches to converge on familiar retail APIs and regulator pages.
- Strict *"primary sources only"* synthesis rules filtered out community/academic mirrors instead of surfacing them with separate provenance and license flags.

The goal is a repeatable, calibrated discovery workflow that finds **usable** free public datasets, bulk archives, REST APIs, Python libraries, and MCPs to unblock open non-crypto candidates in [WEB_RESEARCH_CANDIDATES.md](../../research/WEB_RESEARCH_CANDIDATES.md).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Uncover free, publicly accessible historical datasets and live/incremental tools across four blocked non-crypto data families:
  1. **Equity micro-data & dead stocks:** `PERMNO`/CUSIP/ticker histories, analyst EPS consensus revisions (`#2`), option chains & IV (`#14`), borrow fees / classified short trades (`#3`, `#5`), daily volume, and delisting outcomes.
  2. **Point-in-time macro & credit vintages:** release-dated Excess Bond Premium (`B7`), HY OAS & ANFCI vintages (`B12`), EM macro predictors (`A19`), dated Fed H.15 / bill rates (`B5`), `VIX3M` (`B6`), and SF Fed FOMC surprises (`B2`).
  3. **Futures curves & commodity/FX histories:** nearest and second-month contract settlements (`A2`, `A4`, `A20`) and G10/EM short rates (`A21`).
  4. **ETF flows, NAVs/fair value & attention proxies:** fund subscriptions/redemptions (`A6`), bond ETF NAVs/trades (`B3`), and non-blocked retail-attention proxies (`#8`).
- Calibrate search against **native catalog queries** (not just web search `site:` snippets) before fanning out.
- Enforce concrete *"usable"* evidence gates so every candidate source reports real columns, rights, retrieval path, and biases before engineering time is spent.

### Non-Goals
- No mega-prompts covering all data needs in one run.
- No database writes, automated bulk downloads, or strategy backtests inside this prompt-design task.
- No paid tiers, subscriptions, or payment-card trials.
- No scraping or rate-limit circumvention forbidden by source terms.

### Anti-Goals
- Producing another polished list of familiar retail API homepages (Polygon/Massive, Alpha Vantage, Tiingo) with no verified downloadable files.
- Treating a mirror with unknown rights, a code-only replication repo, or a snapshot-only API as closing a historical blocker.
- Hunting data for a candidate whose prerequisite backlog `Next` check is unresolved (e.g., testing direct `PERMNO` overlap for `#7`, or resolving the disputed paper reading for `A6`, before fetching histories).

---

## 3. Approaches Considered

1. **Approach A — One "source-channel first" mega-prompt:** Update the single 2026-11-28 prompt to list dataset hubs and all four data families. *Rejected:* deep-research runs hit search-budget limits and stay shallow.
2. **Approach B — Four modular data-family prompts:** Split by data family and run separately. *Partial:* deeper per family, but uncalibrated family prompts can still return four link catalogs with zero verified files.
3. **Approach C — Live `site:` recon first, then targeted prompt:** Test web `site:` hits first to see what is indexed. *Partial:* web search engines only expose what they happen to index and miss native catalog search (Kaggle file schemas, Hugging Face datasets, DataCite/openICPSR DOIs).
4. **Chosen: Hybrid C -> B (Calibrated Native-Catalog Recon, then Modular Family Prompts):**
   - **Stage 1 (Calibrated C):** Run a short native-catalog calibration pass using direct catalog search (Kaggle CLI/catalog queries such as `PERMNO DLRET`, `DSENAMES NAMEDT NAMEENDT`, `CRSP.parquet`; Hugging Face dataset search; DataCite & AEA openICPSR via `"<paper title>" replication`; plus targeted regulatory/Fed archives such as FRASER H.15, SF Fed event database, SEC Form N-PORT, and EIA daily futures). **Calibration gate:** verify the workflow can independently recover the known Kaggle CRSP release from field names/subject terms without its URL, then ask what *new* missing fields any hit adds.
   - **Stage 2 (Modular B):** Four short, single-family prompts (one file each under `research/prompts/`), tuned with the winning query patterns from Stage 1 and compatible with both `~/scripts/research` and manual web deep-research tools.

---

## 4. Key Calls Made in This Draft (Owner to Confirm)

- **Crypto stays parked *(default call)*:** Excluded from this prompt suite per [WEB_RESEARCH_CANDIDATES.md](../../research/WEB_RESEARCH_CANDIDATES.md) scope; only non-crypto US equities, ETFs, macro/credit, commodities, and FX are included.
- **Both bulk archives and MCP/API tools in scope *(default call)*:** Each family prompt covers downloadable historical datasets (Kaggle, Hugging Face, Harvard Dataverse, Zenodo, Figshare, OSF, Mendeley Data, GitHub Releases, BigQuery/AWS Open Data, central-bank/exchange archives) *and* active APIs, Python packages, and MCP servers, counting each underlying dataset once across mirrors.
- **Keep existing holdings explicitly tagged as "baseline to extend, not suppress" *(default call)*:** Instead of *"do not mention these again,"* tell searchers what fields our existing CRSP/Yahoo/Alpaca/EDGAR/GKX/OSAP holdings *lack* (e.g., daily volume, delisting payouts, EPS revisions, options IV, futures 2nd-month curves, release-dated macro vintages) so useful supersets/companions on the same platforms are not hidden.
- **Mandatory "Usable" Gate in every prompt *(from Astra's 2nd opinion)*:** Every reported source must include:
  1. Catalog searched + exact query used (so dead/empty searches are logged, not hidden).
  2. Versioned file/endpoint URL, format, and an observed sample of actual columns/fields.
  3. Explicit upstream license/permission status for local research copies (kept separate from primary-owner verification).
  4. Full-history retrieval path (bulk download vs rate-limited paging) and date/universe coverage (including dead stocks, ticker reuse, and closed funds).
  5. Point-in-time timestamp / revision status and plain labeling of any proxy/substitute (e.g., last trade vs payout, short volume vs borrow fee, AUM change vs net flow).

---

## 5. What Is Left to the Builder

Once this design is approved:
1. Create a short implementation plan via `writing-plans`.
2. Build and run the Stage 1 native-catalog calibration script/check (verify recovery of the known Kaggle CRSP release without URL, and log hit/miss patterns on DataCite, openICPSR, Hugging Face, FRASER, SF Fed, N-PORT, and EIA).
3. Draft the four focused modular prompt files under `research/prompts/` (portable plain text matching `data-gaps-free-sources-prompt.md` conventions, with no private account details or local file paths inside the prompt bodies) and link them cleanly.
4. Keep [data-gaps-free-sources-prompt.md](../../research/prompts/data-gaps-free-sources-prompt.md) intact as historical provenance.
