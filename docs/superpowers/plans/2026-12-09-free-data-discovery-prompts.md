# Free Data Discovery Prompt Suite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and calibrate a Hybrid C -> B free public data-discovery workflow (`scripts/calibrate_data_discovery.py` plus four focused prompts under `research/prompts/`) to unblock the four open non-crypto data families in `research/WEB_RESEARCH_CANDIDATES.md`.

**Architecture:** First run a read-only native-catalog calibration script (`scripts/calibrate_data_discovery.py`) that probes Kaggle CLI, DataCite, Hugging Face Datasets, FRASER H.15, SF Fed event-study data, SEC Form N-PORT, and EIA daily futures metadata—anchored by a blind rediscovery test of the project's known Kaggle CRSP release without using its URL—and record observed hits/queries in `research/programme/2026-12-09-data-discovery-calibration.md`. Then write four focused, portable modular prompt files under `research/prompts/` (one per blocked data family) enforced by unit tests in `tests/`.

**Tech Stack:** Python 3, stdlib (`argparse`, `json`, `pathlib`, `re`, `subprocess`, `urllib.request`), `kaggle` CLI (`/home/flynn/.local/bin/kaggle`), `pytest` (`scripts/run_tests.sh`), Ruff.

**Spec:** [2026-12-09-free-data-discovery-prompts-design.md](../specs/2026-12-09-free-data-discovery-prompts-design.md)

## Global Constraints

- Free sources only: no purchase, subscription, paid API tier, or payment-card trial; no scraping or rate-limit circumvention forbidden by source terms.
- No mega-prompts covering multiple data families in one prompt.
- Crypto stays parked and excluded from the prompt suite (US equities, ETFs, macro/credit, commodities, and FX only).
- Prompt bodies must stay portable plain text: no local filesystem paths, no private account details, no secrets.
- Keep `research/prompts/data-gaps-free-sources-prompt.md` untouched as historical provenance.
- Calibration probes must fetch metadata/listings only (zero multi-GB downloads, zero database writes).
- Code must follow PEP 8, 100-character lines, type annotations on every argument and return value, Google-style docstrings, alphabetized stdlib/third-party/local imports, `main()` + `argparse` + `--help` for scripts, `ruff check .`, and `scripts/run_tests.sh` (never bare `pytest`).

## Review Focus

- **Mega-prompt or missing usable gate:** A prompt accidentally asks across multiple data families or drops one of the 5 mandatory Usable Gate items (catalog + query, versioned file/endpoint + field sample, upstream license/permission, full-history retrieval path + exit/reuse coverage, point-in-time/substitute label). Pinned in `tests/test_discovery_prompts.py`.
- **Unportable prompt leakage or legacy traps:** A prompt contains `/home/flynn`, secret patterns, crypto terms, or repeats the 2026-11-28 exclusion bugs (`"do not need any of these again"`, `"primary sources only"`). Pinned in `tests/test_discovery_prompts.py`.
- **Missing backlog prerequisite checks:** Equity micro-data prompt omits `#7` PERMNO-overlap-before-ticker-map, or ETF prompt omits `A6` disputed-paper-reading resolution before flow collection. Pinned in `tests/test_discovery_prompts.py`.
- **Calibration script fails offline or attempts bulk downloads:** `scripts/calibrate_data_discovery.py` crashes on missing CLI, non-zero exit, HTTP timeout, or malformed JSON, or invokes `kaggle datasets download`. Pinned in `tests/test_calibrate_data_discovery.py`.
- **Blind Kaggle calibration check gives false pass:** `evaluate_blind_kaggle_hit` passes on unrelated datasets instead of requiring CRSP-matching dataset/file evidence without relying on a hardcoded URL. Pinned in `tests/test_calibrate_data_discovery.py`.

---

### Task 1: Native-Catalog Calibration Script & Blind Rediscovery Pass

**Files:**
- Create: `scripts/calibrate_data_discovery.py`
- Test: `tests/test_calibrate_data_discovery.py`
- Create (generated calibration log): `research/programme/2026-12-09-data-discovery-calibration.md`

**Interfaces:**
- Produces in `scripts/calibrate_data_discovery.py`:
  - `ProbeResult` dataclass (`channel: str`, `query: str`, `ok: bool`, `summary: str`, `hits: list[dict[str, str]]`, `error: str | None = None`)
  - `probe_kaggle_datasets(query: str, max_results: int = 10) -> ProbeResult`
  - `probe_kaggle_files(dataset_ref: str) -> ProbeResult`
  - `evaluate_blind_kaggle_hit(hits: list[dict[str, str]], files: list[str]) -> bool`
  - `probe_datacite(query: str, rows: int = 5) -> ProbeResult`
  - `probe_huggingface_datasets(query: str, limit: int = 10) -> ProbeResult`
  - `probe_http_endpoint(channel: str, url: str, timeout: float = 15.0) -> ProbeResult`
  - `run_calibration(output_path: Path | None = None) -> list[ProbeResult]`
  - `main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Write the failing unit tests in `tests/test_calibrate_data_discovery.py`**

```python
from pathlib import Path
from unittest.mock import patch

import scripts.calibrate_data_discovery as cal


def test_evaluate_blind_kaggle_hit_matches_crsp_fields() -> None:
    hits = [{"ref": "user/us-stocks-crsp", "title": "CRSP US Daily 1968-2024"}]
    files = ["CRSP.parquet", "DSENAMES.csv"]
    assert cal.evaluate_blind_kaggle_hit(hits, files) is True


def test_evaluate_blind_kaggle_hit_rejects_unrelated_hits() -> None:
    hits = [{"ref": "user/sp500-news", "title": "S&P 500 Headlines"}]
    files = ["news.csv"]
    assert cal.evaluate_blind_kaggle_hit(hits, files) is False


def test_probe_kaggle_datasets_parses_csv_and_never_downloads() -> None:
    csv_out = "ref,title,size,lastUpdated,downloadCount,voteCount,usabilityRating\n"
    csv_out += "owner/crsp-data,CRSP Daily,1GB,2025-01-01,100,10,1.0\n"
    with patch("scripts.calibrate_data_discovery.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = csv_out
        mock_run.return_value.stderr = ""
        res = cal.probe_kaggle_datasets("PERMNO DLRET")
    cmd = mock_run.call_args.args[0]
    assert "download" not in cmd
    assert res.ok is True
    assert res.hits[0]["ref"] == "owner/crsp-data"


def test_probe_kaggle_handles_missing_cli() -> None:
    with patch("scripts.calibrate_data_discovery.subprocess.run", side_effect=FileNotFoundError):
        res = cal.probe_kaggle_datasets("CRSP.parquet")
    assert res.ok is False
    assert res.error is not None


def test_probe_http_endpoint_handles_network_error(tmp_path: Path) -> None:
    with patch("scripts.calibrate_data_discovery.urllib.request.urlopen", side_effect=OSError("down")):
        res = cal.probe_http_endpoint("eia-wti", "https://example.invalid")
    assert res.ok is False
    assert "down" in (res.error or "")
```

- [ ] **Step 2: Run the failing tests via `scripts/run_tests.sh`**

Run: `scripts/run_tests.sh tests/test_calibrate_data_discovery.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.calibrate_data_discovery'`.

- [ ] **Step 3: Implement `scripts/calibrate_data_discovery.py`**

Implement read-only metadata probes with `kaggle datasets list -s <query> --csv`, `kaggle datasets files <ref> --csv`, DataCite REST API (`https://api.datacite.org/dois`), Hugging Face Hub API (`https://huggingface.co/api/datasets`), and HTTP `HEAD`/status-plus-title checks for FRASER H.15, SF Fed event database, SEC Form N-PORT data sets, and EIA daily futures (`https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm`). Log errors and continue on recoverable failures; write a clean Markdown summary when `--output` is passed; support `--help` and `--dry-run`. Never invoke `kaggle datasets download`.

- [ ] **Step 4: Run tests and Ruff checks**

Run: `scripts/run_tests.sh tests/test_calibrate_data_discovery.py -q && ruff check scripts/calibrate_data_discovery.py tests/test_calibrate_data_discovery.py`
Expected: PASS (all tests pass, zero Ruff errors).

- [ ] **Step 5: Run live Stage 1 calibration pass and inspect results**

Run: `python3 scripts/calibrate_data_discovery.py --output research/programme/2026-12-09-data-discovery-calibration.md`
Inspect `research/programme/2026-12-09-data-discovery-calibration.md` to confirm:
1. Whether blind Kaggle queries (`PERMNO DLRET`, `DSENAMES NAMEDT NAMEENDT`, `CRSP.parquet`) recovered the known CRSP release without its URL, and what new queries/channels succeeded.
2. Which exact search terms and channel endpoints succeeded for DataCite, Hugging Face, FRASER H.15, SF Fed, SEC N-PORT, and EIA WTI futures.

- [ ] **Step 6: Commit**

```bash
git add scripts/calibrate_data_discovery.py tests/test_calibrate_data_discovery.py research/programme/2026-12-09-data-discovery-calibration.md
git commit -m "feat: add native-catalog calibration probe and baseline log"
```

---

### Task 2: Four Focused Modular Prompts (`research/prompts/`) + Structural Tests

**Files:**
- Test: `tests/test_discovery_prompts.py`
- Create: `research/prompts/free-data-equity-micro-prompt.md`
- Create: `research/prompts/free-data-macro-vintages-prompt.md`
- Create: `research/prompts/free-data-futures-fx-prompt.md`
- Create: `research/prompts/free-data-etf-attention-prompt.md`

**Interfaces:**
- Consumes: Winning catalog names and query patterns logged in `research/programme/2026-12-09-data-discovery-calibration.md`.
- Produces: Four standalone, portable plain-text research prompts under `research/prompts/`, each covering one data family from the spec, plus `tests/test_discovery_prompts.py` validating all invariants.

- [ ] **Step 1: Write the failing prompt-validation tests in `tests/test_discovery_prompts.py`**

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = ROOT / "research" / "prompts"

FAMILY_PROMPTS = (
    "free-data-equity-micro-prompt.md",
    "free-data-macro-vintages-prompt.md",
    "free-data-futures-fx-prompt.md",
    "free-data-etf-attention-prompt.md",
)


def test_all_four_family_prompts_exist_and_are_portable() -> None:
    for name in FAMILY_PROMPTS:
        path = PROMPTS_DIR / name
        assert path.is_file(), f"Missing {name}"
        text = path.read_text(encoding="utf-8")
        lower = text.lower()
        assert "/home/flynn" not in text
        assert "apca_api_key" not in lower
        assert "i do not need any of these again" not in lower
        assert "prefer primary sources" not in lower
        assert "crypto" not in lower or "exclude crypto" in lower


def test_prompts_enforce_usable_gate_and_channels() -> None:
    required_terms = (
        "kaggle",
        "hugging face",
        "dataverse",
        "zenodo",
        "license",
        "sample",
        "point-in-time",
        "proxy",
    )
    for name in FAMILY_PROMPTS:
        lower = (PROMPTS_DIR / name).read_text(encoding="utf-8").lower()
        for term in required_terms:
            assert term in lower, f"{name} missing required term {term!r}"


def test_prompts_are_single_family_and_keep_prerequisites() -> None:
    equity = (PROMPTS_DIR / "free-data-equity-micro-prompt.md").read_text(encoding="utf-8").lower()
    assert "permno" in equity
    assert "delist" in equity
    assert "second-month" not in equity

    macro = (PROMPTS_DIR / "free-data-macro-vintages-prompt.md").read_text(encoding="utf-8").lower()
    assert "excess bond premium" in macro
    assert "vix3m" in macro

    futures = (PROMPTS_DIR / "free-data-futures-fx-prompt.md").read_text(encoding="utf-8").lower()
    assert "second-month" in futures or "2nd-month" in futures
    assert "eia" in futures

    etf = (PROMPTS_DIR / "free-data-etf-attention-prompt.md").read_text(encoding="utf-8").lower()
    assert "n-port" in etf
    assert "disputed" in etf or "direction" in etf
```

- [ ] **Step 2: Run the failing tests via `scripts/run_tests.sh`**

Run: `scripts/run_tests.sh tests/test_discovery_prompts.py -q`
Expected: FAIL with `AssertionError: Missing free-data-equity-micro-prompt.md`.

- [ ] **Step 3: Draft the four modular prompt files under `research/prompts/`**

Using the Stage 1 calibration findings from `research/programme/2026-12-09-data-discovery-calibration.md`, author each file with a short header (date, usage note for `~/scripts/research` or web deep research, "Exclude crypto") followed by a portable `---` prompt body containing:
- **Baseline to extend (not suppress):** exact fields/dates already held and the specific missing fields needed.
- **Target channels:** Kaggle (field/filename queries), Hugging Face Datasets/MCP, Harvard Dataverse, Zenodo, Figshare, OSF, DataCite / AEA openICPSR (`"<paper title>" replication`), GitHub Releases / `awesome-quant`, BigQuery/AWS Open Data, MCP registries, plus family-specific regulatory/central-bank feeds (e.g. SEC N-PORT, FRASER H.15, SF Fed, EIA).
- **Mandatory 5-part "Usable" Gate + negative-result logging:** every hit must report catalog + exact query, versioned URL + observed field sample, upstream license/rights for local use (tagged separately from primary verification), full-history retrieval path + survivorship/reuse coverage, and point-in-time/revision status + explicit proxy label; also log searched catalogs that returned zero usable hits.
- **Backlog prerequisites:** explicit check in `free-data-equity-micro-prompt.md` to confirm direct PERMNO overlap before ticker mapping (`#7`), and in `free-data-etf-attention-prompt.md` noting the prerequisite paper check (`A6`) and avoiding Google Trends scraping/IP rotation (`#8`).

Verify `git diff research/prompts/data-gaps-free-sources-prompt.md` is empty.

- [ ] **Step 4: Run tests and Ruff**

Run: `scripts/run_tests.sh tests/test_discovery_prompts.py -q && ruff check tests/test_discovery_prompts.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add research/prompts/free-data-*-prompt.md tests/test_discovery_prompts.py
git commit -m "docs(research): add four calibrated modular free-data discovery prompts"
```

---

### Task 3: Changelog Upkeep & Full Fast-Tier Verification

**Files:**
- Modify: `docs/changelog.md` (prepend dated entry at top)

**Interfaces:**
- Consumes: File paths and calibration outcome from Tasks 1–2.
- Produces: Dated `docs/changelog.md` entry summarizing the calibration run and modular prompt suite.

- [ ] **Step 1: Update `docs/changelog.md`**

Add a concise dated entry (`## 2026-12-09 (free-data discovery calibration and modular prompts)`) summarizing the Hybrid C -> B design, the Stage 1 blind Kaggle rediscovery + native-catalog calibration outcome (citing `research/programme/2026-12-09-data-discovery-calibration.md`), and the four modular prompts in `research/prompts/`.

- [ ] **Step 2: Verify formatting, linting, and fast test tier**

Run:
```bash
ruff check .
ruff format --check scripts/calibrate_data_discovery.py tests/test_calibrate_data_discovery.py tests/test_discovery_prompts.py
scripts/run_tests.sh --fast
```
Expected: All commands exit 0 with zero failures.

- [ ] **Step 3: Commit**

```bash
git add docs/changelog.md
git commit -m "docs: record free-data discovery calibration and prompt suite in changelog"
```

---

## Self-Review Checklist

- **Spec coverage:** Stage 1 native-catalog calibration with blind Kaggle test -> Task 1; Stage 2 four modular family prompts with extend-not-suppress baseline, usable gate, crypto exclusion, and backlog prerequisites -> Task 2; provenance preservation of `data-gaps-free-sources-prompt.md` + changelog upkeep -> Tasks 2 & 3.
- **Step scan:** Every step specifies exact file paths, function signatures, test assertions, or verification commands.
- **Type consistency:** `ProbeResult`, `probe_kaggle_datasets`, `probe_kaggle_files`, `evaluate_blind_kaggle_hit`, `probe_http_endpoint` match across Task 1 interface block, tests, and implementation step.
- **Review Focus coverage:** All 5 Review Focus items map directly to assertions in `tests/test_calibrate_data_discovery.py` and `tests/test_discovery_prompts.py`.
- **Proportion:** Concise 3-task plan proportionate to the 105-line design spec.
