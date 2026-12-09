# C8 Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Unblock and complete the `C8` leveraged-ETF simulation and after-tax accounting standard (`SPY` + `SSO` only), obtain real-input accounting acceptance, and finish the comparative `70/30` vs `85/15` `SPY`/`SSO` allocation study and `2027-09-30` prospective registration package without waiting on `B5`'s `BIL`, `DTB3`, or `273`-close warm-up blockers.

**Architecture:** Reuse the completed `v24` synthetic shared accounting owner (`src/ggTrader/lab/research_accounting.py`, `research_accounting_journal.py`, `research_accounting_caller.py`) and the file-backed ledger primitives (`src/ggTrader/lab/etf_capture.py`, `etf_provider_contract.py`), isolating `C8` from `B5`'s unverified `BIL`/`DTB3`/warm-up gates. Add a dedicated `SPY`/`SSO` provider-to-accounting adapter after verifying a licensed source's raw prices and issuer actions, verify real-input accounting acceptance (Task 5 v2), and run the `C8` benchmark ladder, tax/wash sensitivities, return decomposition, stress panel, and allocation transition study inside a newly scaffolded `research/allocation/sso-allocation-review/` home.

**Tech Stack:** Python 3.12, pandas, Decimal, `pandas_market_calendars`, `ggTrader.lab` file-backed capture and journal modules, pytest via `scripts/run_tests.sh`, Ruff (`ruff check .`, `ruff format --check .`).

**Spec:** [B5 and C8 blocker-resolution design](../specs/2026-12-03-b5-c8-blocker-resolution-design.md); [C8 backlog specification](../../research/candidates/realistic-letf-simulation-and-after-tax-accounting-standard-method.md); preserves prior blocked evidence in [Task 5 v1 blocked decision](../../research/audits/b5-c8-accounting/evidence/2026-12-04-task-5-blocked-decision-v1.md) and supersedes only `C8`'s dependency coupling inside [the combined blocker-resolution plan](2026-12-03-b5-c8-blocker-resolution.md).

## Global Constraints

- Paper trader and cron remain stopped; no live orders, Alpaca broker calls, production-state changes, database bulk loads, collector deployment, push, or merge without explicit owner authorization.
- Free sources first; research paid alternatives read-only and present exact coverage, licensing limits, and price to the owner before any purchase or persistent Tiingo Starter storage (`§1.6(a)` prohibition).
- Preserve all historical books, reports, and verdicts intact (`research/allocation/static-leverage/`, `research/paper-system/tax-lots/code/tax_lots.py`, `A24` historical NO-GO, `2026-12-04-task-5-blocked-decision-v1.md`).
- Scope boundary: this plan covers **`C8` (`SPY`, `SSO`, plus `UPRO` only if verified for `B13`/real-ETF coverage)** and leaves **`B5`** (`BIL`, `DTB3`, `273`-close warm-up, `75/25` comparators) untouched on its own track.
- Label higher-exposure runs (`~1.30x` for `70/30`, `~1.15x` for `85/15`, `~2.0x` for `SSO`) against production `1.0x`; preserve and report plainly any collapse, ruin flag, or SPY underperformance.
- Pin both `--eval-start` and `--eval-end` for every reported comparison; compare against after-tax `SPY` and exposure-matched static comparators on identical dates; never relax missing-evidence stops or backdate a prospective start past `2027-09-30` scoring end.
- Keep shared engine/adapter code in `src/ggTrader/lab/` and study-specific drivers/tests in `research/allocation/sso-allocation-review/code/`; import rules (`tests/utils/test_import_rules.py`, `tests/utils/test_study_surface.py`) must pass cleanly.
- Run all tests only through `scripts/run_tests.sh` (using `--full` before merge); update `docs/roadmap.md`, `docs/next_steps.md`, `docs/changelog.md`, and this plan in the same commit whenever a step's status changes.

## Review Focus

- **Adjusted-as-raw or split-normalized price leak:** Provider responses where `adjusted` is `True`, omitted, or split-normalized (such as split-restated historical CSV closes) must be rejected before entering the capture ledger or `DurableCaller`.
- **Missing payable date or late tax character leaks into earlier decisions:** Dividend ex-date entitlement, payable-date spendable cash, and annual issuer ICI tax-character revisions must remain separate dated facts; no decision may read a revision whose `published_at_utc` or `observed_at_utc` is after `decision_at`.
- **Same-close look-ahead:** Sizing an order at close `t` using close `t` is forbidden without a verified `~15:50 ET` snapshot; default `C8` diagnostic and prospective schedules must pair prior-close (`t-1`) signals with verified next-session (`t`) execution prices.
- **Omitted zero-cost or unsupported tax-case silent fallback:** Optional transaction costs must fail closed unless explicitly supplied and pinned; real `SSO`/`SPY` runs hitting unsupported `v24` exclusions (ordinary loss carries, refunds, post-entitlement qualified splits, or wash-adjusted entitlement snapshots) must block cleanly without corrupting `DurableCaller` head or journal state.
- **Ledger corruption or retry mismatch:** Interrupted appends, corrupted future blobs, source-pin mismatches, or duplicate economic distribution IDs must leave the journal head unchanged and pass `verify_ledger` before selecting any slice.

---

### Task 1: Resolve `SPY` + `SSO` Data Source & Provenance Gate (C8 Subset of Task 2)

Status: Done (2026-12-09). Owner selected **Option A** (`Massive Stocks Basic` `$0/mo` + `State Street`/`ProShares` issuer supplements) for forward `C8` (`SPY` + `SSO`) through `2027-09-30`; historical `2006-06-21–2026-09-29` execution opens remain unverified/out of scope under Option A. See the [source decision memo](../../../research/audits/b5-c8-programme/2026-12-09-c8-spy-sso-source-decision.md).

Narrow the open [provider and capture contract](../../../research/audits/b5-c8-programme/2026-12-03-prospective-capture-contract.md) strictly to **`SPY` and `SSO`** (raw `open`/`close`, splits, distributions with ex/payable dates, and issuer tax character), obtain an explicit owner decision on the licensed data path, and record an immutable `C8` source specification.

**Files:**
- Modify: `research/audits/b5-c8-programme/2026-12-03-prospective-capture-contract.md` (add scoped `C8 SPY/SSO` source decision appendix; preserve existing `B5` notes)
- Modify: `research/audits/b5-c8-programme/2026-12-04-etf-price-provider-follow-up.md` (add `C8`-scoped read-only comparison of Massive Basic vs EODHD personal vs Tiingo Power for `SPY`/`SSO` only)
- Create: `research/audits/b5-c8-programme/2026-12-09-c8-spy-sso-source-decision.md`
- Test: `tests/lab/test_etf_capture.py`

**Interfaces:**
- Consumes: `src/ggTrader/lab/etf_capture.py` (`capture_raw`, `verify_ledger`, `ledger_pin`, `PublishedRevision`), `src/ggTrader/lab/etf_provider_contract.py` (`raw_tiingo_prices`, `require_payable_date`).
- Produces: `C8DataSpec` fixture/schema contract specifying exact raw price fields, availability cutoff (`decision_at`), issuer action CSV/XLSX provenance (`State Street` SPY workbook SHA-256 `8a300282...`, `ProShares` SSO splits SHA-256 `0b5de5b7...` and `2014–2025` ICI supplements), and owner-approved source tier.

- [x] **Step 1: Read-only review of `SPY`/`SSO` candidate source coverage & licensing gaps** (Done)
  Check public docs (no ingestion, no purchase) for:
  1. **Free prospective-only path:** Massive Stocks Basic (`adjusted=false`, personal-use storage, release timing for a prior-day `t-1` signal and `t+1` open or close, plus dividends and splits endpoints) checked against State Street `SPY` and ProShares `SSO` issuer files where available. Verify whether Massive Basic's 2-year window covers both `2025–2026` prospective warm-up and ongoing `2027-09-30` capture, and confirm `UPRO` (`2009-06` onward) availability notes for `C8` completeness.
  2. **Low-cost historical+prospective path:** EODHD All-World (`$19.99/mo`, personal noncommercial storage permitted, 30+ yr raw OHLC + splits/dividends declaration/record/payment dates) vs Tiingo Power (`$30/mo`, noting `§1.6(b)` delete-on-cancel and `§1.6(c)` no-cross-validation restrictions).
  3. **Reconcile issuer actions for `SPY` (`2006-06-21`–`2026-09-29`) and `SSO` (`2006-06-21`–`2026-09-29`):** Check whether any `SPY` distribution discrepancies exist beyond `BIL` (the 2026-12-05 check showed all 61 `SPY` rows in `2011–2026` matched within `$0.000005`; extend the read-only issuer-to-vendor cross-check back to `2006-06-21` for `SPY` and all `71` `SSO` rows + `4` `SSO` 2:1 splits).

  Result: Current Massive documentation gives 20:15 Eastern for Basic REST. The public
  probes did not supply vendor records for the full reconciliation. The memo records
  the issuer counts, split comparison and remaining checks.

- [x] **Step 2: Write `research/audits/b5-c8-programme/2026-12-09-c8-spy-sso-source-decision.md` and prepare the owner decision gate** (Done)
  Record the exact trade-off table comparing (A) Free prospective-only (`Massive Basic` + issuer supplements for forward `2026–2027-09-30` scoring, leaving `2006–2026` diagnostic unverified for execution opens), vs (B) Paid personal historical+prospective (`EODHD $19.99/mo` or `Tiingo Power $30/mo`), vs (C) Continuing read-only/synthetic verification only. **Stop for owner approval** before purchasing any subscription or ingesting real market bytes into a durable ledger.

- [x] **Step 3: Add provider-contract fixture tests for the `C8` raw price schema in `tests/lab/test_etf_capture.py`** (Done)

```python
def test_c8_provider_contract_rejects_missing_raw_open_or_split_adjusted_close() -> None:
    with pytest.raises(CaptureError, match="raw open and close"):
        raw_tiingo_prices({"open": None, "close": 500.0, "adjusted": False})
    with pytest.raises(CaptureError, match="raw open and close"):
        raw_tiingo_prices({"open": 499.0, "close": 500.0, "adjusted": True})
```

- [x] **Step 4: Run targeted capture tests to verify contract checks pass** (Done)
  Run: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh tests/lab/test_etf_capture.py`
  Result: 51 passed, zero failures. This verifies the synthetic capture contract.

- [x] **Step 5: Update tracking docs and commit Task 1 deliverable** (Done)

```bash
git add research/audits/b5-c8-programme/2026-12-09-c8-spy-sso-source-decision.md \
        research/audits/b5-c8-programme/2026-12-03-prospective-capture-contract.md \
        research/audits/b5-c8-programme/2026-12-04-etf-price-provider-follow-up.md \
        tests/lab/test_etf_capture.py docs/roadmap.md docs/next_steps.md \
        docs/changelog.md docs/superpowers/plans/2026-12-09-c8-completion.md
git commit -m "docs(c8): scope SPY/SSO source decision and provider contract checks"
```

---

### Task 2: Build and Test the Verified `SPY`/`SSO` Capture-to-Accounting Bridge

Implement the missing provider-to-accounting adapter (`Task 4` of the prior plan, scoped to `C8`) linking `ggTrader.lab.etf_capture` + `etf_provider_contract` into `ggTrader.lab.research_accounting_caller.DurableCaller` + `research_accounting_journal`, ensuring every Review Focus invariant fails closed without mutating the retained journal head.

**Files:**
- Create: `src/ggTrader/lab/etf_provider_adapter.py`
- Modify: `src/ggTrader/lab/etf_capture.py` and `etf_provider_contract.py` for scoped coverage and Massive normalization.
- Modify: `src/ggTrader/lab/research_accounting_caller.py` and `research_accounting_journal.py` for preflight and a single atomic session.
- Create: `tests/lab/test_etf_provider_adapter.py`

**Interfaces:**
- Consumes: `verify_ledger`, `read_action_coverage_v1`, `select_revision`, `require_as_of`, `ActionCoverageV1` (`src/ggTrader/lab/etf_capture.py`), `raw_massive_prices`, `require_payable_date` (`src/ggTrader/lab/etf_provider_contract.py`), `DurableCaller` (`src/ggTrader/lab/research_accounting_caller.py`), `research_accounting_journal` (`create`, `read`, `transact`).
- Produces:
  - `VerifiedSessionBundle` (`dataclass(frozen=True)`: `session_date: date`, `decision_at: datetime`, `ledger_pin: dict[str, Any]`, `prices: dict[str, tuple[float, float]]`, `splits: tuple[dict[str, Any], ...]`, `distributions: tuple[dict[str, Any], ...]`, `classifications: tuple[dict[str, Any], ...]`)
  - `resolve_c8_session_bundle(ledger_root: Path, *, expected_pin: dict[str, Any], instruments: tuple[str, ...], session_date: date, decision_at: datetime) -> VerifiedSessionBundle`
  - `apply_c8_session_to_caller(caller: DurableCaller, bundle: VerifiedSessionBundle, commands: list[dict[str, Any]]) -> dict[str, Any]`

- [x] **Step 1: Write failing adapter tests for the bridge in `tests/lab/test_etf_provider_adapter.py`** (Done)

The fixtures cover ledger corruption, interrupted appends, raw price and session validation, dated distributions and classifications, cost validation, split parity, duplicate IDs, and atomic retry.

- [x] **Step 2: Run the new test file to confirm it fails before implementation** (Done)
  Run: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh tests/lab/test_etf_provider_adapter.py`
  Result: collection failed with `ModuleNotFoundError: No module named 'ggTrader.lab.etf_provider_adapter'`.

- [x] **Step 3: Implement `etf_provider_adapter.py` and typed provider parsers in `etf_provider_contract.py`** (Done)
  - Verify full ledger against `expected_pin` (`verify_ledger`) before parsing any record.
  - Enforce `require_as_of` and `select_revision` against `decision_at` so future revisions (`published_at_utc > decision_at` or `observed_at_utc > decision_at`) never enter decision pricing or pre-cutoff entitlements, while remaining eligible for later accounting dates.
  - Validate positive finite raw `open`/`close`, verify split factors (`2.0` forward split parity), bind `source_pin` + `event_id` + `receipt_id` uniqueness, and require explicit nonzero/finite `cost` fields on every trade command passed to `DurableCaller.transact`.
  - Guarantee failed validation raises `CaptureError` or `JournalBlocked` **before** mutating `DurableCaller` state.

- [x] **Step 4: Run adapter, capture, and import-boundary tests** (Done)
  Run: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh tests/lab/test_etf_provider_adapter.py tests/lab/test_etf_capture.py tests/utils/test_import_rules.py`
  Result: 88 targeted tests passed. Ruff lint and formatting checks passed.

- [ ] **Step 5: Independent review of the bridge & commit** (Running)

The first review fixes correct the tax year for January-paid regulated investment company
(RIC) distributions and match issuer revisions to the accounting command's evidence.
Targeted tests cover mandatory settlement evidence, duplicate receipts across journal paths,
manifest version gating, and costed funding and terminal sales. Independent recheck, live
source verification and accounting acceptance remain open.

---

### Task 3: Close Real-Input `v24` Exclusions & Issue `C8` Accounting Acceptance (`Task 5 v2`)

Status: Running. [Task 5 v2](../../../research/audits/b5-c8-accounting/evidence/2026-12-09-c8-task-5-acceptance-v2.md) accepts the C8 accounting mechanics on pinned v25 fixtures. The controller's independent whole-path review is pending. Option A live ledger binding remains open for Tasks 4/5.

Verify whether `C8`'s real `SPY`/`SSO` sequences encounter any of the remaining `v24` exclusions named in [Task 5 v1 blocked decision](../../../research/audits/b5-c8-accounting/evidence/2026-12-04-task-5-blocked-decision-v1.md#L31-L41), extend the manifest to `v25` while preserving `v1`–`v24` replay, and record the supported mechanics at a pinned code revision and fixture hashes. Authentication of the Option A forward ledger remains a separate gate.

**Files:**
- Modify: `src/ggTrader/lab/research_accounting.py`, `src/ggTrader/lab/research_accounting_journal.py`
- Create: `src/ggTrader/lab/research_tax_lots_c8.py` for paired matching over the frozen lot book
- Create: `research/audits/b5-c8-accounting/evidence/2026-12-09-c8-real-action-hand-cases.md`
- Create: `research/audits/b5-c8-accounting/evidence/2026-12-09-c8-task-5-acceptance-v2.md`
- Create: `research/paper-system/tax-lots/code/tests/test_c8_real_path_acceptance.py`

**Interfaces:**
- Consumes: `resolve_c8_session_bundle`, `apply_c8_session_to_caller` (Task 2), `ResearchAccounting` / `research_accounting_journal` (`src/ggTrader/lab/`).
- Produces: Versioned accepted `C8` accounting manifest (`version = 25`) requiring explicit transaction costs (`cost_required=True`) and documenting exact treatment of capital-loss carryforwards, `SSO` 2:1 forward splits across ex-date dividends, and same-symbol vs cross-symbol `SPY`/`SSO` wash-sale mode (`wash_scope: "same_symbol" | "spy_sso_paired"`).

- [x] **Step 1: Audit `v24` exclusions against `SPY` + `SSO` historical/prospective sequences & precommit hand cases** (Done)
  Inspect whether real `SPY`/`SSO` runs trigger: (a) cross-year capital-loss carryforwards (`2008`, `2022` drawdowns followed by gains), (b) an `SSO` 2:1 forward split occurring between a distribution ex-date and payable date, (c) explicit mandatory execution-cost validation (rejecting omitted `cost`), and (d) opening existing-lot transition inputs (for Task 4's `70/30 -> 85/15` existing-lot transition arm). Write precommitted hand figures into `2026-12-09-c8-real-action-hand-cases.md` **before** editing code.

- [x] **Step 2: Write failing tests in `research/paper-system/tax-lots/code/tests/test_c8_real_path_acceptance.py`** (Done)

```python
def test_c8_precommitted_sso_split_and_capital_loss_carry_end_to_end(tmp_path: Path) -> None:
    # Drive precommitted real-shape SPY/SSO fixture through Task 2 adapter -> DurableCaller
    assert terminal_result["final_cash"] == precommitted_final_cash
    assert terminal_result["after_tax_nav_series"][-1] == precommitted_scoring_nav
```

- [x] **Step 3: Run tests to confirm failure, then implement minimal `v25` manifest support if required** (Done)
  Run: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python GGT_TEST_MEM_MAX=4G scripts/run_tests.sh --studies research/paper-system/tax-lots/code/tests/test_c8_real_path_acceptance.py`
  Implement only the gaps needed for `C8` (`cost_required`, `wash_scope` toggle, loss carry / opening transition / split interaction), preserving `v1`–`v24` historical replay unchanged.

- [x] **Step 4: Re-run full accounting & study pin verification** (Done)
  Run:
  - `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python GGT_TEST_MEM_MAX=4G scripts/run_tests.sh --studies research/paper-system/tax-lots/code/tests/ research/audits/b5-c8-accounting/code/`
  - `/home/flynn/ggTrader/.venv/bin/python scripts/study.py check research/audits/b5-c8-accounting`
  - `/home/flynn/ggTrader/.venv/bin/python scripts/verify_pins.py --summary`
  Expected: All targeted suites PASS; 0 pin failures.

- [ ] **Step 5: Issue `2026-12-09-c8-task-5-acceptance-v2.md`, obtain independent whole-path review, update docs, and commit** (Running)
  The scoped decision and repository updates are committed. The controller owns the pending independent review. Record the exact implementation commit and real-shape fixture SHA-256 values. For Option A, record prospective-only bounds and the outstanding live ledger binding. Independent whole-path review is assigned to the controller. Update `docs/roadmap.md` and `docs/next_steps.md`.

```bash
git add src/ggTrader/lab/research_accounting.py src/ggTrader/lab/research_accounting_journal.py \
        research/audits/b5-c8-accounting/evidence/2026-12-09-c8-real-action-hand-cases.md \
        research/audits/b5-c8-accounting/evidence/2026-12-09-c8-task-5-acceptance-v2.md \
        research/paper-system/tax-lots/code/tests/test_c8_real_path_acceptance.py \
        docs/roadmap.md docs/next_steps.md
git commit -m "feat(c8): close C8 exclusions and record Task 5 acceptance v2"
```

---

### Task 4: Scaffold `sso-allocation-review` & Run the Complete `C8` Analysis (`Task 6`)

Status: Done (2026-12-09), fixture scope. The offline benchmark and transition
ladder reconciled through v25. Option A leaves 2006-06-21–2026-09-29 real
execution opens, matched market-on-close inputs and the observed covariance
comparison blocked. The [study and fixture report](../../../research/allocation/sso-allocation-review/2026-12-09-sso-allocation-review.md)
remain open for Task 5 registration and the proposed 2027-09-30 scoring end.

The drawdown review fix counts opening wealth as a possible peak. Both initial-loss
regression cases passed, and the refreshed JSON reproduced all 68 fixture results.

Create the dedicated study folder `research/allocation/sso-allocation-review/` via `scripts/study.py new`, implement the full `C8` benchmark ladder, return decomposition, stress panel, wash/cost/tax sensitivity, and `70/30` vs `85/15` (fresh-cash + existing-lot transition) comparison through the accepted Task 2–3 pipeline, and run the labeled historical diagnostic (if Task 1 cleared historical data) plus synthetic-to-real Bianchi–Goldberg covariance verification.

**Files:**
- Create (via `scripts/study.py new`): `research/allocation/sso-allocation-review/` (`README.md`, `study.toml`, `2026-12-09-sso-allocation-review-brief.md`, `code/run.py`, `code/metrics.py`, `code/tests/test_sso_allocation_review.py`, `2026-12-09-sso-allocation-review.md`, raw `_*.json` artifacts)

**Interfaces:**
- Consumes: `resolve_c8_session_bundle`, `apply_c8_session_to_caller` (Task 2), accepted accounting path (Task 3), `ggTrader.engine.stats` (`252` bars/yr).
- Produces: Provenance-bearing JSON outputs and final study report matching [the report template](../../../research/TEMPLATE-research-report.md).

- [x] **Step 1: Scaffold the study folder cleanly**
  Run: `/home/flynn/ggTrader/.venv/bin/python scripts/study.py new allocation sso-allocation-review --kind prospective --placement 7 --date 2026-12-09`
  Edit `2026-12-09-sso-allocation-review-brief.md` to freeze all `C8` parameters **before** opening/scoring data:
  - Arms: `SPY` (`1.0x`), `70/30 SPY/SSO` (`~1.30x`, `22–38%` SSO band), `85/15 SPY/SSO` (`~1.15x`, `7–23%` SSO band), static `1.25x`, `1.50x`, `100% SSO` (`~2.0x`), plus separate illustrative existing-lot `70/30 -> 85/15` transition vs `70/30` no-transition control. Label all leveraged arms against production `1.0x` and record the advisory monthly/annual review wording mismatch.
  - Execution & taxes: prior-close (`t-1`) signal → next-open (`t`) fill (plus matched MOC sensitivity where licensed), explicit per-share spread/fee costs, federal rates `24%/15%` and top-bracket `40.8%/23.8%`, same-symbol vs `SPY`/`SSO` paired wash-sale toggle, terminal actual-lot vs provisional-scoring close separation.
  - Decomposition & stress windows: gross leveraged return vs fund expense + financing drag + trading costs + taxes; stress metrics (max drawdown, switches, realized ST gains, recovery days, gap vs static comparator) for `2008`, `2011`, `2015–16`, `2020`, `2022` (plus labeled synthetic `1993–2006` / `2000–02` and Bianchi–Goldberg covariance gap if synthetic series is audited).

- [x] **Step 2: Write study unit & parity tests in `research/allocation/sso-allocation-review/code/tests/test_sso_allocation_review.py`**

```python
pytestmark = pytest.mark.study

def test_c8_benchmark_ladder_transition_and_decomposition_invariants(tmp_path: Path) -> None:
    # Verify:
    # 1. Existing-lot 70/30->85/15 transition funds tax cleanly from portfolio cash vs no-transition control
    # 2. Return decomposition sums identically (gross - fees/financing - costs - taxes == net after-tax wealth diff)
    # 3. Missing session input or leaked t-day close signal aborts without partial output
    ...
```

- [x] **Step 3: Run tests to verify failure, then implement `code/metrics.py` and `code/run.py` using `ggTrader.utils.study.bootstrap(__file__)`**
  Run failing test: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh --studies research/allocation/sso-allocation-review/code/tests/test_sso_allocation_review.py`
  Implement the `C8` runner calling only Task 2–3's accepted `DurableCaller` path (`load` / `resolve_c8_session_bundle` / `apply_c8_session_to_caller`), saving raw JSON provenance, and outputting all stress windows and failed checks plainly.

- [x] **Step 4: Run verification tests and (if Task 1 cleared verified historical inputs) execute the labeled historical diagnostic**
  Run study checks:
  - `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh --studies research/allocation/sso-allocation-review/code/tests/`
  - `/home/flynn/ggTrader/.venv/bin/python scripts/study.py check research/allocation/sso-allocation-review`
  Use `scripts/run_capped.sh` for the deterministic offline fixture selected under Option A. A historical diagnostic remains conditional on verified inputs. Run with `--eval-start` and `--eval-end` pinned; write results plainly into `2026-12-09-sso-allocation-review.md` (labeling the fixtures and blocked evidence and preserving `A24`'s historical NO-GO).

- [x] **Step 5: Close study pins (if diagnostic completed) or record prospective-only readiness, and commit**

```bash
git add research/allocation/sso-allocation-review/
git commit -m "feat(c8): add sso-allocation-review study and C8 verification outputs"
```

---

### Task 5: Prospective Registration Package, Repo-Wide Gates, Two-Vendor Reviews & Doc Reconciliation (`Task 8`)

Prepare the timestamped prospective `C8` / `SPY`–`SSO` registration brief for `2027-09-30` scoring (without activating collection or placing orders), run full repo validation, obtain two independent reviews from different vendors, and synchronize all roadmap/next-steps/changelog/snapshot records.

**Files:**
- Create: `research/allocation/sso-allocation-review/2026-12-09-prospective-registration-proposal.md`
- Modify: `docs/roadmap.md`, `docs/next_steps.md`, `docs/changelog.md`, `research/RESEARCH_SNAPSHOT.md`, `research/RESEARCH_INDEX.md`, `docs/superpowers/plans/2026-12-03-b5-c8-blocker-resolution.md` (cross-reference `C8` completion cleanly while leaving `B5` items intact)

**Interfaces:**
- Consumes: Verified study outputs from Task 4, Task 1 source pin, Task 3 acceptance v2.
- Produces: Ready-for-owner-approval prospective registration proposal (`2027-09-30` scoring end + post-settlement terminal accounting date) and two-vendor review record.

- [ ] **Step 1: Draft the prospective registration proposal (`2026-12-09-prospective-registration-proposal.md`)**
  Fix proposed prospective start (strictly after registration approval + verified provider ledger initialization), `2027-09-30` scoring end, later terminal settlement window for late-year dividends/classifications/wash periods, exact `DurableCaller` + ledger pin requirements, and separate owner decision items (never auto-registering or starting paper trading).

- [ ] **Step 2: Run full repository validation gates**
  Run serially via the capped runner:
  - `/home/flynn/ggTrader/.venv/bin/ruff check . && /home/flynn/ggTrader/.venv/bin/ruff format --check .`
  - `/home/flynn/ggTrader/.venv/bin/python scripts/verify_pins.py --summary`
  - `/home/flynn/ggTrader/.venv/bin/python scripts/candidate_contents.py --check`
  - `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh --full`
  Expected: `ruff`, pins, candidate contents, and `--full` test tier all PASS with 0 failures or skipped assertions.

- [ ] **Step 3: Obtain two independent vendor reviews**
  Dispatch two independent reviews (from different model vendors, per `AGENTS.md` and `~/docs/MODEL_STRATEGY.md`) inspecting the full diff across Tasks 2–5, raw JSON reconciliation, and documentation consistency; resolve any findings and re-run affected tests if code changed.

- [ ] **Step 4: Reconcile docs & regenerate `research/RESEARCH_SNAPSHOT.md`**
  Update `docs/roadmap.md`, `docs/next_steps.md` (recording `C8` completion status and remaining `B5`-only blockers plus open owner decisions for prospective registration), `docs/changelog.md`, `research/WEB_RESEARCH_CANDIDATES.md` + `python scripts/candidate_contents.py --write` (if `C8` moves from `untriaged` to `resolved` / `built`), and regenerate `research/RESEARCH_SNAPSHOT.md`. Read `docs/roadmap.md` and `docs/next_steps.md` once before finishing to verify zero mismatch.

- [ ] **Step 5: Final commit (awaiting owner word before any push or registration activation)**

```bash
git add docs/roadmap.md docs/next_steps.md docs/changelog.md \
        docs/superpowers/plans/2026-12-03-b5-c8-blocker-resolution.md \
        research/allocation/sso-allocation-review/ \
        research/RESEARCH_SNAPSHOT.md research/RESEARCH_INDEX.md \
        research/WEB_RESEARCH_CANDIDATES.md
git commit -m "docs(c8): complete C8 analysis, prospective proposal, and doc sync"
```

---

## Self-Review

- **Spec coverage:** Covers `B5` decoupling (Global Constraints), `A` historical source & `B` prospective capture (`Task 1`–`Task 2`), `C` real-input accounting acceptance & `v24` exclusions (`Task 3`), `D` benchmark ladder (`SPY`, `70/30`, `85/15`, `1.25x`/`1.5x`/`SSO`, existing-lot transition vs control), decomposition, stress panel, wash/cost sensitivity, synthetic-vs-real Bianchi–Goldberg check (`Task 4`), and prospective `2027-09-30` registration prep + two-vendor review + doc sync (`Task 5`).
- **Step scan:** Every step specifies exact files, concrete commands, or unambiguous signatures/test assertions (`TBD`-free).
- **Type consistency:** `VerifiedSessionBundle`, `resolve_c8_session_bundle`, and `apply_c8_session_to_caller` use identical names and argument signatures across Task 2, Task 3, and Task 4.
- **Review Focus:** All 5 uncovered failure modes (adjusted-as-raw leak, missing payable / future tax revision leak, same-close look-ahead, omitted zero-cost / `v24` exclusion crash, corrupted blob / duplicate ID head safety) are mapped directly to Tasks 1–4 test steps.
