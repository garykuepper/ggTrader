# B5 Volatility Overlay Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the offline `B5` (`SPY + BIL`) volatility-overlay build, `v26` running-journal accounting acceptance, three-arm fixture study, `2027-09-30` prospective registration proposal, and two-vendor review at `$0/month` market data cost.

**Architecture:** Extend `src/ggTrader/lab/research_accounting.py` and `research_accounting_journal.py` with manifest `version = 26` (preserving `v1–v25` replay untouched) to support dynamic covered actions, Dec 31 `assess_year` + Jan morning `settle_tax`, wash-driven `tax_adjustment` settlement, late-observed ordinary `receive`, `eligible_fraction == 0.0` shortcuts, and pre-sale `scoring_mark`. Generalize `etf_provider_adapter.py` and `etf_provider_contract.py` for `("SPY", "BIL")` with two-cutoff (`09:00 ET` vs `20:30 ET`) causal resolution, then implement the three-arm study runner (`B5 Overlay`, monthly `75/25 SPY/BIL`, `SPY` buy-and-hold) inside `research/allocation/b5-volatility-overlay/code/`.

**Tech Stack:** Python 3.12, `Decimal`, `Fraction`, pandas, `pandas_market_calendars`, `ggTrader.lab` file-backed capture/journal modules, `ggTrader.engine.stats`, pytest via `scripts/run_tests.sh`, Ruff (`ruff check .`, `ruff format --check .`).

**Spec:** [B5 Volatility Overlay Completion Design](../specs/2026-12-09-b5-completion-design.md).

## Global Constraints

- `$0/month` market data (`Massive Stocks Basic` + `State Street` supplements only); defer synthetic `DTB3` proxy ledger (keep all 5 counted constructions in B5's family ledger, with `DTB3` entries marked deferred/unrun) and skip paid historical feeds (`EODHD`, `Tiingo Power`, `2011–2026` historical opens).
- Taxable account only; max `1.0x` gross leverage; paper trader and cron remain stopped; no live orders, live Massive ingestion, collector deployment, push, or merge without separate owner authorization.
- Keep `v1–v25` journal replay and C8 `("SPY", "SSO")` artifacts/validation untouched; keep shared engine/adapter code in `src/ggTrader/lab/` and B5 study code in `research/allocation/b5-volatility-overlay/code/`.
- Preserve `prior close → next open` signal-to-open latency (`20:30 ET` cutoff with `09:00 ET` fallback); never introduce a silent full-day lag (`t-1 → t+1`).
- Proposed horizons: `--eval-end 2027-09-30`, terminal accounting cutoff `2028-06-30 23:59:59 America/New_York`; `--eval-start` strictly after separate owner approval and verified ledger initialization.
- Run all tests via `scripts/run_tests.sh` (`--full` before merge); update `docs/roadmap.md`, `docs/next_steps.md`, `docs/changelog.md`, and this plan in the same commit whenever a step's status changes.

## Review Focus

- **Afternoon receipt or ICI classification leaking into morning `09:30 ET` `settle_tax`:** A receipt or classification with `available_at` at `12:00 ET` on day `t` must be excluded from `open_decision_at` (`09:00 ET`), execute only after `fill` and before evening `mark`, and carry any resulting `unpaid_tax` to session `t+1` `09:30 ET` (`Task 4`).
- **Overnight gap-down shortfall during `settle_tax` + netted rebalance:** Pre-frozen sell shares cover `unpaid_tax + 0.5% reserve` at `close_{t-1}`; at `open_t`, if `unpaid_tax <= spendable_cash < unpaid_tax + reserve`, `settle_tax` pays `unpaid_tax` and all buys on `t` are canceled; if `spendable_cash < unpaid_tax`, the session fails closed before mutating `DurableCaller` head (`Task 5`).
- **Corrupted/missing 273-close `SPY` warm-up prefix or NYSE early-close mismatch:** Missing trading sessions, wrong prefix hash, or early-close (`13:00 ET`) availability mismatches abort before sizing (`Task 2`).
- **Unmodeled `BIL` ICI component or fractional split / `cash_in_lieu`:** An unmodeled capital-gain/nondividend component or a split yielding fractional lot shares fails closed before mutating `DurableCaller` head (`Task 3`, `Task 4`).
- **Bare `entitle`/`split` outside verified session bundle in `v26` or `v1–v25` regression:** A `v26` journal with `dynamic_actions=True` rejects bare `entitle`/`split` outside `etf_session` / `c8_session`, while `v1–v25` replay and C8 `("SPY", "SSO")` suites remain unchanged (`Task 3`).

---

### Task 1: Precommit `v26` & `B5` Hand Cases and Amend `B5DataSpec v1`

**Files:**
- Create: `research/audits/b5-c8-accounting/evidence/2026-12-09-b5-v26-hand-cases.md`
- Create: `research/audits/b5-c8-programme/2026-12-09-b5-spy-bil-source-decision.md`
- Modify: `research/audits/b5-c8-programme/2026-12-03-prospective-capture-contract.md`
- Modify: `research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-brief.md`

**Interfaces:**
- Consumes: [B5 Volatility Overlay Completion Design](../specs/2026-12-09-b5-completion-design.md), [2026-12-09-c8-spy-sso-source-decision.md](../../../research/audits/b5-c8-programme/2026-12-09-c8-spy-sso-source-decision.md).
- Produces: Pinned exact arithmetic tables (cases `a`–`h` below) and `B5DataSpec v1` protocol pins consumed by Tasks 2–6.

- [x] **Done — Step 1: Write and hand-verify `2026-12-09-b5-v26-hand-cases.md` before any code edits**
  Compute exact decimal/float hand arithmetic for all eight required cases from Spec §3:
  - **(a) Jan 4 morning sequence:** simultaneous `entitle`, whole-share `split`, morning `observe_ric`/`receive`, `settle_tax`, and netted rebalance `fill` (`2026-12-31` assessed via `assess_year`).
  - **(b) Provisional Dec 31 wash + Jan wash-only `tax_adjustment`:** Dec selling loss inside 30-day window at `assess_year`, Jan replacement `fill` washing the Dec loss (no dividend following), and next-open `settle_tax` clearing `unpaid_tax`.
  - **(c) Dec wash + Jan ICI classification + `BIL` loss/wash funding sale:** Jan `BIL` tax-funding sale realizing `gain < 0` in `year + 1` (and washing against a Dec `BIL` buy) alongside `classify_in_year_ric`.
  - **(d) `eligible_fraction == 0.0` `BIL` distribution + post-entitlement wash:** `BIL` monthly dividend (`ordinary=True`, `eligible_fraction=0.0`) on a recently washed lot classified without waiting `ex_date + 60`, while `SPY` (`eligible_fraction > 0`) still enforces holding-period & wash checks.
  - **(e) Cash-invariant netting & gap-shortfall reserve:** `close_{t-1}` pre-open freeze covering `unpaid_tax + 0.5% reserve`, gap leaving `unpaid_tax <= cash < unpaid_tax + reserve` (tax paid, all buys canceled), and gap leaving `cash < unpaid_tax` (fail-closed).
  - **(f) NYSE early-close (`13:00 ET`) + `09:00 ET` fallback:** signal/sizing using prior session's `t-1` return and split availability cutoff.
  - **(g) Pre-sale `--eval-end` `scoring_mark` vs `settled_terminal_cash`:** `--eval-end` daily `mark` frozen as `scoring_mark` before liquidation costs (`(1 - 0.0005)^2` net proceeds), followed by settlement-only dividend/classification clearing into `settled_terminal_cash`.
  - **(h) Three-arm reconciliation:** identical multi-session path across `B5 Overlay`, monthly `75/25 SPY/BIL`, and `SPY` buy-and-hold with exact `(1 ± 0.0005)^2` cost attribution and `37%/20%` taxes.

- [x] **Done — Step 2: Write `2026-12-09-b5-spy-bil-source-decision.md` and update `2026-12-03-prospective-capture-contract.md` + B5 brief**
  Record Option A-B5 (`$0/mo` Massive Basic + State Street `SPY`/`BIL` supplements), `open_decision_at = 09:00 ET` vs `close_decision_at = 20:30 ET`, two-mode 273-close `SPY` warm-up, fractional-split/`cash_in_lieu` fail-closed boundary, and mark `DTB3` entries deferred in B5's 5-construction ledger.

- [x] **Done — Step 3: Verify pin integrity on precommitted docs**
  Run: `/home/flynn/ggTrader/.venv/bin/python scripts/verify_pins.py --summary`
  Expected: `0` pin failures.

- [x] **Done — Step 4: Commit precommitted hand cases and `B5DataSpec v1` amendment**
```bash
git add research/audits/b5-c8-accounting/evidence/2026-12-09-b5-v26-hand-cases.md \
        research/audits/b5-c8-programme/2026-12-09-b5-spy-bil-source-decision.md \
        research/audits/b5-c8-programme/2026-12-03-prospective-capture-contract.md \
        research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-brief.md
git commit -m "docs(b5): precommit v26 hand cases and B5DataSpec v1 source/timing amendment"
```

---

### Task 2: Update B5 Causal Cutoff, Two-Mode 273-Close Warm-Up, & Split-Cutoff Rules

**Files:**
- Modify: `research/allocation/b5-volatility-overlay/code/volatility_signal.py:1-114`
- Modify: `research/allocation/b5-volatility-overlay/code/opening_execution.py:118-179`
- Modify: `research/allocation/b5-volatility-overlay/code/signal_to_open.py:15-128`
- Modify: `research/allocation/b5-volatility-overlay/code/tests/test_volatility_signal.py`
- Modify: `research/allocation/b5-volatility-overlay/code/tests/test_opening_execution.py`
- Modify: `research/allocation/b5-volatility-overlay/code/tests/test_signal_to_open.py`

**Interfaces:**
- Consumes: `B5DataSpec v1` timing rules (`20:30 ET` evening, `09:00 ET` morning fallback, NYSE early-close times, frozen prefix schema).
- Produces:
  - `FrozenCalibrationPrefix` (`dataclass(frozen=True)`: `sessions: tuple[date, ...]`, `returns: tuple[float, ...]`, `sha256: str`)
  - `calculate_signal(sessions, returns, decision, as_of, *, decision_time=time(20, 30), session_closes=None, frozen_prefix=None) -> Signal`
  - `size_at_close(..., cutoff_time: time = time(20, 30)) -> CloseOrder`
  - `fill_synthetic_open(order, opening, settled_cash, *, sale_proceeds_eligible, opening_cutoff=None) -> OpenResult` (allowing EOD-verified `open_t` settlement when `opening_cutoff` is explicitly pinned post-open while keeping pre-open split verification causal at `<= 09:00 ET`).

- [x] **Done — Step 1: Write failing tests for `20:30 ET` default cutoff, `09:00 ET` fallback, NYSE early close (`13:00 ET`), `frozen_prefix` hash validation, and decoupled EOD `open_t` settlement**

```python
def test_calculate_signal_accepts_frozen_prefix_and_enforces_live_2030_cutoff() -> None:
    ...
    with pytest.raises(ValueError, match="frozen calibration prefix hash"):
        calculate_signal(..., frozen_prefix=tampered_prefix)
    signal = calculate_signal(..., decision_time=time(20, 30), frozen_prefix=valid_prefix)
    assert signal.cutoff.hour == 20 and signal.cutoff.minute == 30

def test_early_close_and_0900_fallback_split_cutoff() -> None:
    ...
    order = size_at_close(..., cutoff_time=time(9, 0), split=morning_split, ...)
    assert order.split is not None
```

- [x] **Done — Step 2: Run targeted B5 unit tests to confirm failures**
  Run: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh --studies research/allocation/b5-volatility-overlay/code/tests/`
  Expected: FAIL on missing `frozen_prefix`, `decision_time`, `cutoff_time`, and `opening_cutoff` parameters.

- [x] **Done — Step 3: Implement updates in `volatility_signal.py`, `opening_execution.py`, and `signal_to_open.py`**
  Update default `DECISION_TIME` to `time(20, 30)`, support `FrozenCalibrationPrefix` SHA-256 verification for the pre-registration 273-close window while keeping strict `close <= released <= cutoff` on every live decision (respecting per-session `session_closes` for NYSE `13:00 ET` early closes), parameterize `cutoff_time` in `size_at_close`, and allow `fill_synthetic_open` to verify EOD `open_t` when `opening_cutoff` is explicitly provided without bypassing `09:00 ET` split matching.

- [x] **Done — Step 4: Run B5 signal and execution tests**
  Run: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh --studies research/allocation/b5-volatility-overlay/code/tests/`
  Expected: All tests in `test_volatility_signal.py`, `test_opening_execution.py`, and `test_signal_to_open.py` PASS.

- [x] **Done — Step 5: Commit**
```bash
git add research/allocation/b5-volatility-overlay/code/
git commit -m "feat(b5): add 20:30/09:00 cutoffs, frozen warm-up prefix, and EOD fill settlement"
```

---

### Task 3: Implement Journal Manifest `v26` Accounting Rules (`research_accounting.py` + `research_accounting_journal.py`)

**Files:**
- Modify: `src/ggTrader/lab/research_accounting.py`
- Modify: `src/ggTrader/lab/research_accounting_journal.py`
- Create: `research/paper-system/tax-lots/code/tests/test_b5_v26_accounting.py`

**Interfaces:**
- Consumes: Precommitted cases `(a)`–`(d)` and `(g)` from Task 1 (`2026-12-09-b5-v26-hand-cases.md`).
- Produces:
  - Journal manifest `version = 26` (`cost_required=True`, `dynamic_actions=True`, optional `wash_scope="same_symbol"`) preserving `v1–v25` replay unchanged.
  - `ResearchAccounting.assess_year(year: int, day: str, source_pin: str) -> dict[str, float]`
  - `ResearchAccounting.settle_tax(day: str, source_pin: str, sales: list[dict[str, Any]]) -> dict[str, float]`
  - Updated `v26` behavior on `ResearchAccounting._check`, `receive(..., observed_date=...)`, `observe_ric`, `classify_ric`, `classify_in_year_ric`, `_qualified_ric`, `_ric_adjustments_only`, `begin_terminal`, and `terminal_liquidate`, plus `_validate_manifest`, `_check_version_and_mark`, `_execute`, and `_apply` in `research_accounting_journal.py`.

- [x] **Done — Step 1: Write failing tests in `research/paper-system/tax-lots/code/tests/test_b5_v26_accounting.py`**
  Cover every `v26` invariant and precommitted case from Task 1:
  - `test_v26_rejects_bare_entitle_or_split_outside_session_bundle` (Review Focus)
  - `test_v26_jan_4_simultaneous_entitle_split_morning_ric_and_settle_tax` (case `a`)
  - `test_v26_provisional_dec31_wash_and_jan_wash_only_tax_adjustment` (case `b`)
  - `test_v26_dec_wash_jan_ici_and_bil_funding_loss_and_wash` (case `c`)
  - `test_v26_zero_eligible_ordinary_skips_holding_wash_and_60d_wait_while_spy_enforces` (case `d`)
  - `test_v26_late_ordinary_receive_allows_intervening_fill_with_nonspendable_receivable`
  - `test_v26_presale_scoring_mark_preserved_across_terminal_liquidation_costs` (case `g`)
  - `test_v26_unmodeled_ici_component_fails_closed` (Review Focus)

- [x] **Done — Step 2: Run new `v26` test suite to confirm failures**
  Run: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh --studies research/paper-system/tax-lots/code/tests/test_b5_v26_accounting.py`
  Expected: FAIL on unsupported manifest `version = 26` / missing `assess_year` and `settle_tax`.

- [x] **Done — Step 3: Implement `v26` rules in `research_accounting.py` and `research_accounting_journal.py`**
  Implement all six `v26` specifications from Spec §2.3 strictly gated behind `manifest_version >= 26` (zero behavioral change for `v1–v25`):
  1. `dynamic_actions=True`: allow `entitle`/`split` inside `c8_session`/`etf_session` without pre-listing in `manifest["events"]`; reject bare `entitle`/`split` when `dynamic_actions=True`; keep duplicate `ident`, duplicate `(symbol, ex_date)` vs distinct `event_id`, missing covered actions, and duplicate receipts fail-closed.
  2. `assess_year` + `settle_tax` + `_check` year-crossing (`self._date.year in self._book._assessments`): `observe_ric`, `classify_ric`, and `classify_in_year_ric` allow `book.unpaid_tax > 0` when `year in book._assessments`; both `classify_*` require `sales=[]` and delegate funding/payment to `settle_tax`; `settle_tax` permits funding losses/washes (`day.year`), verifies `strict_cost` and finite cash, and asserts `book.unpaid_tax == 0` on completion; later `fill` washes or afternoon `classify_*` may carry `book.unpaid_tax > 0` across evening `mark`.
  3. `_ric_adjustments_only` (`v26`): accept `tax_adjustment` preceded by `wash_adjustment`.
  4. Late `receive(..., observed_date=...)`: exclude unobserved receivables from spendable cash; accept `observed_date >= pay_date` (`>= _journal_mark_date`); allow intervening commands while `not item["received"]` (still required before `close_year` / `terminal_liquidate`).
  5. `eligible_fraction == 0.0` shortcut in both `research_accounting.py` (`_qualified_ric`) and `research_accounting_journal.py` (`_check_version_and_mark`) while keeping full validation (`source`, `revision`, `ordinary is True`, `available >= declaration`) and keeping full holding/wash/60d guards whenever `eligible_fraction > 0.0`; fail closed on unmodeled ICI distribution components.
  6. `begin_terminal` / `terminal_liquidate` allowed alongside/after pre-sale `--eval-end` `mark`, freezing `scoring_mark` before liquidation costs.

- [x] **Done — Step 4: Run all tax-lot and accounting studies (verifying `v1–v25` & C8 stay green)**
  Run: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python GGT_TEST_MEM_MAX=4G scripts/run_tests.sh --studies research/paper-system/tax-lots/code/tests/ research/audits/b5-c8-accounting/code/`
  Expected: All existing `v1–v25` + C8 tests and all new `test_b5_v26_accounting.py` tests PASS.

- [x] **Done — Step 5: Commit**
```bash
git add src/ggTrader/lab/research_accounting.py src/ggTrader/lab/research_accounting_journal.py \
        research/paper-system/tax-lots/code/tests/test_b5_v26_accounting.py
git commit -m "feat(b5): implement v26 dynamic actions, assess_year/settle_tax, and ordinary-RIC rules"
```

---

### Task 4: Generalize Capture-to-Accounting Bridge & State Street `BIL` Parser

**Status** Done on synthetic capture and journal fixtures.

**Files:**
- Modify: `src/ggTrader/lab/etf_provider_contract.py`
- Modify: `src/ggTrader/lab/etf_provider_adapter.py`
- Create: `tests/lab/test_b5_provider_adapter.py`

**Interfaces:**
- Consumes: Task 3's `v26` journal commands (`assess_year`, `settle_tax`, `receive` `observed_date`) and `etf_capture.py` (`verify_ledger`, `_read_action_coverage_from_records`, `_select_revision_from_records`).
- Produces:
  - `parse_ssga_distributions_xlsx(data: bytes, *, symbol: str = "SPY") -> list[dict[str, Any]]` (preserving `parse_ssga_spy_distributions_xlsx` wrapper)
  - `B5SessionBundle` with `open_decision_at`, `close_decision_at`, `morning_actions` and `evening_actions`
  - `resolve_b5_session_bundle(ledger_root: Path, *, expected_pin: dict[str, Any], instruments: tuple[str, ...], session_date: date, open_decision_at: datetime, close_decision_at: datetime, price_decision_at: datetime | None = None) -> B5SessionBundle`
  - `resolve_b5_session_bundles(..., sessions: Sequence[tuple[date, datetime, datetime] | tuple[date, datetime, datetime, datetime]]) -> tuple[B5SessionBundle, ...]`
  - `apply_b5_session_to_caller(caller: DurableCaller, bundle: B5SessionBundle, commands: list[dict[str, Any]]) -> dict[str, Any]`

- [x] **Done — Step 1: Write failing adapter & contract tests in `tests/lab/test_b5_provider_adapter.py`**
  Cover:
  - `test_b5_adapter_rejects_non_spy_bil_pairs_and_scopes_supplements_to_pair`
  - `test_b5_adapter_blocks_afternoon_classification_from_triggering_morning_settle_tax` (Review Focus #1)
  - `test_b5_adapter_verifies_exact_5bps_fee_and_slippage_cost_parity` (`N * ((1 + r)^2 - 1)` / `N * (1 - (1 - r)^2)`)
  - `test_b5_adapter_enforces_morning_order_entitle_split_receipt_settle_tax_fill`
  - `test_b5_adapter_rejects_fractional_split_or_cash_in_lieu_without_mutating_head` (Review Focus #4)
  - `test_ssga_bil_parser_handles_monthly_distributions_and_rejects_unmodeled_cap_gain`

- [x] **Done — Step 2: Run new bridge tests to confirm failures**
  Run: `GGT_TEST_PYTHON="$PWD/.venv/bin/python" scripts/run_tests.sh tests/lab/test_b5_provider_adapter.py`
  Expected: FAIL on missing `resolve_b5_session_bundle` / `apply_b5_session_to_caller` / `parse_ssga_distributions_xlsx`.

- [x] **Done — Step 3: Implement `BIL` parser and two-cutoff B5 bridge in `etf_provider_contract.py` and `etf_provider_adapter.py`**
  Keep `resolve_c8_session_bundle`, `resolve_c8_session_bundles`, and `apply_c8_session_to_caller` strict on `("SPY", "SSO")`; extract shared internal helpers parameterized by `(expected_instruments, issuers_map)`; add B5 two-cutoff bundle resolution (`open_decision_at` for `CloseOrder` / morning actions & morning receipts/classifications; `close_decision_at` for verified raw `open_t`/`close_t` & post-`fill` afternoon receipts/classifications) and enforce `v26` morning command ordering + exact `(1 ± 0.0005)^2` costs.

- [x] **Done — Step 4: Run adapter, capture, and import-boundary tests**
  Run: `GGT_TEST_PYTHON="$PWD/.venv/bin/python" scripts/run_tests.sh tests/lab/test_b5_provider_adapter.py tests/lab/test_etf_provider_adapter.py tests/lab/test_etf_capture.py tests/utils/test_import_rules.py`
  Expected: All targeted lab and import-boundary tests PASS.

- [x] **Done — Step 5: Commit**
```bash
git add src/ggTrader/lab/etf_provider_contract.py src/ggTrader/lab/etf_provider_adapter.py \
        tests/lab/test_b5_provider_adapter.py
git commit -m "feat(b5): add SPY/BIL two-cutoff bridge and State Street BIL parser"
```

---

### Task 5: Implement B5 Three-Arm Study Runner & Causal Netting

**Files:**
- Create: `research/allocation/b5-volatility-overlay/code/b5_overlay_metrics.py` (renamed from `metrics.py` in Task 6 for study-checker shared-name hygiene)
- Modify: `research/allocation/b5-volatility-overlay/code/b5_volatility_overlay.py`
- Modify: `research/allocation/b5-volatility-overlay/code/run.py`
- Modify: `research/allocation/b5-volatility-overlay/code/tests/test_b5_volatility_overlay.py`

**Interfaces:**
- Consumes: Task 2 (`calculate_signal`, `FrozenCalibrationPrefix`, `size_at_close`, `fill_synthetic_open`), Task 3 (`v26` journal), Task 4 (`resolve_b5_session_bundles`, `apply_b5_session_to_caller`).
- Produces:
  - `metrics.summarize_arm(daily_marks, spy_exposures, ...) -> dict[str, float | int | bool | None]` (using `ggTrader.engine.stats` with 252 bars/yr, opening wealth as peak, and `exposure_mismatch_pp` + `descriptive_only: bool`)
  - `b5_volatility_overlay.run_fixture_study(root: Path, eval_start: str, eval_end: str, settlement_cutoff: str, ...) -> dict[str, Any]` and `run_study(...)` (supporting both programmatic fixture calls and `run.py` CLI)

- [x] **Done — Step 1: Write failing study-runner & Review Focus tests in `test_b5_volatility_overlay.py`**
  Cover:
  - `test_b5_three_arm_fixture_reconciles_to_precommitted_hand_case_h`
  - `test_b5_causal_preopen_freeze_and_gap_shortfall_cancels_buys_or_fails_closed` (Review Focus #2, case `e`)
  - `test_b5_netting_never_buys_and_sells_same_ticker_at_one_open`
  - `test_b5_early_close_and_0900_fallback_signal_to_open` (case `f`)
  - `test_b5_presale_scoring_mark_separated_from_settled_terminal_cash` (case `g`)
  - `test_b5_exposure_mismatch_beyond_5pp_sets_descriptive_only_flag`
  - `test_b5_cli_help`

- [x] **Done — Step 2: Run B5 study tests to confirm failures**
  Run: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh --studies research/allocation/b5-volatility-overlay/code/tests/test_b5_volatility_overlay.py`
  Expected: FAIL (`NotImplementedError` from stub `run_study`).

- [x] **Done — Step 3: Implement `b5_overlay_metrics.py` (originally `metrics.py`), `b5_volatility_overlay.py`, and `run.py`**
  Implement all three arms (`B5 Overlay`, monthly `75/25 SPY/BIL`, `SPY` buy-and-hold) on identical NYSE sessions via `DurableCaller` + `v26`, using `sale_proceeds_eligible = True`, `0.995 * max(0, marked_equity - unpaid_tax)` target sizing, pre-`09:30` frozen sell quantities (`BIL` then `SPY`) targeting `unpaid_tax + reserve`, exact gap-shortfall behavior (`< unpaid_tax` -> fail-closed; `unpaid_tax <= cash < unpaid_tax + reserve` -> `settle_tax` + cancel buys; else `settle_tax` + buy `SPY` then `BIL` only for tickers unsold in Steps 1–2), `{"st_rate": 0.37, "lt_rate": 0.20}`, and pre-sale `scoring_mark` vs `settled_terminal_cash`.

- [x] **Done — Step 4: Run complete B5 study tests**
  Run: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh --studies research/allocation/b5-volatility-overlay/code/tests/`
  Expected: All B5 unit and integration tests PASS.

- [x] **Done — Step 5: Commit**
```bash
git add research/allocation/b5-volatility-overlay/code/
git commit -m "feat(b5): implement three-arm SPY/BIL runner, causal netting, and metrics"
```

---

### Task 6: Issue B5 Task 5 `v2` Acceptance, Fixture Report, & `2027-09-30` Registration Proposal

**Files:**
- Create: `research/audits/b5-c8-accounting/evidence/2026-12-09-b5-task-5-acceptance-v2.md`
- Create: `research/audits/b5-c8-accounting/evidence/_b5_v26_fixture_results.json`
- Create: `research/allocation/b5-volatility-overlay/2026-12-09-b5-volatility-overlay.md` (study-slug filename required by `scripts/study.py check`, fulfilling the fixture report slot)
- Create: `research/allocation/b5-volatility-overlay/_b5_volatility_overlay_results.json`
- Create: `research/allocation/b5-volatility-overlay/2026-12-09-prospective-registration-proposal.md` (prospective proposal filename required by `scripts/study.py check`)
- Modify: `research/allocation/b5-volatility-overlay/study.toml`
- Modify: `research/allocation/b5-volatility-overlay/README.md`

**Interfaces:**
- Consumes: Task 3 (`test_b5_v26_accounting.py`), Task 5 (`run.py`, `b5_volatility_overlay.py`).
- Produces: Provenance-pinned acceptance record, deterministic fixture JSON/report matching `research/TEMPLATE-research-report.md`, and timestamped prospective registration proposal (`2027-09-30` scoring end, `2028-06-30` settlement cutoff) awaiting separate owner approval.

- [x] **Done — Step 1: Execute deterministic B5 fixture runner via `scripts/run_capped.sh` and capture raw JSONs**
  Run:
  `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_capped.sh /home/flynn/ggTrader/.venv/bin/python research/allocation/b5-volatility-overlay/code/run.py --fixture --eval-start <fixture-start> --eval-end <fixture-end> --settlement-cutoff <fixture-settle>`
  Expected: Writes `_b5_volatility_overlay_results.json` with SHA-256 provenance and zero failed reconciliation checks.

- [x] **Done — Step 2: Author `2026-12-09-b5-task-5-acceptance-v2.md`, `2026-12-09-b5-volatility-overlay.md`, and `2026-12-09-prospective-registration-proposal.md`**
  Pin exact Git SHA, fixture JSON SHA-256s, `BIL` ICI distribution/fractional-split boundaries, all 3-arm fixture numbers, and explicit owner approval gates (Option A-B5 authenticated capture + separate timestamped registration before scoring). Update `study.toml` (`reports`, `results`) and `README.md`.

- [x] **Done — Step 3: Run study layout & pin verification**
  Run:
  - `/home/flynn/ggTrader/.venv/bin/python scripts/study.py check research/allocation/b5-volatility-overlay`
  - `/home/flynn/ggTrader/.venv/bin/python scripts/study.py check research/audits/b5-c8-accounting`
  - `/home/flynn/ggTrader/.venv/bin/python scripts/verify_pins.py --summary`
  Expected: All study checks and pin verifications PASS (`0` failures).

- [x] **Done — Step 4: Commit**
```bash
git add research/audits/b5-c8-accounting/evidence/ research/allocation/b5-volatility-overlay/
git commit -m "docs(b5): issue Task 5 v2 acceptance, fixture report, and 2027-09-30 registration proposal"
```

---

### Task 7: Repo-Wide Gates, Tracking Doc Reconciliation, & Two-Vendor Independent Review

**Files:**
- Modify: `docs/roadmap.md`
- Modify: `docs/next_steps.md`
- Modify: `docs/changelog.md`
- Modify: `docs/superpowers/plans/2026-12-03-b5-c8-blocker-resolution.md`
- Modify: `research/candidates/volatility-managed-spy-holding-inverse-realized-variance-capped-1-0x.md`
- Modify: `research/RESEARCH_SNAPSHOT.md` (if candidate disposition/notes change)

- [x] **Done — Step 1: Reconcile all tracking docs, B5 candidate card, and blocker-resolution plan**
  Mark B5 offline tasks Done, record `DTB3` deferral + Option A-B5 `$0/mo` selection, and keep live Option A-B5 capture and prospective registration marked `Waiting` on owner approval.

- [x] **Done — Step 2: Run full repository lint, format, pin, candidate, and test gates**
  Run:
  - `/home/flynn/ggTrader/.venv/bin/ruff check .`
  - `/home/flynn/ggTrader/.venv/bin/ruff format --check .`
  - `/home/flynn/ggTrader/.venv/bin/python scripts/candidate_contents.py --check`
  - `/home/flynn/ggTrader/.venv/bin/python scripts/verify_pins.py --summary`
  - `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python GGT_TEST_MEM_MAX=4G scripts/run_tests.sh --full`
  Expected: Ruff clean, `candidate_contents` clean, `verify_pins` clean, and `--full` suite PASS.

- [x] **Done — Step 3: Obtain two independent vendor reviews (distinct vendors from builder)**
  Dispatch whole-branch reviews from two distinct vendors (avoiding Astra/Argon small-quota lanes unless owner approves; e.g., `codex/gpt-6.2-sol` and `claudeAgent/claude-sonnet-5-5` if builder is `antigravity/gemini-4-hydrogen`), fix any findings, rerun Step 2 gates, and record the completed reviews in `docs/roadmap.md` / `docs/next_steps.md`.

- [x] **Done — Step 4: Final commit (no push or merge without owner authorization)**
```bash
git add docs/ research/
git commit -m "docs(b5): complete two-vendor review and reconcile roadmap, next steps, and changelog"
```

---

## Self-Review

- **Spec coverage:** Spec §2.1 (`Task 1`, `Task 2`), Spec §2.2 (`Task 4`), Spec §2.3 (`Task 3`), Spec §2.4 (`Task 5`), Spec §3 Gates 1–3 (`Task 1`, `Task 6`, `Task 7`). No uncovered requirements.
- **Step scan:** Every step specifies exact files, concrete symbols/signatures, runnable commands (`scripts/run_tests.sh`, `scripts/study.py`, `scripts/verify_pins.py`), and expected outputs (`TBD`-free).
- **Type consistency:** `FrozenCalibrationPrefix`, `resolve_b5_session_bundle`, `resolve_b5_session_bundles`, `apply_b5_session_to_caller`, `assess_year`, `settle_tax`, `parse_ssga_distributions_xlsx`, `metrics.summarize_arm`, and `run_fixture_study` / `run_study` match across all consuming tasks.
- **Review Focus:** All 5 uncovered failure modes are explicitly named in `## Review Focus` and mapped to failing-first tests in `Task 2`, `Task 3`, `Task 4`, and `Task 5`.
- **Proportion:** Plan defines interfaces, invariants, and test assertions concisely without transcribing full implementation bodies.
