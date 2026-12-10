# B5 Volatility Overlay Completion Design

**Status:** Approved by owner. Date: 2026-12-09.  
**Date:** 2026-12-09.  
**Horizon:** Proposed scoring end `2027-09-30`; terminal accounting cutoff `2028-06-30 23:59:59 America/New_York` (`--eval-start` strictly after owner approval and verified ledger initialization).  
**Reference pattern:** [C8 completion plan](../plans/2026-12-09-c8-completion.md).

---

## 1. Intent, Vocabulary, and Approach

Finish **B5 (`SPY + BIL` daily capped inverse-variance overlay, `1.0x` max gross exposure)** offline to C8's registration-ready standard: verified source contract, two-cutoff bridge, `v26` accounting acceptance on pinned fixtures, 3-arm study runner, and `2027-09-30` registration proposal. B5 serves as the `1.0x` defensive comparator for `B6`/`B7`/`B12`/`B13`, and its true after-tax, T-bill-yielding trade-off against `SPY` and monthly `75/25 SPY/BIL` remains unmeasured.

**Vocabulary (shared behavior across every module):**
- **Fail-closed:** Raise `CaptureError`, `JournalBlocked`, or `ValueError` before mutating `DurableCaller` head, journal state, or outputs.
- **Causal:** Freeze every order quantity and morning action using `available_at <= open_decision_at` (`09:00 ET` on `t`) and `close_{t-1}`; bind execution and close prices to verified `open_t`/`close_t` at `close_decision_at` (`20:30 ET` on `t`).
- **Netted:** Execute a tax-payment open as one cash-constrained transition where buys execute only for tickers unsold in target reductions or tax funding.
- **v26-only:** Gate all new journal behavior behind `manifest["version"] >= 26` so `v1–v25` replay and C8 `("SPY", "SSO")` stay intact.

**Selected approach (`$0/month`, `SPY + BIL` prospective-only):**
- **Chosen:** Reuse C8's `$0/mo` Massive Stocks Basic + State Street path for `SPY + BIL` through `2027-09-30` and defer the uninvestable synthetic `DTB3`/ALFRED proxy ledger (retaining both `DTB3` entries in B5's 5-construction ledger as deferred/unrun).
- **Rejected alternatives:** (a) Dual-case `BIL + DTB3` at `$0/mo` doubles accounting/audit surface for an uninvestable cash proxy; (b) `EODHD $19.99/mo` historical `2011–2026` violates the `$0/mo` budget.
- **Activation boundary:** Keep live Massive ingestion, collector deployment, and scoring registration gated behind separate owner approvals; keep `prior close → next open` latency (never `t-1 → t+1` full-day lag).

---

## 2. Specification

### 2.1 Source & Causal Timing Contract (`B5DataSpec v1`)
Update `research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-brief.md`, `code/volatility_signal.py`, `code/opening_execution.py`, and `code/signal_to_open.py`:

- **Approved feeds:** `instruments = ("SPY", "BIL")` in USD; `source = "massive"` (`$0/mo` Massive Stocks Basic, `adjusted=false` `o`/`c`, `dividends`, `splits`, 2-year rolling window) and `source = "state_street"` (distributions, payable dates, ICI tax workbooks).
- **Cutoffs & causal separation:**
  - Amend `DECISION_TIME` from `20:00 ET` to `20:30 America/New_York` (parameterizing `opening_execution.size_at_close` and `signal_to_open`) so Massive's `20:15 ET` REST bars preserve `prior close → next 09:30 ET open`. Register `09:00 ET` as the precommitted fallback if live delivery misses `20:30 ET`.
  - Apply `open_decision_at = 09:00 ET` on session `t` to `CloseOrder` sizing (`close_{t-1}` + `volatility_signal` at `<= 20:30 ET` on `t-1`, or `<= 09:00 ET` fallback on `t`) and morning settlement evidence (`entitle`, `split`, morning `receive`/`observe_ric`/`classify_*`).
  - Apply `close_decision_at = 20:30 ET` on session `t` to verify raw `open_t` (settling pre-frozen `settle_tax` and `fill` orders), raw `close_t` (evening `mark` and next-day signal updates), and afternoon-observed receipts/classifications (posted post-`fill`, carrying any resulting `unpaid_tax` to session `t+1` `09:30 ET`). Decouple `signal_to_open.fill_synthetic_open` to accept EOD-verified `open_t` for pre-frozen `CloseOrder` ceilings.
- **Two-mode 273-close `SPY` warm-up:**
  1. **Pre-registration frozen prefix:** Pin one verified, split- and distribution-aware 273-close `SPY` return prefix (NYSE calendar including early closes, start/end dates, SHA-256) before registration.
  2. **Post-registration live decisions:** Enforce `close <= released <= cutoff` on every scored session from registration forward (supporting NYSE early closes); keep strict per-session unit tests intact.
- **Family ledger:** Retain all 5 counted constructions (`historical inverse-variance`, `historical inverse-volatility`, `B5 SPY+BIL`, `deferred B5 DTB3 proxy`, `deferred B5 DTB3 proxy + 5 bps friction`).

### 2.2 Capture-to-Accounting Bridge (`src/ggTrader/lab/etf_provider_adapter.py`)
- **Pair isolation:** Keep `resolve_c8_session_bundle` / `apply_c8_session_to_caller` strict on `("SPY", "SSO")`. Extract shared internal helpers and expose `resolve_b5_session_bundle` / `apply_b5_session_to_caller` for `("SPY", "BIL")`, mapping both to `"state_street"` in `_ISSUERS`. Scope `_supplements()` and `_approved_source()` strictly to the caller-selected pair.
- **Fail-closed validation:**
  - Verify positive finite raw `open`/`close` (`adjusted=false`), complete `read_action_coverage_v1`, and `available_at <= applicable_cutoff` (`open_decision_at` vs `close_decision_at`).
  - Verify explicit positive finite costs (`cost_required=True`) matching `opening_execution.py`: for raw notional `N = qty * P` and `r = 0.0005`, buyer spends `N * (1 + r)^2` (`cost = N * ((1 + r)^2 - 1)`) and seller receives `N * (1 - r)^2` (`cost = N * (1 - (1 - r)^2)`).
  - Enforce whole-share split parity across open lots; any fractional entitlement or `cash_in_lieu` fails closed.

### 2.3 Journal Manifest `v26` (`research_accounting_journal.py`, `research_accounting.py`)
Add **v26-only** manifest `version = 26` (`cost_required=True`, `"dynamic_actions": True`):

1. **Dynamic prospective action admission:** Admit `entitle` and `split` inside verified session bundles without day-0 `manifest["events"]`; fail closed on bare `entitle`/`split` outside verified bundles when `dynamic_actions=True`. Admit distinct source-qualified `event_id`s sharing `(symbol, ex_date)` while binding `symbol`, `issuer`, `ex_date`, `pay_date`, `per_share`, and `tax_year` to bundle evidence; keep duplicate `event_id`, conflicting terms, missing covered actions, and duplicate receipts fail-closed.
2. **Annual close, year-crossing, and `unpaid_tax` lifecycle:**
   - Replace `close_and_fund` with `assess_year(year, day=f"{year}-12-31", source_pin)` at Dec 31 close (before Dec 31 `mark`): assesses `year` via `book.year_end`, preserves open lots and `self._date == f"{year}-12-31"`, and permits open 30-day December wash windows (recording a provisional year-end marker).
   - **Year-crossing (`_check`):** Permit `day.year == self._date.year + 1` when `self._date.year in self._book._assessments`.
   - **Morning sequence:** Run `entitle` → `split` → morning `receive`/`observe_ric`/`classify_*` (available by `open_decision_at`) → `settle_tax` → `fill`.
   - **RIC commands:** `observe_ric`, `classify_ric`, and `classify_in_year_ric` require `year in book._assessments` regardless of current `book.unpaid_tax`; both `classify_*` commands require internal `sales=[]`, record the classification and `_refresh_assessments` revision only, and delegate all funding/payment to `settle_tax`.
   - **`settle_tax(day, source_pin, sales)`:** Runs whenever `book.unpaid_tax > 0` at a morning open (`09:30 ET`), executing pre-frozen funding sales (`gain < 0` and washes permitted; realized loss/wash belongs to `day.year`) with `strict_cost` and finite cash, then calling `book.pay_tax(book.unpaid_tax, pd.Timestamp(day))` and asserting `book.unpaid_tax == 0` at completion.
   - **Evening carry:** Subsequent `fill` wash-adjustments or afternoon `classify_*` revisions on `t` may create a new `book.unpaid_tax > 0` carried through evening `mark` and cleared at `t+1` `09:30 ET` via `settle_tax`.
3. **Wash-driven `tax_adjustment` path:** Extend `_ric_adjustments_only` to accept `tax_adjustment` preceded by `wash_adjustment`, settling any resulting `book.unpaid_tax` at the next `09:30 ET` open via `settle_tax` (even with no following dividend) or at `terminal_liquidate`.
4. **Late-observed ordinary `receive`:** Keep unobserved receivables excluded from spendable cash; accept `receive(ident, day, observed_date, source_pin)` with `observed_date >= pay_date` (`>= _journal_mark_date`), and let `_check`'s overdue-payment guard allow intervening `fill`/`split`/`entitle`/`mark` commands while `not item["received"]` (requiring settlement before `close_year` or `terminal_liquidate`).
5. **100%-ordinary (`eligible_fraction == 0.0`) rule:** When issuer ICI facts verify `eligible_fraction == 0.0` with valid `source`, `revision`, `ordinary is True`, and `available >= declaration`, set `qualified = 0.0` and effective date `max(observed_or_pay, available)` in both `research_accounting.py` and `research_accounting_journal.py` (`_check_version_and_mark`), skipping `_qualified_lot`, wash-stop, `acquired != purchased`/`replacement_used`, `complete_holding_history`/`no_diminished_risk`, and `ex_date + 60`. Retain all qualification guards when `eligible_fraction > 0.0`.
6. **Pre-sale terminal `scoring_mark`:** Permit `begin_terminal` / `terminal_liquidate` alongside or after an `--eval-end` pre-sale `mark`, freezing `scoring_mark` before liquidation costs and settling remaining receivables/classifications/washes through `2028-06-30` into `settled_terminal_cash`.
- **`BIL` tax-character boundary:** Verify `ResearchAccounting` against State Street `BIL` ICI fields (ordinary vs. nondividend/capital-gain); fail closed on unmodeled components and record exact boundaries in B5's `Task 5 v2` acceptance memo.

### 2.4 Three-Arm Study Runner (`research/allocation/b5-volatility-overlay/code/`)
Replace `run_study()` in `b5_volatility_overlay.py` and wire `run.py` + deterministic fixture runner through `DurableCaller` + `v26` across identical NYSE sessions:

- **Arms:** (1) **B5 Overlay (`SPY + BIL`):** daily 21-day inverse-variance weight in `[0, 1]`, remainder `BIL`; (2) **Monthly `75/25 SPY/BIL`:** rebalanced last session close of month → next open; (3) **`SPY` buy-and-hold:** initial entry at first open, distributions in `0%` cash except for tax funding.
- **Causal pre-open sizing & netted execution (`sale_proceeds_eligible = True`):**
  - Target whole shares against `0.995 * max(0, marked_equity - unpaid_tax)` (including receivables in `marked_equity`, excluding them from `spendable_cash`), preserving `reserve = 0.005 * max(0, marked_equity - unpaid_tax)`.
  - **Pre-09:30 sell freeze (using `close_{t-1}` and morning receipts `<= 09:00 ET`):** Start from target reductions (`target < held`); if projected `spendable_cash < unpaid_tax + reserve`, queue additional whole shares of `BIL` then `SPY` until projected `spendable_cash >= unpaid_tax + reserve` (fail closed before trading if portfolio value cannot cover `unpaid_tax + reserve`).
  - **At `09:30 ET` (`open_t`):** Execute frozen sells (`(1 - r)^2` proceeds). If `spendable_cash < unpaid_tax`, fail closed (`JournalBlocked`); if `unpaid_tax <= spendable_cash < unpaid_tax + reserve`, run `settle_tax` and cancel all buys at `t`; otherwise run `settle_tax` (`unpaid_tax -> 0`) and execute target buys (`SPY` then `BIL`) only for tickers unsold in Steps 1–2, capped at `spendable_cash - reserve` (canceling unfilled remainders).
- **Taxes & outputs:** Pin `{"st_rate": 0.37, "lt_rate": 0.20}` in `opening["tax_rates"]`, highest-basis-per-share lots (tie: earliest acquisition, stable lot ID), and same-symbol 30-day washes. Report pre-sale `--eval-end` `scoring_mark` separately from `settled_terminal_cash`, annualized return, risk-adjusted return (`engine/stats.py`, 252 bars/yr), max drawdown (opening wealth as peak), turnover, costs, taxes, mean `SPY` exposure, and `Overlay − 75/25` mismatch (`|mismatch| > 5 pp` flagged descriptive).

---

## 3. Completion Gates

1. **Precommitted hand arithmetic** (committed before code edits) for: (a) Jan 4 open with `entitle`, `split`, morning receipt, `settle_tax`, and netted rebalance; (b) Dec 31 `assess_year` across open wash window + Jan wash-only `tax_adjustment` at next open; (c) Dec wash + Jan ICI classification + `BIL` loss/wash funding sale; (d) `eligible_fraction == 0.0` `BIL` distribution + post-entitlement wash; (e) insufficient-buy-cash reserve invariant; (f) early-close session + `09:00 ET` fallback; (g) pre-sale `scoring_mark` vs. `settled_terminal_cash`; (h) 3-arm reconciliation.
2. **Parity & acceptance:** Every precommitted hand case, `v1–v25` replay, and C8 `("SPY", "SSO")` test passes; B5 `Task 5 v2` acceptance memo pins exact Git SHA and fixture SHA-256 hashes.
3. **Study & registration package:** `b5-volatility-overlay` fixture report + raw JSON pass `scripts/study.py check research/allocation/b5-volatility-overlay`; timestamped `2027-09-30` prospective registration proposal ready; tracking docs (`roadmap.md`, `next_steps.md`, `changelog.md`) reconciled; two independent vendor reviews pass.

---

## 4. Left to the Builder

- Internal helper factoring between C8 (`("SPY", "SSO")`) and B5 (`("SPY", "BIL")`) in `etf_provider_adapter.py`.
- Exact `v26` command signatures/order and test organization across `tests/lab/`, `research/paper-system/tax-lots/code/tests/`, and `research/allocation/b5-volatility-overlay/code/tests/`.
- Concrete synthetic fixture paths exercising all Section 3 cases.
