# Insider GE–Wabtec Accounting Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans for implementation. Track each step with its checkbox and status word.

**Status** Done. The owner approved the three GE–Wabtec rules on 2026-12-15 (Task 1), the score-book change had one independent review and both review fixes were merged to `main` (clean commit `fe581f0b`), the evidence-only preflight cleared 120 of 120 holdings and SPY (`scoring_runs = 0`), and the single registered score then ran once on 2026-12-17 under [the price verification plan, Task 4](2026-12-14-insider-price-verification.md#task-4--run-the-registered-comparison-once).

**Goal** Clear the one holding that still blocks the registered insider cluster-buying comparison, the GE position that received Wabtec shares in the February 2019 spin-off, so all 120 price-verified holdings pass the accounting check.

**Architecture** The study-local score book gets one new corporate action, a spin-off that delivers whole child shares, a cash payment for the fraction, and in-kind dividend income. The verified input bundle carries the action as a sourced record. The existing evidence-only preflight then reruns and must pass before the single registered score runs.

**Tech Stack** Python, the study-local score book at `research/stock-signals/insider-cluster-filed-time/code/insider_score_book.py` (built on `TaxLotBook` in `src/ggTrader/lab/research_tax_lots_v1.py`), `scripts/run_tests.sh --studies`, `scripts/run_capped.sh`.

**Spec** The [registered rule and amendments](../../../research/stock-signals/insider-cluster-filed-time/2026-12-12-insider-cluster-filed-time-brief.md), the [GE–Wabtec evidence note](../../../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-ge-wabtec-followup.md), the [accounting follow-up](../../../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-accounting-followup.md) and the [price verification plan](2026-12-14-insider-price-verification.md) (its Task 4 is the scoring step).

## Global Constraints

- Pin `--eval-start 2015-01-02` and `--eval-end 2024-12-31`, membership `db:4` (SHA-256 `0d1cfd8f45f2fdea430b1edcd081c68ee7a5ed589bfbbb7c7aab289a8069e7c5`), combined release 1, `--dead-stock-loss 1.0`.
- The registered score is used at most once. Every number in a result is also compared with SPY over the same dates, after costs (0.05% fee plus 0.05% slippage) and illustrative taxes (37% short-term, 20% long-term, 20% on every dividend).
- This plan ends at a passing preflight. Scoring is the existing [price verification plan, Task 4](2026-12-14-insider-price-verification.md#task-4--run-the-registered-comparison-once), and it waits for the owner's plain-word go-ahead.
- Production paper trader stays stopped, no broker orders, no database writes. New downloads go in new dated folders under `/media/thesix/ggTrader-data/` with SHA-256 and `MANIFEST.json`; existing files there are never edited.
- Never read or print `~/.kaggle/access_token`. No email address or other personal detail in any request to an outside service. A login, CAPTCHA or HTTP 401/403/429 is recorded and the lead moves on.
- Builders run targeted paths only through `scripts/run_tests.sh`; the lead runs `--studies` and `--full`. If the runner reports another heavy job (exit 75), wait. Do not kill it or bypass the wrapper.
- One independent reviewer at most, on Task 2 only, because it changes tax and cash accounting. Disclose every other check as self-verification.

## Review Focus

- A GE position that was skipped or never opened: no Wabtec shares, no cash, no income appear.
- A GE quantity that gives a whole-plus-fractional entitlement: only whole shares are delivered, the fraction is paid in cash later, and the cash is not spendable before its payment date.
- The Wabtec $0.12 dividend that goes ex on May 9, 2019 and is payable May 24 after the May 20 exit: it must still arrive once, never twice.
- The independent Wabtec entry on May 28, 2019, eight calendar days after a loss sale: the loss must be deferred (wash sale), not realized.
- The February 25 close, when regular-way GE still carries the Wabtec entitlement: the daily value must not count the Wabtec shares until the ex-date, so value is not counted twice.

## Files

| File | Role |
|---|---|
| `research/stock-signals/insider-cluster-filed-time/code/insider_score_book.py` | New `SpinOff`, `Market.spin_offs`, `StudyBook.receive_in_kind`, spin-off handling in `Account` |
| `research/stock-signals/insider-cluster-filed-time/code/insider_amended_inputs.py` | Accept a sourced spin-off record and clear the matching holding |
| `research/stock-signals/insider-cluster-filed-time/code/insider_score.py` | New `--spin-offs PATH` option, pass records into `Market` |
| `research/stock-signals/insider-cluster-filed-time/evidence/stock_spin_offs.json` | The sourced GE–Wabtec record (new) |
| `research/stock-signals/insider-cluster-filed-time/code/tests/test_insider_score.py` | Score-book cases |
| `research/stock-signals/insider-cluster-filed-time/code/tests/test_amended_insider_inputs.py` | Bundle and preflight cases |

### Task 1 — Owner decision on the three GE–Wabtec rules

Wabtec means the company GE merged its transportation business into; GE's holders received Wabtec shares (a spin-off) on February 25, 2019. The study may hold GE through that date. These are the owner's rules, set before any return is seen.

- [x] **Step 1 (Done) — Check for the exchange agent's reply.** Equiniti (the company that handled the cash for fractional shares) was emailed on 2026-12-15 from the owner's Gmail. Ask the owner whether a reply arrived. Do not read the mailbox unasked. Result: no reply was reported, so rule 3 uses the modeled assumption. A dated Equiniti notice or a redacted broker statement showing the fraction, the net cash and the credit date settles rule 3 with evidence. Save any such file under a new dated folder in `/media/thesix/ggTrader-data/` with its SHA-256.
- [x] **Step 2 (Done) — Ask the owner the three rules in plain words, with a recommendation.** The owner chose all three recommendations. (1) What happens to the Wabtec shares: keep them with the GE position and sell at the same May 20, 2019 close (recommended), or sell at the first chance after the spin-off. (2) Tax on receiving them: treat the $78.06 per share reporting value as a dividend taxed at 20% like every other dividend, paid from other cash because the shares bring none (recommended). (3) The cash for the leftover fraction: use the Equiniti figure if it arrives; otherwise a modeled March 1, 2019 credit at $72.77 per Wabtec share, labelled as an assumption (recommended).
- [x] **Step 3 (Done) — Register the answer.** Add a dated "Owner-approved GE–Wabtec accounting amendment" section to the [brief](../../../research/stock-signals/insider-cluster-filed-time/2026-12-12-insider-cluster-filed-time-brief.md) with the three rules and the evidence level for rule 3, before any code or score. Update the evidence note, the roadmap row "Establish the GE spin-off holding treatment" and [next steps](../../next_steps.md) in the same commit.

### Task 2 — Spin-off support in the score book

**Files:**
- Modify: `research/stock-signals/insider-cluster-filed-time/code/insider_score_book.py`
- Test: `research/stock-signals/insider-cluster-filed-time/code/tests/test_insider_score.py`

**Interfaces:**
- Produces: `SpinOff` (frozen dataclass: `parent: str`, `child: str`, `ex_day: pd.Timestamp`, `ratio: float`, `value_per_child: float`, `cash_per_child: float`, `cash_pay_day: pd.Timestamp`).
- Produces: `Market.spin_offs: tuple[SpinOff, ...] = ()`.
- Produces: `StudyBook.receive_in_kind(symbol: str, qty: float, value: float, day: pd.Timestamp) -> None`, which opens a lot at `value` per share, records qualified-dividend income of `qty * value`, and adds no cash.
- Consumes: `TaxLotBook.buy`, `TaxLotBook.sell`, `StudyBook.receive`, `Account._distributions`, `Account._exit`.

Hand-check numbers for every test: `ratio=0.02`, `value_per_child=80.0`, `cash_per_child=72.0`, tax 20% on dividends, 37% short-term.

- [x] **Step 1 (Done) — Write the failing tests.**
  - `test_spin_off_whole_shares_open_a_lot_and_add_income_without_cash`: parent quantity 100.0 gives 2.0 child shares at basis 80.0; income 160.0; cash unchanged; `reserve()` rises by 32.0.
  - `test_fraction_cash_is_a_receivable_until_its_pay_day`: parent quantity 130.0 gives 2.0 whole shares and a 0.6-share fraction. Income is 2.6 × 80.0 = 208.0. Cash of 0.6 × 72.0 = 43.20 arrives only on `cash_pay_day`, appears as a receivable in daily capital before then, and realizes a short-term loss of 0.6 × (80.0 − 72.0) = 4.80.
  - `test_unopened_parent_position_gets_nothing`: no parent shares on `ex_day`, so no child lot, income or cash.
  - `test_child_shares_leave_with_the_parent_exit_and_use_no_slot`: the child lot is sold at the parent's exit close with registered costs, and `len(account.positions)` is unchanged by the spin-off.
  - `test_child_dividend_after_exit_arrives_once`: a child distribution with ex-day before the exit and pay-day after it adds cash once, on its pay day.
  - `test_wash_sale_defers_loss_for_a_child_buy_eight_days_after_exit`: a loss sale of the child lot followed by an independent child buy eight calendar days later leaves `reserve()` equal to the no-loss reserve.
  - `test_child_value_is_not_counted_before_the_ex_day`: daily marks on the day before `ex_day` exclude the child.
- [x] **Step 2 (Done) — Run them and confirm they fail.** The targeted wrapper run selected all seven tests by name. All seven failed on missing `SpinOff` or `receive_in_kind`.
- [x] **Step 3 (Done) — Implement the signatures above.** `Account` applies spin-offs at each session's start with the same entitlement-before-open rule as distributions, delivers `floor(parent_qty * ratio)` child shares, queues the fraction cash as a receivable paid on `cash_pay_day`, and sells every child lot when its parent position exits. Use the rule answers from Task 1; if rule 1 or 3 changes, change only the exit hook or the receivable date and rate.
- [x] **Step 4 (Done) — Run the score tests and confirm they pass.** All 35 targeted score tests passed. Ruff and the study structure check passed.
- [x] **Step 5 (Done) — Independent review.** One independent reviewer checked the Task 2 score-book diff and raised two fixes: binding spin-off child marks to child security identity, ex-day eve CRSP reference close (within `1e-6`) and 1% CRSP close agreement, and restricting spin-off reserve funding sales to the strategy arm. Both fixes were committed with failing-first tests at `25dcd869` (95 targeted study tests passed; the input checks, review fixes and preflight were self-reviewed).

### Task 3 — Sourced spin-off record in the verified bundle

**Files:**
- Create: `research/stock-signals/insider-cluster-filed-time/evidence/stock_spin_offs.json`
- Modify: `research/stock-signals/insider-cluster-filed-time/code/insider_amended_inputs.py`, `research/stock-signals/insider-cluster-filed-time/code/insider_score.py`
- Test: `research/stock-signals/insider-cluster-filed-time/code/tests/test_amended_insider_inputs.py`

**Interfaces:**
- Consumes: `SpinOff` from Task 2.
- Produces: `load_spin_offs(path: Path) -> tuple[SpinOff, ...]` in `insider_amended_inputs.py`, which validates each record's source fingerprints before returning it; `--spin-offs PATH` on the scorer; `Market(..., spin_offs=...)`.

- [x] **Step 1 (Done) — Write the failing tests.** `test_spin_off_record_clears_the_matching_holding` (extend the existing `test_known_price_only_spin_off_stays_blocked_and_cash_reconciles`: it stays blocked with no record, clears with a matching record); `test_spin_off_record_with_wrong_ratio_date_or_fingerprint_stays_blocked`; `test_spin_off_record_for_another_issuer_clears_nothing`.
- [x] **Step 2 (Done) — Run them and confirm they fail.** The targeted wrapper run failed all five cases, including the three variants of the wrong-record test, on the missing loader or bundle argument.
- [x] **Step 3 (Done) — Write `stock_spin_offs.json`.** The GE to WAB record uses the February 26, 2019 ex-date, 0.005371 ratio and $78.06 reporting value. It labels the $72.77 March 1 payment rule `modeled_assumption` and binds retained sources to their checked SHA-256 digests. See the [evidence note](../../../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-ge-wabtec-followup.md).
- [x] **Step 4 (Done) — Implement `load_spin_offs` and the `--spin-offs` option.** Reuse the existing independent spin-off calculation check in `insider_amended_inputs.py`. The option adds evidence fields only when supplied.
- [x] **Step 5 (Done) — Run the bundle tests and confirm they pass, then commit.** All 31 bundle tests, 35 score tests and 11 phase-format tests passed through the targeted wrapper. Ruff lint, Ruff format and `scripts/study.py check` passed. The retained record supplied all 59 required Wabtec sessions. Self-reviewed.

### Task 4 — Rerun the preflight and report

- [x] **Step 1 (Done) — Run the evidence-only preflight.** Ran through `scripts/run_capped.sh` on clean checkout `25dcd869` with `--preflight-only --eval-start 2015-01-02 --eval-end 2024-12-31`, membership `db:4`, release `1`, `--dead-stock-loss 1.0`, the pinned State Street workbook, the verified action bundle and `evidence/stock_spin_offs.json`. Result: `preflight_passed`, 120 of 120 holdings and SPY cleared, `failed_checks = []`, `scoring_runs = 0`. Saved at `/media/thesix/ggTrader-data/insider-ge-wabtec-preflight-2026-12-15/stock_accounting_preflight_ge_wabtec.json` (SHA-256 `9583351d6ee53d3b9f117e014655c2f3e366dc24dfedec445eabce444776824f`).
- [x] **Step 2 (Done) — Re-derive the counts.** The cleared holdings (120 of 120), GE rows, and Wabtec spin-off record were verified against the saved JSON and confirmed again in the registered score's `input_checks` block (`verified_holding_action_coverage = 120`, `spin_off_exit = 1`).
- [x] **Step 3 (Done) — Write the dated report and update the docs.** Added [evidence/2026-12-15-insider-ge-wabtec-preflight.md](../../../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-ge-wabtec-preflight.md), ticked Task 3 follow-up Step 2 in the [price verification plan](2026-12-14-insider-price-verification.md), and updated the roadmap rows, [next steps](../../next_steps.md), changelog, study README, `study.toml`, and `STUDIES_MIN_COLLECTED` on `main`.
- [x] **Step 4 (Done) — Merge and push.** Merged to `main` (`origin/main` at `fe581f0b`), obtained owner authorization, and ran the single registered score once on 2026-12-17 ([score report](../../../research/stock-signals/insider-cluster-filed-time/2026-12-17-insider-cluster-filed-time.md)).
