# Insider GE–Wabtec Accounting Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans for implementation. Track each step with its checkbox and status word.

**Status** Running. The owner approved the recommended rules on 2026-12-15 (Task 1, Owner decision on the three GE–Wabtec rules). Task 2 (Spin-off support in the score book) is next.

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
- [x] **Step 3 (Done) — Register the answer.** Add a dated "Owner-approved GE–Wabtec accounting amendment" section to the [brief](../../../research/stock-signals/insider-cluster-filed-time/2026-12-12-insider-cluster-filed-time-brief.md) with the three rules and the evidence level for rule 3, before any code or score. Update the evidence note, the roadmap row "Establish the GE spin-off holding treatment" and [next steps](../next_steps.md) in the same commit.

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

- [ ] **Step 1 (Planned) — Write the failing tests.**
  - `test_spin_off_whole_shares_open_a_lot_and_add_income_without_cash`: parent quantity 100.0 gives 2.0 child shares at basis 80.0; income 160.0; cash unchanged; `reserve()` rises by 32.0.
  - `test_fraction_cash_is_a_receivable_until_its_pay_day`: parent quantity 130.0 gives 2.0 whole shares and a 0.6-share fraction. Income is 2.6 × 80.0 = 208.0. Cash of 0.6 × 72.0 = 43.20 arrives only on `cash_pay_day`, appears as a receivable in daily capital before then, and realizes a short-term loss of 0.6 × (80.0 − 72.0) = 4.80.
  - `test_unopened_parent_position_gets_nothing`: no parent shares on `ex_day`, so no child lot, income or cash.
  - `test_child_shares_leave_with_the_parent_exit_and_use_no_slot`: the child lot is sold at the parent's exit close with registered costs, and `len(account.positions)` is unchanged by the spin-off.
  - `test_child_dividend_after_exit_arrives_once`: a child distribution with ex-day before the exit and pay-day after it adds cash once, on its pay day.
  - `test_wash_sale_defers_loss_for_a_child_buy_eight_days_after_exit`: a loss sale of the child lot followed by an independent child buy eight calendar days later leaves `reserve()` equal to the no-loss reserve.
  - `test_child_value_is_not_counted_before_the_ex_day`: daily marks on the day before `ex_day` exclude the child.
- [ ] **Step 2 (Planned) — Run them and confirm they fail.** Run `scripts/run_tests.sh --studies research/stock-signals/insider-cluster-filed-time/code/tests/test_insider_score.py -k spin_off`. Expected: failures naming `SpinOff` as undefined.
- [ ] **Step 3 (Planned) — Implement the signatures above.** `Account` applies spin-offs at each session's start with the same entitlement-before-open rule as distributions, delivers `floor(parent_qty * ratio)` child shares, queues the fraction cash as a receivable paid on `cash_pay_day`, and sells every child lot when its parent position exits. Use the rule answers from Task 1; if rule 1 or 3 changes, change only the exit hook or the receivable date and rate.
- [ ] **Step 4 (Planned) — Run the score tests and confirm they pass.** Run the same command without `-k`, then Ruff check and format, then `.venv/bin/python scripts/study.py check research/stock-signals/insider-cluster-filed-time`. Expected: all pass, no new Ruff errors.
- [ ] **Step 5 (Planned) — One independent review, then commit.** One reviewer reads the diff and the hand-check arithmetic. The lead verifies each fix. Commit with the test count in the message.

### Task 3 — Sourced spin-off record in the verified bundle

**Files:**
- Create: `research/stock-signals/insider-cluster-filed-time/evidence/stock_spin_offs.json`
- Modify: `research/stock-signals/insider-cluster-filed-time/code/insider_amended_inputs.py`, `research/stock-signals/insider-cluster-filed-time/code/insider_score.py`
- Test: `research/stock-signals/insider-cluster-filed-time/code/tests/test_amended_insider_inputs.py`

**Interfaces:**
- Consumes: `SpinOff` from Task 2.
- Produces: `load_spin_offs(path: Path) -> tuple[SpinOff, ...]` in `insider_amended_inputs.py`, which validates each record's source fingerprints before returning it; `--spin-offs PATH` on the scorer; `Market(..., spin_offs=...)`.

- [ ] **Step 1 (Planned) — Write the failing tests.** `test_spin_off_record_clears_the_matching_holding` (extend the existing `test_known_price_only_spin_off_stays_blocked_and_cash_reconciles`: it stays blocked with no record, clears with a matching record); `test_spin_off_record_with_wrong_ratio_date_or_fingerprint_stays_blocked`; `test_spin_off_record_for_another_issuer_clears_nothing`.
- [ ] **Step 2 (Planned) — Run them and confirm they fail.** Run `scripts/run_tests.sh --studies research/stock-signals/insider-cluster-filed-time/code/tests/test_amended_insider_inputs.py -k spin_off`. Expected: failures naming `load_spin_offs` or the unmatched record.
- [ ] **Step 3 (Planned) — Write `stock_spin_offs.json`.** One record: GE to WAB, ex-day `2019-02-26`, ratio `0.005371`, reporting value `78.06`, the cash rate and pay date approved in Task 1 with an `evidence_level` of `agent_notice`, `broker_statement` or `modeled_assumption`, and the source URLs with SHA-256 from the [evidence note](../../../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-ge-wabtec-followup.md).
- [ ] **Step 4 (Planned) — Implement `load_spin_offs` and the `--spin-offs` option.** Reuse the existing independent spin-off calculation check at `insider_amended_inputs.py` line 484 onward. Keep the baseline output byte-identical when the option is omitted.
- [ ] **Step 5 (Planned) — Run the bundle tests and confirm they pass, then commit.** Expected: all pass, Ruff clean, `scripts/study.py check` OK.

### Task 4 — Rerun the preflight and report

- [ ] **Step 1 (Planned) — Run the evidence-only preflight.** Run `scripts/run_capped.sh` on a clean checkout with the scorer's `--preflight-only --eval-start 2015-01-02 --eval-end 2024-12-31`, the registered membership and release, the pinned State Street workbook at `--spy-distributions`, the verified bundle at `--cash-distribution-evidence`, `--spin-offs`, and a fresh `--out`. Expected: 120 of 120 holdings cleared and SPY passing, with `scoring_runs = 0`. If any holding fails, publish the failed checks and measured counts and stop.
- [ ] **Step 2 (Planned) — Re-derive the counts.** The lead recounts the cleared holdings and the GE row from the saved JSON, not from the builder's summary.
- [ ] **Step 3 (Planned) — Write the dated report and update the docs.** Add the preflight result to the evidence folder, tick Task 3 follow-up Step 2 in the [price verification plan](2026-12-14-insider-price-verification.md), and update the roadmap rows, [next steps](../next_steps.md), changelog and study card in the same commit. Bump `STUDIES_MIN_COLLECTED` in `tests/tiers.py` to the measured study-tier count after the lead runs `scripts/run_tests.sh --studies`.
- [ ] **Step 4 (Planned) — Merge and push.** The lead runs `scripts/run_tests.sh --full`, merges `feat/insider-price-verification` to `main`, pushes, and confirms CI is green. Then ask the owner for a plain-word go-ahead to run the single registered score (the price verification plan's Task 4).
