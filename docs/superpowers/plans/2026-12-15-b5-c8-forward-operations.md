# B5 and C8 Forward Operations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give C8 (the SPY and SSO leverage study) the same daily health check, ledger backups, payout-receipt intake and close-out path that B5 (the SPY and BIL volatility study) already has, and run both studies on one shared calendar through their `2027-09-30` score end and `2028-06-30` tax-settlement cutoff.

**Architecture:** Both studies are prospective: read-only timers append raw prices and dividend records to a hash-chained ledger, and one replay scores the arms after the window closes. B5's close-out plan already builds the checks for B5. This plan copies those four pieces to C8 (check, backup, supplements, close-out) as C8-named study files, reuses the shared ledger library, and adds one shared calendar. It does not change either registration.

**Tech Stack:** Python 3.12, `ggTrader.lab.etf_capture` and `etf_provider_adapter`, systemd user timers, `scripts/run_tests.sh`, `scripts/study.py`, `scripts/verify_pins.py`, Ruff.

**Spec:** [B5 close-out plan](2026-12-10-b5-close-out.md) (the pattern to copy), [C8 completion plan](2026-12-09-c8-completion.md), the [C8 registration](../../../research/allocation/sso-allocation-review/_sso_allocation_prospective_registration.json) and the [B5 registration](../../../research/allocation/b5-volatility-overlay/_b5_volatility_overlay_prospective_registration.json).

## What is fixed and cannot move

Both registrations stand. Changing a value needs a written, dated owner amendment, never an edit.

| | B5 (`SPY` + `BIL`) | C8 (`SPY` + `SSO`) |
|---|---|---|
| First scored session | `2026-12-11` | `2026-12-10` |
| Last scored session | `2027-09-30` | `2027-09-30` |
| Tax-settlement cutoff | `2028-06-30 23:59:59` Eastern | `2028-06-30 23:59:59` Eastern |
| Arms and cash | 3 arms, `$10,000` each | 6 arms (`spy`, `70_30`, `85_15`, `static_125`, `static_150`, `sso`), `$10,000` each |
| Ledger | `data/b5_option_a/prospective-b5-2026-12-11` | `data/c8_option_a/prospective-c8-2026-12-10` (pin `a175f114...`) |
| Captures | 08:40 and 20:20 Eastern | 20:30 Eastern only |
| Health check, backups, receipt intake | Built (B5 close-out Tasks 1 and 2) | **None. This plan builds them.** |

## Global Constraints

- The production paper trader and its cron stay stopped. Neither study places an order or calls Alpaca. Market data costs `$0/month` (Massive Stocks Basic plus State Street and ProShares files); any paid source needs the owner's separate approval.
- The collector timers run the files in `/home/flynn/ggTrader`, not a worktree. A pinned file (listed under `provenance.code_sha256` in each registration, including C8's `option_a_pilot.py` and `run.py`) changes only through a recorded amendment. New C8 files are added beside them and are not pinned.
- Every ledger append or copy takes the same lock the C8 capture holds (`flock` on `%t/ggtrader-c8-capture.lock` plus the ledger-directory lock) so the chain never forks.
- Never read performance numbers from a replay before Stage 6 (Close). Interim replays are plumbing checks: write to a scratch path and read only the exit code and error text.
- Never backfill a missed decision. A late or missing session is reported as it happened.
- Tests only through `scripts/run_tests.sh`, targeted paths. One heavy job at a time; exit 75 means wait. Library basenames stay unique across studies (`c8_`-prefixed names only). No personal details in any file.
- One independent reviewer from a different vendor than the builder, per the owner's 2026-12-10 decision; older plans say two. Disclose every other check as self-review. When Gemini quota allows, Gemini builds and Claude manages. Update the roadmap, next steps and changelog in the same commit as each status change.
- Words for the owner: plain, each technical term defined at first use. A fund that passes income to holders is a regulated investment company (RIC); its tax-character file says how much of each payout is ordinary income and how much is taxed at the lower qualified rate.

## Stages and gates

| Stage | Covers | Calendar | Status |
|---|---|---|---|
| Stage 1 (Collect daily) | Timers append prices and dividends | `2026-12-10` to `2027-09-30` | Running |
| Stage 2 (Bring C8 to B5's standard) | Tasks 1 to 3 | Before the first C8 payout is due | Running |
| Stage 3 (Stay healthy) | Daily check, monthly plumbing replays | Through `2027-09-30` | Planned |
| Stage 4 (Score window ends) | Last capture, ledger frozen | `2027-09-30` | Planned |
| Stage 5 (Settle taxes) | Receipts, tax-character rows | `2027-10-01` to `2028-06-30` | Planned |
| Stage 6 (Close) | Final replay, reports, review, shutdown | July 2028 | Planned |

| Gate | Who clears it | Why it matters |
|---|---|---|
| Gate 1 (C8 receipt rule) | Owner, in plain words | Decides what "cash arrived" means for pretend accounts. B5's answer (2026-12-10) was the modeled receipt on the published payable date. Recommend the same for C8, so the two studies are comparable. **Decided 2026-12-17:** the owner chose the same modeled receipt as B5. |
| Gate 2 (First C8 tax-character files) | Evidence: State Street and ProShares publish a file covering a payout in the window | Task 3 cannot be built against a real file before then |
| Gate 3 (Close review) | One independent reviewer | Nothing closes on self-review alone |

## Review Focus

- **Early close or holiday:** a half-day or closed session must not look like a missed capture (Task 1, test `test_holiday_and_early_close_are_not_gaps`).
- **SSO or SPY split inside the window:** a split record with no matching action coverage fails the check instead of passing quietly (Task 1, `test_split_without_action_coverage_fails`).
- **Backup taken mid-append:** a copy made while a capture holds the lock waits or exits cleanly, never copying half a record (Task 2, `test_backup_waits_for_capture_lock`).
- **Live timer units drift from the repo copies:** the check compares them byte for byte (Task 1, `test_unit_drift_is_reported`).
- **Unrepairable gap alarms every weekday:** an acknowledged-problems list silences the alert without hiding the line (Task 1, `test_acknowledged_problem_is_reported_not_failed`).

---

### Task 1: C8 daily ledger check and alerts

**Files:**
- Create: `research/allocation/sso-allocation-review/code/c8_ledger_check.py`, `research/allocation/sso-allocation-review/code/c8_capture_lock.py`
- Create: `deploy/c8_capture/` with copies of the live C8 capture service and timer, plus `ggtrader-c8-ledger-check.service`, `ggtrader-c8-ledger-check.timer` (Monday to Friday 08:00 Eastern, `Persistent=false`) and `ggtrader-c8-ledger-check-alert.service` (Telegram, `OnFailure`)
- Modify: the live `ggtrader-c8-capture.service` gets `OnFailure=ggtrader-c8-ledger-check-alert.service` (units live in `~/.config/systemd/user/`; the unit file is not a pinned study file)
- Test: `research/allocation/sso-allocation-review/code/tests/test_c8_ledger_check.py`

**Interfaces:**
- Consumes: `etf_capture.verify_ledger`, the adapter's `_nyse_close`, `option_a_pilot._read_pin_payload`, and B5's `b5_ledger_check.py` as the pattern (read it first; copy its structure, not its imports, so no study imports another study's code).
- Produces: `check_ledger(ledger_root: Path, pin_file: Path, registration: dict, repo_root: Path, today: date, *, acknowledged: list[str] | None = None) -> list[str]` (empty list means healthy) and `main(argv: list[str]) -> int` (exit `0` healthy, `1` problems). `c8_capture_lock.capture_lock(ledger_root: Path)` takes both locks.
- Checks, for every NYSE session from `2026-12-09` (the signal baseline) to the day before `today`, capped at the terminal cutoff date: SPY and SSO prices stamped at or after the close; evening action coverage (`split` and `distribution`); pin and hash chain; every pinned file hash in the C8 registration; payouts past their pay date with no receipt; live unit files equal to the `deploy/c8_capture/` copies. A lock held by a running capture prints `skipped: capture in progress` and exits `0`.

- [x] **Step 1 (Done) — Write the failing tests.** `test_healthy_ledger_returns_empty`, `test_missing_session_is_named`, `test_price_before_close_is_rejected`, `test_holiday_and_early_close_are_not_gaps`, `test_split_without_action_coverage_fails`, `test_unit_drift_is_reported`, `test_acknowledged_problem_is_reported_not_failed`, `test_busy_lock_skips_with_exit_zero`, `test_pinned_file_hash_change_is_reported`. Build fixtures by copying the B5 check's test helpers.
- [x] **Step 2 (Done) — Run them and confirm they fail.** Run `scripts/run_tests.sh research/allocation/sso-allocation-review/code/tests/test_c8_ledger_check.py`. Expected: failures naming `check_ledger` as undefined.
- [x] **Step 3 (Done) — Implement the module, lock helper and unit files.** Use B5's rules for what counts as late, skipped or acknowledged. Telegram alerts go through `OnFailure` units, not the script.
- [x] **Step 4 (Done) — Run the tests, Ruff and `scripts/study.py check research/allocation/sso-allocation-review`.** Expected: all pass.
- [x] **Step 5 (Done) — Install and run once by hand.** Installed 2026-12-16. After the owner-approved amendment for four shared files, the live run exits `0` (healthy, 0 problems).
- [x] **Step 6 (Done) — One independent review, then merge to the owner's checkout.** Review done (no Critical or Important findings, two Minor fixed); merged as `ac569c11`. The timers run files from `/home/flynn/ggTrader`, so the script must be there first.

### Task 2: C8 ledger backups

**Files:**
- Create: `research/allocation/sso-allocation-review/code/c8_ledger_backup.py`, `deploy/c8_capture/ggtrader-c8-ledger-backup.service`, `deploy/c8_capture/ggtrader-c8-ledger-backup.timer`
- Test: `research/allocation/sso-allocation-review/code/tests/test_c8_ledger_backup.py`

**Interfaces:**
- Consumes: `c8_capture_lock.capture_lock` and `etf_capture.verify_ledger`.
- Produces: `backup_ledger(ledger_root: Path, pin_file: Path, destinations: list[Path]) -> list[Path]`, returning each verified copy's folder; `main(argv: list[str]) -> int`.

- [x] **Step 1 (Done) — Write the failing tests.** `test_backup_copies_and_verifies_chain`, `test_backup_waits_for_capture_lock`, `test_corrupt_copy_is_rejected_and_removed`, `test_existing_backup_is_never_overwritten`.
- [x] **Step 2 (Done) — Run them, confirm failure, then implement `backup_ledger`.** Copy under both locks to a new timestamped folder per destination, rehash, and verify the copy's chain. Timer: Monday to Friday `20:50` Eastern, matching B5's second backup slot. Destinations: `~/c8-ledger-backups` and `/media/thesix/ggTrader-data/c8-ledger-backups` (the owner said on 2026-12-10 that any number of copies is allowed).
- [x] **Step 3 (Done) — Run tests, Ruff and the study check; install and enable the timer; confirm the first copy verifies.** Installed 2026-12-17; the first run wrote 42 verified files to `~/c8-ledger-backups/20261217T165348Z` and `/media/thesix/ggTrader-data/c8-ledger-backups/20261217T165348Z`.
- [x] **Step 4 (Done) — Commit after the Task 1 review covers it.** One independent review (different Gemini model, reading only): no Critical or Important findings; two Minor fixed; merged.

### Task 3: C8 payout receipts and tax-character intake

Receipts wait for Gate 1 (C8 receipt rule). Tax-character files wait for Gate 2 (First C8 tax-character files).

**Files:**
- Create: `research/allocation/sso-allocation-review/code/c8_settlement_supplements.py`
- Test: `research/allocation/sso-allocation-review/code/tests/test_c8_settlement_supplements.py`

**Interfaces:**
- Consumes: `etf_capture.capture_raw`, `c8_capture_lock.capture_lock`, B5's `b5_settlement_supplements.py` as the pattern.
- Produces: `append_c8_receipt(ledger_root: Path, pin_file: Path, *, instrument: str, event_id: str, actual_date: date, observed_at: datetime, observed_per_share: float, receipt_id: str, revision: str) -> dict`; later `append_c8_classification(ledger_root: Path, pin_file: Path, *, instrument: str, event_id: str, tax_year: int, facts: dict, source_file: Path, available_at: datetime) -> dict`; `main(argv: list[str]) -> int` with `--mode receipt` and `--mode classification`, `--auto-from-payable`.

- [x] **Step 1 (Done) — Ask the owner Gate 1 (C8 receipt rule) in plain words.** Answered 2026-12-17: same modeled receipt as B5. The six C8 arms are pretend accounts, so no bank deposit exists to observe. Recommendation: record each receipt on the published payable date at the published per-share amount, labelled "modeled receipt, not a bank deposit", exactly as for B5. Record the answer as a dated section in the C8 prospective proposal.
- [x] **Step 2 (Done) — Write the failing receipt tests.** `test_receipt_appends_and_updates_sidecar`, `test_receipt_before_payable_date_rejected`, `test_receipt_for_unknown_event_rejected`, `test_duplicate_receipt_id_rejected`, `test_append_holds_capture_lock`, `test_replayed_bundle_contains_receipt`, plus dry-run default and pre-payable-date checks (`45` targeted tests in `test_c8_settlement_supplements.py`).
- [x] **Step 3 (Done) — Implement `append_c8_receipt`, run tests, dry-run `--auto-from-payable` on a scratch copy of the live ledger.** Built `c8_settlement_supplements.py` (C8 capture lock, `"modeled receipt, not a bank deposit"` label, dry-run default with explicit `--commit`), passed all `45` targeted tests, and confirmed `No due receipts.` on a scratch copy of the live 52-record ledger (`48d694e3...`).
- [ ] **Step 4 (Blocked) — Save the first State Street (SPY) and ProShares (SSO) tax-character files with SHA-256 and first-seen time**, then write fixtures from them. If no file exists, this step stays Blocked; do not invent one.
- [ ] **Step 5 (Blocked) — Write failing classification tests and implement `append_c8_classification`.** Tests: `test_classification_rows_match_published_percentages`, `test_unmodeled_component_fails_closed` (capital gain or return of capital above zero), `test_later_revision_supersedes_without_rewriting_history`.
- [ ] **Step 6 (Planned) — Run tests and Ruff; one independent review; commit.**

### Task 4: December 18 declaration check for both studies

Time-critical: SPY's Q4 payout is expected to go ex-dividend on Friday `2026-12-18`. B5 already has a one-shot reminder timer (`ggtrader-b5-q4-reminder`); C8 has none.

- [x] **Step 1 (Done) — Add a one-shot C8 reminder** `deploy/c8_capture/ggtrader-c8-q4-reminder.service` and `.timer` (`OnCalendar=2026-12-18 21:00:00 America/New_York`, after the 20:30 capture), copied from B5's pair with SPY and SSO wording.
- [ ] **Step 2 (Planned) — After each study's 2026-12-18 capture, check that the captured SPY record carries `declaration_date` and `record_date`.** Read the ledger only. If Massive omits them, attach an attested declaration record from the issuer (State Street for SPY and BIL, ProShares for SSO) before year end, using each study's supplement tool, and say so in the changelog.
- [ ] **Step 3 (Planned) — Record the result for both studies** in next steps and the changelog.

### Task 5: Shared calendar and monthly plumbing replays


Open risk found in the Task 3 review (2026-12-17): C8's pinned `option_a_pilot.py` and `etf_provider_adapter.py` read a payout receipt's amount from `observed_amount` and only use `observed_per_share` for B5. A payout that is declared in one year and paid in the next (SPY's Q4 payout, paid in January 2027) may therefore need an owner-approved amendment to those two pinned files before the January replay accepts a C8 receipt. Test this on a scratch copy before the first January payable date and ask the owner before changing any pinned file.

- [ ] **Step 1 (Planned) — Add one combined calendar** to [next steps](../next_steps.md) listing both studies' dates from the table below, replacing the two separate paragraphs' scattered dates. Keep each study's fixed values in its own registration.
- [ ] **Step 2 (Planned) — Each last session of the month, run both plumbing replays** to a scratch path and read only the exit code and error text. Check ledger disk use and that no pinned file hash changed. A failure is reported the same day.

| When | What |
|---|---|
| `2026-12-18` | SPY Q4 ex-date; Task 4 |
| `2026-12-31` | Year-end tax assessment falls inside both windows |
| January 2027 | First BIL and SPY Q4 payable dates (B5); first SSO payouts (C8). Run each study's receipt intake |
| On publication | First tax-character files clear Gate 2 (First C8 tax-character files) for C8 and B5's Gate 2 |
| `2027-09-30` | Last scored session. Last capture, verify both pins, freeze both ledgers. Captures keep running until `2028-06-30` because dividends and tax facts still matter |
| `2027-12-31` | Year-end assessment for 2027 |
| `2028-06-30 23:59:59` Eastern | Terminal cutoff. Anything unreceived or unclassified is reported as unresolved |

### Task 6: Close both studies (Stage 6 (Close), after `2028-06-30`)

B5's close is already written as [B5 close-out Tasks 4 and 5](2026-12-10-b5-close-out.md). This task adds C8's and one joint summary.

**Files:**
- Create: `research/allocation/sso-allocation-review/_sso_allocation_prospective_results.json`, `research/allocation/sso-allocation-review/<YYYY-MM-DD>-sso-allocation-prospective.md`, a plain-words reading edition for each study, and one joint two-study summary beside the roadmap
- Modify: both `study.toml` files, `research/RESEARCH_SNAPSHOT.md`, roadmap, next steps, changelog, history

- [ ] **Step 1 (Planned) — Verify and stop C8's ledger.** `c8_ledger_check.py` exits `0` with `today` after the cutoff and the sidecar pin equals the last pin in the changelog. Disable the C8 timers. Copy the ledger to a read-only scratch folder and hash it.
- [ ] **Step 2 (Planned) — Run the C8 canonical replay once** with `--eval-start 2026-12-10 --eval-end 2027-09-30 --settlement-cutoff 2028-06-30T23:59:59-04:00` and the ledger copy. Write the results JSON with provenance.
- [ ] **Step 3 (Planned) — Check every figure** that will reach a report against the raw JSON. Name `descriptive_only`, halts and failed checks as measured.
- [ ] **Step 4 (Planned) — Write the C8 report and both reading editions.** State the dates, all arms, every result that did not beat `SPY`, collapse or ruin flags at their measured size, leverage labelled against production `1.0`, the late-record count, the modeled-receipt basis, and what the study cannot say. Then the joint summary: what each study found, with no cross-study claim the two sets of arms cannot support.
- [ ] **Step 5 (Planned) — Run `scripts/study.py close`, `scripts/study.py check`, `scripts/verify_pins.py --summary` (expect `FAIL=0`), Ruff, one independent review, and `scripts/run_tests.sh --full` once.** Clear Gate 3 (Close review) only with zero open Critical or Important findings.
- [ ] **Step 6 (Planned) — Reconcile docs, archive the scratch copy once the hash-verified copy is on `/media/thesix`, and commit.** Push only if the owner says so.

---

## What if

| Case | What happens |
|---|---|
| A timer misses a day | The check names the date. Run the same capture command by hand the next morning. The replay treats a late record as the code defines; nothing is backfilled to look on time. |
| Massive changes its terms or ends the free tier | Stop and ask the owner. A paid or different source is a new decision. |
| State Street or ProShares changes a workbook layout | The parser fails closed. Fix by amendment and keep the old file. |
| A tax-character file is not published before `2028-06-30` | That arm closes with settlement unresolved, said in the report's first paragraph. |
| SSO splits or SPY splits in the window | The check reports it; the accounting handles whole-share splits and stops on fractions, as the registered code defines. Tell the owner the same day. |
| The owner wants to stop early | A written, dated decision. The study is reported as a partial window and not scored as complete. |
| A pinned file proves wrong | Report the defect and its size, fix by recorded amendment, rerun affected replays, keep earlier output as history. |

## Self-Review

- **Spec coverage:** every gap between B5 and C8 (check, alerts, backups, receipts, tax-character intake, Q4 declaration, calendar, close) has a task. B5's own remaining tasks stay in its close-out plan and are referenced, not repeated.
- **Step scan:** each step names a test, signature, command or file. Task 3's tax-character steps cannot name a fixture because the real files do not exist yet; they are marked Blocked, not guessed.
- **Type consistency:** `check_ledger`, `backup_ledger`, `append_c8_receipt` and `append_c8_classification` each have one signature across tasks.
- **Review Focus:** all five items are tied to a named test in Tasks 1 and 2.
- **Open items I could not confirm from the repo:** the real payout dates, whether Massive supplies `declaration_date` for SPY and SSO, whether ProShares publishes a parseable tax-character file, and whether C8's existing capture records already carry action coverage on the evening run.
