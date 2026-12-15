# Insider Price Gap Recovery Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans for implementation. Track each step with its checkbox and status word.

**Status** Done. The price check passed with 120 of 146 entries. Accounting is the next phase.

**Goal** Recover at least 19 verified opening and exit price pairs for the registered insider cluster-buying rule.

**Approach** Keep the reviewed evidence at `46b13772` as the baseline. Reuse the study's verifier to check independent proof of price adjustments and merge in missing Yahoo prices for the eligible entries. Fastenal and the remaining corporate-action research can proceed alongside preparation of the Yahoo capture. Reconcile all three tasks in one new verification result.

**Tools** The study's Python verifier, standard `yfinance` from `uv.lock`, retained CRSP prices, and issuer or exchange records.

**Specification** The [registered rule and amendments](../../../research/stock-signals/insider-cluster-filed-time/2026-12-12-insider-cluster-filed-time-brief.md), [price verification plan](2026-12-14-insider-price-verification.md), [reviewed feasibility note](../../../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-14-insider-cluster-filed-time-amendment.md), and [146-row verification baseline](../../../research/stock-signals/insider-cluster-filed-time/_stock_price_verification.json).

## Fixed scope and decision rule

- Pin `--eval-start 2015-01-02`, `--eval-end 2024-12-31`, membership `db:4` with SHA-256 `0d1cfd8f45f2fdea430b1edcd081c68ee7a5ed589bfbbb7c7aab289a8069e7c5`, combined release 1 and `--dead-stock-loss 1.0`. Keep all 146 entries keyed by SEC issuer ID, filing accession and opening session.
- An entry passes when Yahoo's exact opening and exit prices can be verified in the share units traded on those dates. Require the opening timestamp, matching raw chart and CSV quotes, independently supported price adjustments, and agreement with both dated CRSP closes within an inclusive 1% tolerance. CRSP's opening-day close corroborates the share units of the Yahoo open.
- Start from 101 verified entries. The four Fastenal entries and ten missing quote pairs could raise that to 115. Task 3 therefore needs at least five more entries under that scenario. Use the actual count after Tasks 1 and 2 to calculate `max(0, 120 - verified_count)`.
- Keep the original reports, raw JSON and capture files intact. Write fresh outputs with code and input fingerprints. Inspect the live schema read-only before any new query. Keep the production paper trader and its cron stopped, and send no broker orders.
- Below 120, publish the exact shortfall and keep accounting and scoring blocked. At 120 or more, hand off to the [registered accounting checks](2026-12-14-insider-price-verification.md#task-3--verify-actions-and-the-scoring-gate). This plan ends at price verification with `scoring_runs = 0`.

## Files and checks

| File | Role |
|---|---|
| [insider_amended_inputs.py](../../../research/stock-signals/insider-cluster-filed-time/code/insider_amended_inputs.py) | Additive verifier inputs and per-entry evidence |
| [capture_yahoo_stock_inputs.py](../../../research/stock-signals/insider-cluster-filed-time/code/capture_yahoo_stock_inputs.py) | Optional six-ticker capture using the existing standard client |
| [Study evidence](../../../research/stock-signals/insider-cluster-filed-time/evidence) | New `stock_price_adjustments.json` and dated decision note |
| [Study root](../../../research/stock-signals/insider-cluster-filed-time) | New `_stock_price_gap_recovery.json` and study card links |
| [Study tests](../../../research/stock-signals/insider-cluster-filed-time/code/tests) | Focused verifier and capture cases in the existing test modules |

Run targeted checks with `scripts/run_tests.sh --studies`, passing the affected test file paths. Run Ruff and `.venv/bin/python scripts/study.py check research/stock-signals/insider-cluster-filed-time`. Run the live verifier with `scripts/run_capped.sh` on a clean checkout. The lead re-derives the counts from the saved entry rows. Before any merge, follow the [repository test and review rules](../../../AGENTS.md). Record each completed step and its roadmap status together, and update next steps and the changelog when the evidence changes.

### Task 1 — Verify the Fastenal split

- [x] **Step 1 (Done) — Record the official event.** Use Item 5.03 of Fastenal's Form 8-K for the 2-for-1 split effective after the May 21, 2025 close and traded in split units from May 22, 2025. In `evidence/stock_price_adjustments.json`, record SEC issuer ID `815556`, CRSP security ID `11618`, security class, effective session `2025-05-22`, event type `split`, factor `2/1`, source URL, locator, capture date and SHA-256. The 2025 event only translates the provider's archived price units for this evaluation window. [Fastenal Form 8-K](https://www.sec.gov/Archives/edgar/data/815556/000081555625000087/fast-20250424.htm)
- [x] **Step 2 (Done) — Bind the supplemental evidence to the verifier.** Add `price_adjustments: Path | None = None` to `verify_stock_prices()` and `--price-adjustments` to its CLI. Key matches by issuer, dated CRSP security ID and effective session. Verify the recorded source fingerprint and action factor. Keep the CRSP corroboration field as observed and record any separate issuer or exchange corroboration beside it. Each endpoint uses only the corrections that apply to its captured quote. Preserve the baseline output when the option is omitted.
- [x] **Step 3 (Done) — Check the four entries.** Test that the 2-for-1 record verifies the applicable correction and that wrong security, date or ratio leaves the entry excluded. Check that the 2025 split has no effect on historical signal or simulated holding dates. Verify FAST entries opened on `2017-05-02`, `2018-05-02`, `2021-02-04` and `2022-06-21`. Record which pass and why. The maximum increase from this task is four, to 105.

### Task 2 — Recover ten missing Yahoo price pairs

The pinned baseline has ten rows with `exclusion_reason == "yahoo_exact_open_missing"` and `both_linked_closes == true`. The two other missing Yahoo pairs lack independent CRSP closing-price pairs.

| Ticker | Exact opening → exit sessions |
|---|---|
| AES | `2017-11-14` → `2018-05-16`, `2023-08-17` → `2024-02-15` |
| WMB | `2018-11-05` → `2019-05-08`, `2019-08-09` → `2020-02-07`, `2020-03-11` → `2020-09-08` |
| XRAY | `2023-11-28` → `2024-05-29` |
| ZBH | `2019-02-07` → `2019-08-07` |
| ZBRA | `2023-08-08` → `2024-02-06` |
| ZION | `2016-02-09` → `2016-08-08`, `2023-05-04` → `2023-11-01` |

- [x] **Step 1 (Done) — Add and test the capture selector.** Add optional `--gap-baseline PATH` to the capture script. Validate the saved baseline SHA-256 `8f61db5205936d06dabfae89053094053588604c8efe573c7b4b3fef6f2edfa8` and select the ten qualifying rows and their six tickers. Save the selector fingerprint and sorted tickers in the manifest and require the same inputs on any checkpoint resume. Test the exact six-symbol selection, hash mismatch, and access refusal stopping before the next ticker. Kept the existing full-capture default. Eight targeted capture tests passed.
- [x] **Step 2 (Done) — Run one targeted capture.** Use `--gap-baseline` with the original `_stock_price_verification.json` and `--out` with a new dated directory under `/media/thesix/ggTrader-data`. Use the standard locked `yfinance` 1.8.0 session and daily `Ticker.history(auto_adjust=False, actions=True)` for `2014-12-01` through `2025-06-30`, inclusive. Use the existing HTTP stop handling, including 401, 403 and 429. Keep any files saved before a stop and document unavailable tickers. Close the attempt after the first provider stop, with no repeat request to work around it.
- [x] **Step 3 (Done) — Verify the supplemental rows.** Add `supplemental_capture: Path | None = None` to `verify_stock_prices()` and `--supplemental-capture` to its CLI for the additional `MANIFEST.json`. Validate both capture manifests and file fingerprints. Reproduce the original capture checks on the original inputs before using supplemental files on the ten eligible rows. Verify each pair using one capture's raw chart and CSV and keep all already verified rows bound to their original quotes. Test a partial capture that cannot change an existing verified row and a missing or mismatched exact quote that remains excluded. Report the measured increase, with a maximum of ten.

The capture reached all six tickers on the locked yfinance client at `90e24bc8`. Five returned CSVs and chart payloads. AES produced a ticker error. The attempt recorded thirteen HTTP 200 responses and one 404.

### Task 3 — Verify the remaining price adjustments

The unresolved provider factors below identify source checks to perform. The counts refer to baseline entries that need evidence. Some entries depend on more than one action.

| Ticker | Entries | Unresolved provider sessions and factors |
|---|---:|---|
| GE | 4 | `2019-02-26` ×1.04, `2023-01-04` ×1.281, `2024-04-02` ×1.253 |
| T | 2 | `2022-04-11` ×1.324 |
| APD | 1 | `2016-10-03` ×1.081 |
| CNX | 1 | `2017-11-29` ×1.2 |
| EQT | 1 | `2018-11-13` ×1.837 |
| IBM | 1 | `2021-11-04` ×1.046 |

- [x] **Step 1 (Done) — Check the adjustment factors.** Start with the GE and T events, which affect six entries. Look for issuer or exchange records that establish the exact security, effective session, action type and price factor or the independent inputs needed to calculate it. Then check APD, CNX, EQT and IBM as needed for the measured shortfall. Include any newly captured pair with an unresolved price adjustment. Document the calculation for each spin-off or other non-split price adjustment. A distribution ratio, tax-basis allocation or Yahoo action label alone leaves the price factor unresolved.
- [x] **Step 2 (Done) — Verify each affected endpoint.** Extend the same `stock_price_adjustments.json` input with supported factors, source fingerprints, calculation and price-adjustment scope. Apply each supported factor only to affected prices. Test an action between opening and exit that applies to the opening quote only, and an entry with two relevant actions that stays excluded when either lacks proof. Flag events during a holding period for the separate accounting checks. An unresolved event stays in the output with a specific reason.
- [x] **Step 3 (Done) — Reconcile the 146 entries and decide the handoff.** Run the capped verifier with both evaluation flags, the Task 1 and Task 3 adjustment file, the Task 2 manifest if available, and fresh `--out _stock_price_gap_recovery.json` in the study folder. Use the existing `--archive-root` for the held archives. Re-derive the verified count from the unique entry keys and record the newly accepted and unresolved dates, prices, source hashes and provider stops in a dated evidence note. Record the gap to 120 and whether the plan can hand off to accounting. Update the study card, this plan, roadmap and next steps with the decision. Keep scoring at zero.

**Result (2026-12-15 UTC)** The verification added four Fastenal entries, eight
new Yahoo price pairs and seven previously held pairs after spin-off checks.
The 120-entry price gate passed exactly. Accounting remains pending and the
study is unscored for 2015-01-02 through 2024-12-31.
[Decision note](../../../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-price-gap-recovery.md).
