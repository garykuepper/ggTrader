# C8 SPY and SSO prospective registration proposal

**Draft timestamp** — 2026-12-09T22:10:54Z  
**State** — **Registered and running** (`--eval-start 2026-12-10`, `--eval-end 2027-09-30`, `$10,000` fresh cash across 6 arms; no score recorded yet). Approved `2026-12-10T02:26:26+00:00`, initialized `2026-12-10T02:28:25.550679+00:00`, registered `2026-12-10T02:29:30.617446+00:00` ([registration pin](_sso_allocation_prospective_registration.json)).  
**Decision** — Compare keeping 70% SPY and 30% SSO with moving to 85% SPY
and 15% SSO. Report the trade-off between after-tax wealth and drawdown, the
largest fall from a prior high, without a numerical pass bar.

The owner selected Option A, the $0/month Massive Stocks Basic tier, with
State Street supplements for SPY and ProShares supplements for SSO. The
selection covers SPY and SSO research. The authenticated capture pilot,
registration and scoring require the approvals below.
[Source decision](../../audits/b5-c8-programme/2026-12-09-c8-spy-sso-source-decision.md).

## Dates and information cutoffs

| Milestone | Proposed rule |
| --- | --- |
| First scored session, `--eval-start` | The first eligible NYSE session whose open is strictly after explicit owner approval of the final registration **and** verified initialization of the authorized Massive Basic capture ledger under `C8DataSpec v1.1`. The required prior-session closes must already be verified and available before sizing. Record the exact UTC approval, verified initialization and registration timestamps and the resulting ISO session date before that open. Use the same first session in every arm. |
| Last scored session, `--eval-end` | **2027-09-30**, inclusive. Simulate the precommitted terminal sales at verified raw closes only if the close semantics and execution convention pass verification. Make no new allocation trade that day. Preserve the dated scoring mark and its provisional flag. |
| Terminal accounting, proposed cutoff | **2028-06-30 at 23:59:59 America/New_York**. This gives time for applicable receipts, year-end and January settlements, annual issuer tax classifications, and 30-calendar-day wash windows, when replacement purchases can defer losses. Record the actual settlement dates and the as-of cutoff separately. Publish settled cash only after reconciling all required facts. If material evidence remains unresolved at the cutoff, report the affected result as provisional or inconclusive. A later accounting cutoff requires an explicit amendment. |

The verified initialization and approval timestamps determine the start date.
If the rule cannot produce a valid start before the scoring end, report the
study as unscored and ask for a new dated decision. A later settlement only
updates terminal accounting. It supplies no additional return observations
and never changes an earlier order decision.

## Arms, timing and costs

Start the six fresh-cash arms at the same marked value and report them against
same-date SPY buy-and-hold under identical cost and tax settings. The inherited
lot pair starts with the same attested lots and cash in each arm. Report its
transition against its no-transition control as well as the same-date SPY
return, keeping its opening tax history visible.

| Arm | Approximate target exposure | SSO band |
| --- | ---: | --- |
| SPY buy-and-hold | 1.00x | None |
| 70/30 SPY/SSO | 1.30x | 22–38% |
| 85/15 SPY/SSO | 1.15x | 7–23% |
| Static 75/25 SPY/SSO | 1.25x | 17–33% |
| Static 50/50 SPY/SSO | 1.50x | 40–60% |
| 100% SSO buy-and-hold | 2.00x | None |
| Inherited 70/30 control | 1.30x | 22–38% |
| Inherited 70/30 to 85/15 | 1.15x after transition | 7–23% after transition |

Production uses 1.0x. All higher exposures are research scenarios. The
monthly advisory checks the 70/30 band. Its annual reminder lists holding,
rebalancing or moving to SPY, while the annual review calendar also names
15% SSO. This proposal studies the 15% scenario and the cost of getting there.
[Fixture brief, §§1 and 3](2026-12-09-sso-allocation-review-brief.md).

Use the prior verified NYSE close for share ceilings, then fill at the next
verified raw open. At month-end, queue a reset only if the SSO allocation
falls outside the inclusive band. Sell first and reduce buys as needed to fit
available cash after costs and taxes reserved. Pin the funding and sale
proceeds policy before registration, and validate it across December and
January. Charge $0.02/share of modeled spread plus $0.01/share of modeled fee
per side on every order that fills, including funding and terminal sales.
Test $0.06/share as the doubled-cost sensitivity. A separate market-on-close
comparison needs verified close semantics and the same prior-session signal.
[Fixture brief, §§3–4](2026-12-09-sso-allocation-review-brief.md).

## Data and journal pins required before activation

- Freeze `C8DataSpec v1.1` at its exact Git revision and SHA-256. Record the
  provider tier and terms, endpoints, query parameters, NYSE session calendar,
  and evidence that `adjusted=false` open and close values correspond to
  actual as-traded prices. Verify the regular-session open and relevant close
  or auction semantics against a compatible reference. Confirm authenticated
  delivery timing and licensing for retained research bytes.
  [Capture contract, C8 appendix](../../audits/b5-c8-programme/2026-12-03-prospective-capture-contract.md).
- Retain raw content hashes and source-qualified record identity and revision
  for every price, split, cash distribution and issuer tax classification.
  Keep ex-date entitlement, evidenced receipt and later tax character
  separate. Pin explicit coverage for both funds and each stream, including
  verified zero-action intervals. Record UTC observation and available
  publication timestamps. A revision must have been available by the
  applicable decision cutoff. Keep later corrections for later accounting.
- Retain the capture manifest SHA-256 and an external `ledger_pin` with
  `record_count` and `final_record_sha256` for each accepted session prefix.
  Verify the full pinned ledger, including blobs, before using
  `etf_provider_adapter.resolve_c8_session_bundle` for `("SPY", "SSO")`.
  Record the bundle's session date, cutoff, coverage and selected record
  identities in the evidence. Bind the bundle and validated commands through
  `apply_c8_session_to_caller`. Missing sessions, missing coverage, inconsistent
  prices, ambiguous revisions and invalid costs stop the affected comparison.
- Pin the reviewed code revision and the canonical opening and manifest hash
  for each arm. Use journal manifest `version=25`, `cost_required=True` and
  primary `wash_scope="same_symbol"`. Run
  `wash_scope="spy_sso_paired"` separately as a one-share-for-one-share
  modeling sensitivity. In the opening's `tax_rates`, pin
  `{"st_rate": 0.24, "lt_rate": 0.15}` and run
  `{"st_rate": 0.408, "lt_rate": 0.238}` separately. These are modeled
  federal short- and long-term brackets. For inherited lots pin original
  dates, basis, quantities, cash and required opening attestations.
- Use `DurableCaller` with the caller state kept separately from the journal.
  Retain the confirmed head, the exact pending command and stable request
  identifier through retries, and each resulting head. Record opening and
  settlement heads and verify that reopening returns the same terminal state.
  Archive the exact study/adapter revision, registration, dates and source
  pins with raw JSON next to the report.
  [v25 fixture acceptance and code pins](../../audits/b5-c8-accounting/evidence/2026-12-09-c8-task-5-acceptance-v2.md).

The fixture driver uses invented prices and a fixed 2025-12-29 through
2026-01-08 window. Validate the forward driver and its cross-year funding and
terminal-settlement behavior before activation. For real quotes, reconcile
observed profit to costs, taxes and settled wealth. Attribute fund expense
and financing separately only where aligned and auditable inputs are
available, and avoid charging them twice when the quoted prices already
reflect them. Report the scoring mark and settled cash separately, as well as
drawdown, exposure, band resets, realized gains, recovery and the same-date
return gap to SPY and the static ladder. Retain every underperformance,
collapse, unresolved input, failed check and halt with dates and measured
magnitudes. A short or calm window can leave the long-run decision
inconclusive.
[Fixture report and limitations](2026-12-09-sso-allocation-review.md),
[raw fixture JSON](_sso_allocation_fixture_results.json).

Option A leaves historical execution opens for 2006-06-21 through
2026-09-29 unverified. The real stress panels, matched closing-execution
sensitivity and real synthetic-versus-SSO covariance check remain blocked
where required inputs are unavailable. A24's historical NO-GO remains in
force, and its original evidence stays in the historical static-leverage
study. B5's BIL, bill-rate and 273-close requirements remain on the B5 track.
[Historical report](../static-leverage/2026-09-30-static-fractional-leverage.md).

## Decisions requiring explicit owner approval

1. Authorize authenticated Option A pilot and durable capture, including its
   storage, collection schedule, data terms and retention through terminal
   accounting. Record the verification result before registering.
2. Separately approve the timestamped registration, exact start and end,
   terminal accounting cutoff, arm and execution rules, cost and tax
   assumptions, and the choice of attested lots or a named illustrative
   opening. Complete the independent reviews and forward readiness checks
   before activation.
3. Authorize any paid subscription separately if Option A fails and another
   source is proposed. The proposal budgets $0/month for market data.
4. Decide separately at the annual review whether to change the allocation.
   The production paper trader and cron stay stopped, and this research
   uses no orders or broker calls.

## Pre-registration Option A pilot verification — 2026-12-09

Before formal prospective registration, the authorized Option A pilot ran against live
**Massive Stocks Basic** and **State Street / ProShares** feeds on **2026-12-09** (`ff8e2bfb`,
summary saved without raw quotes in [pilot JSON](_sso_allocation_option_a_pilot.json)):

- **Capture & reconciliation (`2024-12-09–2026-12-08`, 501 NYSE sessions):** Reconciled 3,039
  hash-chained records in `.gitignore`d `data/c8_option_a/pilot-2024-12-09-2026-12-08`
  (`final_record_sha256: 7b0914af4e212b0724c7dccaa0a51d2486c8b5f720c50fb5ae55ac4179e6c983`) with zero
  missing/extra calendar sessions, zero split mismatches (`2025-11-20` `2:1` SSO split), and zero
  dividend mismatches (`2024-12-20–2026-09-23`).
- **Live clean window (`2026-09-24–2026-12-08`, signal `2026-09-23`, 53 sessions):** All six
  fresh-cash arms (`spy` `-5.18%`, `70_30` `-7.22%`, `85_15` `-6.20%`, `static_125` `-6.88%`,
  `static_150` `-8.59%`, `sso` `-11.99%`) completed durable `v25` journal replay with wealth-bridge
  residuals `<= 2.62e-12` and zero simulated settlements. These are pre-registration dry-run
  figures (where leveraged arms trailed `SPY`), not the prospective score.
- **Cross-year + split + dividend lifecycle dry-run (`2025-11-17–2026-12-08`, signal
  `2025-11-14`, 266 sessions, disposable re-clocked historical-clock + conservative-settlement
  ledger copy built from 3,039 re-clocked records):** Verified the `2025-11-20` `2:1` SSO split,
  cash-funded `2025->2026` year turn (`close_and_fund`, `0` shortfall sales needed on live dry-run
  cash balances; HIFO gain-only shortfall funding sales verified separately in unit tests in
  `test_option_a_pilot.py`), seven `ric_in_year` dividends, and the cross-year `2025-12-19` `SPY`
  `ric` dividend (`ric_provisional`, `observe_ric`, `classify_ric`, `tax_adjustment`) with residuals
  `<= 2.39e-12`.
- **Upcoming December Q4 operational gate:** Because Massive populates `SPY`'s `declaration_date`
  with State Street's January schedule date, live capture over December `SPY` Q4 ex-dates
  (expected around `2026-12-18`) requires an explicit attested October–December issuer `declaration`
  record so `v25` can verify IRC §852(b)(7) spillover treatment fail-closed.

Final prospective registration was approved on `2026-12-10T02:26:26+00:00` and recorded in
[registration pin](_sso_allocation_prospective_registration.json):
- `--eval-start`: **`2026-12-10`** (signal baseline session `2026-12-09`, captured and reconciled under
  `data/c8_option_a/prospective-c8-2026-12-10` with `record_count=12`,
  `final_record_sha256=a175f114ac64d29010ff4eb5d4952425754daedad41c109a9341b4edf9b3dc97`).
- `--eval-end`: **`2027-09-30`**, terminal accounting cutoff **`2028-06-30T23:59:59-04:00`**.
- Opening book: **`$10,000` fresh cash** across the 6 fresh-cash arms (`spy`, `70_30`, `85_15`,
  `static_125`, `static_150`, `sso`); the inherited `70_30 -> 85_15` transition pair remains
  deferred unless attested opening lots are separately supplied.
- Operational reminder: attach an attested October–December issuer `declaration` record for
  upcoming December `SPY` Q4 ex-dates (~`2026-12-18`).

## Owner-approved amendment: four shared files changed by B5 — 2026-12-16

After C8 registered on 2026-12-09, B5 work changed four shared files that the C8 capture and replay also use: `etf_provider_adapter.py`, `massive_c8_client.py`, `research_accounting.py` and `research_accounting_journal.py`. The registered fingerprints (SHA-256 hashes) no longer matched, and the daily check began failing.

A read-only comparison of all 86 changed sections found 64 that only add B5 behaviour, 22 that keep C8 behaviour the same, and none that change what C8 captures or how it scores. The C8 study tests and the two shared C8 test files then passed on the new code (130 passed), including the test that compares the frozen C8 result with the stored fixture. The comparison was by reading and by those tests; it was not a replay of the live ledger.

The owner approved recording the new fingerprints on 2026-12-16. The registration file is not edited. The old and new fingerprints are in `_sso_allocation_prospective_amendments.json`, and the daily check accepts each new fingerprint only for the exact registered value it replaces. Any further change to these files is flagged again. `etf_provider_contract.py` also changed and is recorded there for the record.

## Owner decision: Gate 1 (C8 receipt rule) — 2026-12-17

The six C8 arms are pretend accounts, so no bank deposit exists to observe. On 2026-12-17 the owner chose the same rule as B5. When SPY or SSO pays a dividend, the study counts the cash as arrived on the issuer's published payable date at the published per-share amount, and every report labels it "modeled receipt, not a bank deposit". The registration file is not edited. The receipt tool (Forward operations plan, Task 3 Steps 2 and 3) can now be built; tax-character files still wait for Gate 2 (First C8 tax-character files).
