# Shared accounting owner verification

On 2026-12-03, the targeted synthetic shared-owner tests at code revision
`c97a192650e419e81943b56a6c86f330edc94864` passed 97 tests through
`scripts/run_tests.sh --studies`, with the shared lock and 4 GB no-swap cap.
They cover the fictional January case, day-30/day-31 wash boundaries, mixed
terms, taxable funding, failed-funding rollback, terminal liquidation, durable
replay and the continuous qualified RIC funding case. Its precommitted $31.395
modeled after-tax value and rollback checks passed; its focused independent
review reported no material defect. These are synthetic figures, not results
for a strategy or an acceptance of the tax accounting.

The targeted import-boundary and study-surface tests passed 12 tests under the
same runner. `python scripts/verify_pins.py --summary` reported 28 pins and zero
failures. The accounting study layout check initially failed on two root-level
supporting documents. They were moved without content edits into `evidence/`
and tracked references were updated; the check then passed. The contract and
continuous hand-case files have SHA-256 values respectively
`19fc3cf37ce063a0828fdfea2d8388baf7e340988dc20641a1aa42623f0c694f` and
`fb5ffa0e8cd393c37d2fcb4f161c28e0149a05b5acf68f65decbb1476139536f`.

This verification does not establish complete or authentic source records,
raw-price semantics, cross-year opening replay, general loss and refund
handling, qualified post-entitlement splits, or full accounting acceptance.
The study's other independent-review and integration gates remain open. No
strategy backtest, broker or production operation was run.

The commands used the worktree root and project virtual environment:

```sh
GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python GGT_TEST_MEM_MAX=4G scripts/run_tests.sh --studies \
  research/paper-system/tax-lots/code/tests/test_shared_accounting_owner.py \
  research/paper-system/tax-lots/code/tests/test_shared_owner_overflow.py \
  research/paper-system/tax-lots/code/tests/test_shared_tax_lots.py \
  research/paper-system/tax-lots/code/tests/test_shared_owner_journal.py \
  research/paper-system/tax-lots/code/tests/test_shared_mark_order.py \
  research/paper-system/tax-lots/code/tests/test_shared_terminal.py \
  research/paper-system/tax-lots/code/tests/test_durable_research_caller.py
GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python GGT_TEST_MEM_MAX=4G scripts/run_tests.sh \
  tests/utils/test_import_rules.py tests/utils/test_study_surface.py
/home/flynn/ggTrader/.venv/bin/python scripts/study.py check research/audits/b5-c8-accounting
/home/flynn/ggTrader/.venv/bin/python scripts/verify_pins.py --summary
```

## Verification at the later v18 revision

On 2026-12-04, code revision `2b91b824f62141f24dcbeba1ca0e3e91574aef98`
passed the same seven targeted shared-accounting paths above: 117 tests. The
same import-boundary and study-surface paths passed 12 tests. The accounting
study layout passed, and evidence pin verification reported 28 pins with zero
failures. The runs used `scripts/run_tests.sh` with the shared lock and 4 GB
no-swap cap; the exact command paths are listed above.

Later synthetic slices cover successive RIC classifications, costed terminal
sale, separate and retained scoring value, cross-year RIC terminal settlement,
and distinct asserted same-date distribution IDs. Focused independent reviews
reported no material defect in those individual slices after corrections. The
complete shared path has not had its required scoped whole-path audit and is not
accepted for real comparisons. Real issuer, price, dividend and tax-character
records and their completeness are still unverified. Cross-year opening replay,
general loss and refund treatment, post-entitlement qualified-share splits,
and explicit trustworthy execution-cost and source coverage remain restricted
or unsupported. The event identities are caller assertions. Cost inputs remain
optional and a comparison cannot infer that zero costs are correct. No real
strategy run, broker or production action was performed.

## Verification at the later v23 revision

On 2026-12-04, code revision `ae875717d0c7420f792cdfc5aae66e522aabfe1f`
passed the same seven targeted shared-accounting paths: 125 tests. The same
import-boundary and study-surface paths passed 12 tests. The accounting study
layout passed, and all 28 evidence pins matched. The commands and runner
constraints are listed above. Focused independent reviews reported no material
defect after corrections for the v19 terminal-event safeguard, v21/v22
classification and wash stops, and v23 terminal late-year case. Those scoped
reviews are not a whole-path accounting acceptance.

The cases exercise precommitted lot, wash, terminal, funding, RIC timing,
delayed qualification and cash examples with explicit synthetic inputs.
Remaining limits include unverified issuer, raw-price and tax-classification
records and completeness; caller-attested event identity and holding history;
optional caller-asserted transaction costs; cross-year opening replay; general
loss, refund and qualified post-entitlement split handling; and models that
fail closed on unsupported wash-adjusted entitlement snapshots. The current
path must receive a scoped independent whole-path audit at this revision before
a broader synthetic completion decision. Real comparison acceptance also
requires source and integration gates. No real strategy backtest, broker or
production operation was performed.

## Verification at selected v24 revision

On 2026-12-04, revision `220b58be66bb07aec865e1a60ff4f163a47c418c`
passed 145 targeted shared-accounting tests, 12 import-boundary/surface tests,
the accounting study layout and all 28 evidence pins. The selected-version
[coverage matrix](2026-12-04-v24-coverage-matrix.md) maps the precommitted
requirements to durable public-path tests and states their limits. Scoped
independent whole-path review and real accounting acceptance remain open.

## Scoped synthetic completion disposition

At code and test revision `52a5ded8`, the lead reran the same seven-path
capped wrapper and observed 145 passing tests. The scoped independent
whole-path re-review passed the requested synthetic coverage after the
fictional January tax-year and funding event-order assertions were added.
Task 3 is Done for that synthetic scope. Provider and source completeness,
integration, excluded tax cases and the separate real accounting acceptance
decision remain open. Tasks 4–8 and dependent comparisons remain gated.

The documentation status update passed `scripts/run_tests.sh
 tests/test_phase_format.py tests/test_phase_checkboxes.py`: 14 tests under
the shared 4 GB, no-swap runner.
