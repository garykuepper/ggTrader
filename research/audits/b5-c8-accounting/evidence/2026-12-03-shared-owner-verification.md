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
