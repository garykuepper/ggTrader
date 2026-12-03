# Task 2 acceptance implementation: partial progress

Accounting acceptance remains blocked. An experimental wrapper in the tax-lots study clones the
existing book and commits the clone only after terminal liquidation and payment both succeed. In the
insolvency example, the original still has 20 Y shares, zero cash and $240 unpaid; the original book
would instead have sold those shares before raising. A solvent example returns $1,425 and commits
payment and liquidation. These are synthetic unit checks, not strategy results or a tax-law claim.
The historical Book, pinned TaxLotBook source and raw evidence are unchanged.

The wrapper is local to the original tax-lots study and is not an allocation-comparison interface.
Cross-category use remains blocked: the design requires a shared `src/ggTrader/lab/tax_lots.py` home,
move hashes, import boundaries and parity while retaining the pinned source and evidence. This slice
does not attempt that migration. It does not implement opening lots with sufficient pre-window wash
history, caller-selected lots, chronological year closure, tax-funding sales or a complete unpaid
balance policy. Even the terminal wrapper needs integration and broader validation before acceptance.
The historical method itself remains non-atomic; callers must explicitly use the wrapper to get
rollback. No independent review has occurred; this report and code were self-reviewed only.

Red: the two new targeted tests failed because the atomic interface was absent. Green: the targeted
wrapper run of the new tests, historical synthetic examples and audit guards passed seven tests
under the shared lock and 4G cap. No strategy backtest, broker action, database write, deployment,
merge or push was performed. The lead must complete the missing contracts, checks and independent
reviews; no comparison should rely on this experiment.
