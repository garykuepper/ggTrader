# Task 3 implementation report: ETF and cash capture contract

Date: 2026-12-03

Base: `7016403db0b4898160c7985a09321d762ae0299a`

## Result

Added `ggTrader.lab.etf_capture`, a file-backed, append-only capture primitive for the
fixed research manifest `SPY`, `SSO`, `BIL`. BIL remains explicitly provisional because
the approved design does not select a cash instrument. Captured source bytes are immutable
SHA-256-addressed blobs. A one-time manifest and append-only JSONL observation ledger record
source identifiers, record kind, actual observed time, source publication time when supplied,
raw digest and a prior-record hash. Ledger verification checks both the chain and blob bytes.
No capture was made from an external source and no existing collector was changed.

The module also exposes strict required-record coverage checks, an as-of check that falls back
to observation time when publication time is missing, split share/price/basis conversion,
separate raw-plus-distribution and adjusted-close return functions, and whole-share sizing from
a known decision-time reference price. The caller must attest complete source coverage before
an empty action set can mean “no event”; absent required records raise `CaptureError`.

The read-only research route is to read the captured files directly, verify the fixed manifest,
blob hashes, ledger chain, date coverage and source timestamps, then pass only validated records
to a research calculation. This path does not connect to or write the live database, production
paper-price chain, broker or collector. Historical downloads captured today retain today's
`observed_at_utc`; they cannot claim availability on their event date without source evidence.

## Synthetic fixture outcomes

`tests/lab/test_etf_capture.py` exercises:

- a missing distribution fails when that record is required, while a fully covered interval
  with no expected action record can represent a verified zero;
- a 2:1 split keeps a 10-share, $800 position and aggregate basis at $800 while doubling shares;
- raw prices plus a $1 distribution and a total-return adjusted series each yield 0% in the
  synthetic case, while adding the distribution again to adjusted close yields a false +1.01%;
- records published after the decision cutoff are rejected, including when only observation
  time is available;
- quantity remains 20 shares at a $100 known reference price for both later $90 and $110 fill
  scenarios; and
- raw bytes, manifest identity and the append-only hash chain can be verified from disk; and
- a changed manifest is rejected by the read-only verifier.

These are contract fixtures, not evidence that any provider's source records are complete.

## Source feasibility and registration

| Instrument | Capture contract can hold the needed record types | Demonstrably complete, point-in-time source path | Registration |
|---|---|---|---|
| SPY | Yes | No: complete split/action coverage and historical first-publication timestamps remain unproven | Blocked |
| SSO | Yes | No: complete raw market-price plus point-in-time event vintages remain unproven | Blocked |
| BIL (provisional) | Yes | No: cash instrument is not selected; split/action completeness and publication vintages remain unproven | Blocked |

The dated, linked [ETF data feasibility record](../../../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md)
contains the free-source inventory and citations. Issuer pages demonstrate useful public source
subsets, but no row-by-row complete issuer workbook or source publication archive was verified.
No source completeness or point-in-time availability is upgraded by this implementation.
Registration remains blocked for all three.

## Checks, limits and disposition

Targeted command: `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh
tests/lab/test_etf_capture.py -q` — **8 passed** under the wrapper's shared lock and 4G cap.
Ruff check and format check passed for the new module and test. `git diff --check` passed.
Code SHA-256: `cc9732c9a53d9e3fd61d08dfdf29a4e8c8ec1dce76c3be844edcb763dd9666df`.
Fixture SHA-256: `9381fe18360e5c74964eca935a537bdc91361923502fceda9555618d881ef0db`.
No full suite, real `.env`, live data collection, database access/write, production state, order,
backtest, deployment, registration or independent review was performed. Concurrent appends from
multiple capture writers have not been validated; use one writer unless a later design adds
serialized writes. The capture contract does not establish an issuer's source coverage claim or
automatically certify action-free intervals.

Self-review only. Task 3's source inventory, capture-contract, fixture and status-recording
deliverables are complete for this slice; demonstrable data completeness, cash-instrument choice
and registration remain blocked.
