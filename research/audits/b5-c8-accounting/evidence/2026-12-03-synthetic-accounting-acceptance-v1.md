# Synthetic accounting acceptance record v1

**Decision.** Accept the arithmetic for the specified synthetic fixtures. Task 2 remains
Running. Accounting acceptance and dependent comparisons remain blocked. This is a
study-local evidence decision and self-review. It carries no independent vendor review.

## Version and contract

The tested tree is `8be77db052a70ddac8171afbf4cfc204b2fbe38b`. Its tax-lot study is
unchanged from `0713e8d53a43e1f3c68ae650e434a2ecbde1cd0c`, which introduced manifest
v9. The owned entry points are `comparison_journal.initial_head`, `create`, `transact`
and `read` in the [journal module](../../../paper-system/tax-lots/code/comparison_journal.py).
The tests drive those calls through `JournalClient`, which keeps confirmed heads and pending
requests in memory. The older comparison facade opens through `comparison_boundary.open_comparison`.
The original six-case audit exercises the separately hash-pinned `TaxLotBook` through its
[driver](../code/run.py). These are three distinct execution paths.

The owned journal fixtures assume complete starting lot and transaction history, zero omitted
prior tax history and cash movements, no pending prior wash or unpaid receivable, highest-basis-first
lot selection and a synthetic 24% short-term and ordinary rate and 15% long-term rate. A wash
attaches a disallowed sale loss to replacement-share basis. The v9 fixture covers a fully
matched, same-symbol wash observed when the sale is recorded. It recognizes one asserted
nonqualified regulated investment company (RIC) distribution in December, observes actual
cash on the scheduled January date, and pays the assessment revision from that receipt.
The v8 and v9 combined fixture adds a costed funding sale before the receipt and terminal
liquidation at stipulated raw marks. The named data sources and dates are synthetic assertions.

## Reconciliation with the prospective plan

All five original facade cases below start on 2024-11-01 after opening reconstruction from
2024-10-01. Their chronological inputs and hand calculations were committed at `397cbce9`
before the corresponding facade tests. The older six-case audit has a separate execution
history, and its calculation record lacked a pre-execution commit. The facade tests are in
[test_precommitted_full_paths.py](../../../paper-system/tax-lots/code/tests/test_precommitted_full_paths.py).

| Precommitted case and evaluation end | Exact call sequence and observed result |
| --- | --- |
| [January sale and dividend](2026-12-03-preexecution-full-path-cases.md), intended 2025-12-31 | `open_comparison` then `entitle_dividend` for the December 2 entitlement due January 2 rejected before any continuation. Events and $0 cash were unchanged. The projected $0 tax for 2024, $14.40 for 2025 and $145.60 terminal cash remain unexecuted. |
| [Mixed-term seeded lots and terminal liquidation](2026-12-03-preexecution-full-path-cases.md), 2024-12-02 | `terminal_liquidate` sold both X shares for $150 each, retaining the original lot identities and $100 basis and $50 gain in each term. $50 × 15% + $50 × 24% = $19.50 assessed and paid. Terminal cash was $280.50, with both shares sold. |
| [Pre-window replacement within 30 days](2026-12-03-preexecution-full-path-cases.md), 2024-12-02 | `open_comparison` replayed the October 20 buy, `sell` on November 5 reported $70 cash and a $30 loss attached to that replacement, and `terminal_liquidate` sold it for $120 against $110 basis. Both lots were sold. $10 × 24% = $2.40, yielding $187.60 terminal cash and no unpaid tax. |
| [Tax-funded sale and its own gain](2026-12-03-preexecution-full-path-cases.md), 2025-01-03 | `interest`, `close_and_fund` and `terminal_liquidate` yielded $24 for 2024, $135 proceeds after $15 cost, $35 short-term 2025 gain, $211 interim cash, then $8.40 for 2025 and $202.60 terminal cash. The sale disposed of the single $100-basis lot. The event order was assessment December 31, sale and payment January 2, then final assessment and payment January 3. |
| [Insufficient cash](2026-12-03-preexecution-full-path-cases.md), 2024-12-03 | `interest`, `buy` and `sell` left $0 cash before `terminal_liquidate` at zero marks raised `InsufficientCash`. Cash, events and zero previously assessed unpaid tax were preserved. A retry at $100 recovered the retained one-share $100 Z basis and yielded $76 terminal cash. The modeled obligation was $24. The rejected action produced no committed assessment or payment. |

The journal variants provide separate evidence with different inputs:

- **January order, 2024-11-01 to 2025-12-31.** Prospective commit `bd8f5495` adds
  hypothetical RIC identity, declaration, record, actual payment and character facts.
  Manifest v6 registers, closes 2024 for $0, receives $10 and pays $2.40 for 2024 on
  January 2, then sells X that day for $150 on $100 basis. It pays $12 for 2025 at
  terminal close and ends with $145.60 cash and zero basis. The tax-year split differs
  from the original case despite the equal terminal cash.
- **V7 mixed terms and terminal cash, 2024-11-01 to 2025-12-31.** Prospective commit
  `b2c3c280` seeds one Y lot and buys a second after the January X sale. The X sale and terminal
  Y sales make $100 short-term and $50 long-term gain for 2025. $357.60 cash before
  payment minus $31.50 gives $326.10 cash, $33.90 cumulative paid and zero basis. A separate
  insolvent terminal attempt retained the preceding bytes, head, $0 cash and $357.60 basis.
  Its solvent retry brought in $457.60 and paid $55.50 for 2025, leaving $402.10 and zero basis.
- **Wash, funding and terminal replay, 2024-11-01 to 2025-12-31.** Prospective commit
  `ce7bb13e` combines the October replacement, $24 initial tax, January 1 $135 funding
  proceeds and $35 gain, and the January 2 receipt. Cash after the receipt and revision
  payment was $118.60. Closing sales added $290 and the $35 short-term and $10 long-term
  gains gave $9.90 in 2025 tax. Final cash was $398.70, total paid $36.30, basis $0. The
  $18 funding attempt preserved the prior bytes and head. Fresh tests ran this combined
  case under v8 and v9 and replayed the committed v8 fixture.
- **Fractional wash, 2024-11-01 to 2025-01-02.** Under v9, 0.1 X share costs $0.20
  and sells for $0.10. Fully disallowing $0.10 brings replacement basis to $0.30, plus
  $100 in Y. December 31 assessed $0 and required no payment. January 2 cash was
  $0.10 + $1.00 − $0.24 = $0.86, with $100.30 basis still held. The second case ends at
  its 2024-11-05 sale, within the saved artifact's overall date range. Selling 0.4 shares
  gives $0.40 cash and shifts the $0.40 loss to 0.1 and 0.3 replacement shares. Their
  $1.20 adjusted basis plus $100 in Y gives $101.20 retained basis, with zero tax paid
  and no assessment yet. Saved fixtures contain the binary-float values. The exact
  decimal cash, basis and paid totals matched both replays within $0.000000000001. The
  earlier rejected December close is recorded in the [accounting amendment](../2026-12-03-b5-c8-accounting-amendment.md).

## Verification and artifact pins

The fresh focused test command used the shared test lock and 4 GiB cap, with swap disabled.
The initial invocation exited 1 before running tests because the worktree lacked a `.venv`.
The host interpreter invocation below exited 0 with **34 passed in 0.76s**.

```sh
GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python GGT_TEST_MEM_MAX=4G \
  scripts/run_tests.sh --studies \
  research/audits/b5-c8-accounting/code/tests/test_b5_c8_accounting.py \
  research/paper-system/tax-lots/code/tests/test_precommitted_full_paths.py \
  research/paper-system/tax-lots/code/tests/test_january_ric_path.py \
  research/paper-system/tax-lots/code/tests/test_mixed_term_journal.py \
  research/paper-system/tax-lots/code/tests/test_wash_funding_journal.py \
  research/paper-system/tax-lots/code/tests/test_independent_journal_head.py
```

For the original six examples (2023-01-01 through 2025-12-31), the local synthetic
command below wrote to a scratch directory. Comparing the full `result` objects gave
an exact match across all six cases and both source hashes. Original provenance records
base `f32a05f4d6d7e44b40b8f363f6c956b1e59ccab5` with a dirty tree. The individual
source hashes identify the exercised historical files.

```sh
audit_scratch=$(mktemp -d)
PYTHONPATH=src /home/flynn/ggTrader/.venv/bin/python \
  research/audits/b5-c8-accounting/code/run.py --eval-start 2023-01-01 \
  --eval-end 2025-12-31 --out "$audit_scratch/reproduction.json"
```

A local scratch replay verified every `source_sha256` entry in the v9 JSON using
`hashlib.sha256`. It wrote each saved `cases` value to a temporary file and called
`comparison_journal.read` with the fixed head below. Both returned snapshots exactly
matched the recorded last transaction result plus head. The decimal arithmetic uses the
synthetic inputs without calling the accounting engine. These checks come from this audit,
with independent reviewer sign-off still pending.

| v9 journal | Fixed final head |
| --- | --- |
| `fractional_close_and_receipt` | `c18534a249e21a53fca262e5c795c975239fca2dc502254e8db3a11ad87dd545` |
| `two_fractional_replacement_lots` | `a19866c902210c55c8e27b0654e84abaaf3f437ec734e6c47a8cba89a6a7938e` |

| Existing raw evidence | SHA-256 (`sha256sum`) |
| --- | --- |
| [Historical six cases](../_b5_c8_accounting_results.json) | `e3ad53582d74daa2ceea6e0dcda2b93df60fc8d0a36b82255dcfc01bb60106bc` |
| [v9 fractional journals](_fractional_wash_journal_results.json) | `00b08800ccdcdd306f8c581389f7128b945bf90edec6912c002904c12389090d` |
| [v7 failed insolvency](_mixed_term_insolvency_attempt.json) | `dde078b72ea89c2cf40f4735f45bc9af3ed9869e467f2a5a015afeef896ae123` |
| [v7 mixed-term journals](_mixed_term_journal_results.json) | `8cb0b909c50b3555379e98b612180eb2697fab988af8f14583a83d293d8e8ad0` |
| [v8 wash and funding](_wash_funding_journal_results.json) | `23f9d48f31acc86dd91e3814abead56a69acf763ef42d599bc470fa458dadb2f` |

## Open accounting gates

- The owned v9 path still lacks the original January case's facts and supports one same-day
  observed, nonqualified RIC receipt. Broader distribution character, additional events,
  amendments and refunds remain outside that path. The separate v5 qualified prototype
  supplies no qualification evidence for the combined v9 path.
- Complete opening history beyond the attested zero-prior-tax case, unresolved or partially
  matched losses, losses during opening replay, and funding or terminal sales at a loss remain
  unsupported by the owned combined path. Tax policy and broader path parity remain open.
- Real opening records, actions, marks, cash receipts, source authenticity and completeness,
  and what was available on each date all need verification. The source-to-accounting
  integration remains open.
- A real caller must durably and independently retain and serialize each expected journal
  head and pending request, including across crashes and uncertain retries. A test caller
  holding values in memory and fixed artifact heads do not establish that integration.
- Two independent reviews from different vendors remain due before merge. This run was
  limited to focused synthetic tests and scratch replay. No strategy or allocation result
  follows from these checks.
