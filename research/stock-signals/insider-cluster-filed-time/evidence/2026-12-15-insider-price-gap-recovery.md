# Insider price recovery reached the 120-entry threshold

The study verified **120 of 146** opening and exit price pairs for
`--eval-start 2015-01-02 --eval-end 2024-12-31`, meeting the registered
minimum exactly. The strategy remains unscored. Accounting still needs to
verify what each portfolio held and received through corporate actions,
including cash distributions, before the comparison against SPY.

## What changed

| Evidence | Newly verified entries |
|---|---:|
| Fastenal's 2-for-1 split, corroborated by its Form 8-K | 4 |
| New Yahoo quotes with independent CRSP closes | 8 |
| Spin-off price checks on the existing captured quotes | 7 |
| **Total added to the 101-entry baseline** | **19** |

The new Yahoo entries were WMB (three), ZION (two), XRAY, ZBRA and ZBH. The
ZBH entry also needed the ZimVie spin-off price check. The seven entries
already held were GE (four), AT&T (two) and IBM (one). The
[raw verifier result](../_stock_price_gap_recovery.json) gives the exact
dates, prices, reasons and source fingerprints for each of the 146 entries.

A single targeted standard `yfinance` 1.8.0 capture reached all six tickers.
Five returned price files. Yahoo reported missing AES prices and its two entries
still lack prices. The capture recorded thirteen HTTP 200 responses and
one HTTP 404. All eleven retained files matched their manifest sizes and
SHA-256 fingerprints. No additional attempt was made.

## Independent price checks

Fastenal's filing directly establishes the security, the 2-for-1 factor and
the May 22, 2025 trading date. The split occurred after the evaluation window.
It restores the share units of the retained prices and leaves the historical
holdings and trade dates as registered. [Fastenal Form 8-K, Item 5.03](https://www.sec.gov/Archives/edgar/data/815556/000081555625000087/fast-20250424.htm).

For a spin-off, estimate the price scale as the previous traded CRSP close
divided by that close less the market value distributed per parent share.
The distributed value uses the official share ratio and an independent
child-share market price. The checks use a pre-event close when available,
otherwise the closest documented regular-way session quote identified in the
evidence. The estimate must corroborate the retained provider factor within
1%, and each restored Yahoo close must then independently match the linked
CRSP close for its exact endpoint within 1%. The 1% corroboration margin
allows for different valuation timestamps. The estimate can support a price
adjustment. The holdings and tax treatment require their own evidence.
[CRSP index methodology, start-of-day price](https://www.crsp.org/wp-content/uploads/guides/CRSP_Market_Indexes_Methodology_Guide-March_2025.pdf#page=72).

| Parent and effective session | Captured factor | Independent estimate | Difference |
|---|---:|---:|---:|
| GE, 2019-02-26 | 1.040 | 1.040311 | 0.030% |
| GE, 2023-01-04 | 1.281 | 1.281492 | 0.038% |
| GE, 2024-04-02 | 1.253 | 1.255733 | 0.218% |
| IBM, 2021-11-04 | 1.046 | 1.043298 | 0.259% |
| AT&T, 2022-04-11 | 1.324 | 1.324193 | 0.015% |
| ZBH, 2022-03-01 | 1.030 | 1.023522 | 0.633% |

The [adjustment records](stock_price_adjustments.json) specify which price
observation each estimate uses. They link to archived issuer or exchange
records and the prices used in the calculations. GE's 2019 distribution
falls during one recovered holding period and is explicitly flagged for
the accounting preflight.

## Remaining exclusions and decision

Twenty-six entries remain excluded. Nineteen lack a fully linked CRSP pair
despite the availability of Yahoo quotes, four lack a verified Yahoo open,
and three still have uncorroborated price adjustments (APD, CNX and EQT).
The verifier retains these exclusions and the prior 101-entry result. There
is no margin above the 120-entry minimum. Diagnostics from archives outside
the registered price check were carried forward from the pinned baseline.
The new check revalidated the registered quotes and adjustment evidence.

The evaluation uses combined release 1, frozen membership `db:4` and the
registered `--dead-stock-loss 1.0`. The clean run used verifier revision
`412bb00d`. It read retained files and a read-only database connection. It
performed zero scoring runs. The next phase is the separate [corporate-action
and accounting preflight](../../../../docs/superpowers/plans/2026-12-14-insider-price-verification.md#task-3--verify-actions-and-the-scoring-gate).

One Codex delegate independently reproduced the 19 candidate recoveries
from the retained inputs and rehashed 21 capture and adjustment files. The
lead checked the final result against the registered population.

The 61 study tests, 18 plan and driver help checks, Ruff and study layout
validation passed. The full-suite run did not start because the test runner
measured 8,010 MiB available against its 8,192 MiB requirement.

Result SHA-256
`96b92c886dc361224257f1eec69d0c2c780bb5c83b32c1088798e3b74ce7cc77`.
