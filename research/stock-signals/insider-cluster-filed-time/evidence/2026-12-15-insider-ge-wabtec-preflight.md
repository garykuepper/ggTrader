# Insider GE–Wabtec preflight passed, 120 of 120 holdings cleared

The evidence-only preflight (a read-only check of prices, dividends and corporate actions that scores no portfolio) cleared **120 of 120 price-verified holdings** and SPY for `--eval-start 2015-01-02 --eval-end 2024-12-31`. Status is `preflight_passed`, `failed_checks` is empty, `performance` is `null` and `scoring_runs` is **0**. The single registered historical comparison has not run.

| Registered check | Initial preflight | Cash follow-up | GE–Wabtec preflight |
|---|---:|---:|---:|
| Price pairs verified out of 146 possible entries | 120 | 120 | 120 |
| Cancelled opens (missing verified open) | 26 | 26 | 26 |
| Verified opens with unresolved exits | 0 | 0 | 0 |
| Verified stock cash observations out of 213 | 62 | 213 | 213 |
| Holdings with zero cash distributions checked | 0 | 13 | 13 |
| Fully cleared holdings out of 120 | 30 | 119 | 120 |
| Accepted spin-off records | 0 | 0 | 1 |
| SPY independent sessions within $0.01 out of 2,515 | 2,515 | 2,515 | 2,515 |
| Portfolio scoring runs | 0 | 0 | 0 |

SPY passed across all 2,516 sessions (2,515 independent closing-price checks excluding the single level anchor) with 40 cash distributions, 0 published splits and 0 sessions outside the one-cent tolerance. The median absolute close difference against the saved A23 reference was **$0.0009** (`$0.000916`), and the maximum was **$0.0044** (`$0.004353` on `2021-11-24`).
[Initial accounting preflight](2026-12-15-insider-accounting-preflight.md),
[cash follow-up](2026-12-15-insider-accounting-followup.md),
[GE–Wabtec source note](2026-12-15-ge-wabtec-followup.md).

## GE and Wabtec holdings check

A reviewer flagged that GE rows 3, 39 and 112 and Wabtec row 66 might still carry dividend blockers. The saved preflight JSON confirms that **none of those holdings carry any remaining blocker**. Every GE and Wabtec holding in the 120 price-verified entries cleared with `failed_checks = []`:

| Entry index | Ticker | Issuer CIK | CRSP PERMNO | Holding window | Verified cash observations | Failed checks |
|---:|---|---:|---:|---|---:|---|
| 3 | GE | 40545 | 12060 | 2015-05-04 to 2015-10-29 | 2 (`2015-06-18` $0.23 paid `2015-07-27`; `2015-09-17` $0.23 paid `2015-10-26`; share-restated) | None |
| 39 | GE | 40545 | 12060 | 2017-07-27 to 2018-01-25 | 2 (`2017-09-15` $0.24 paid `2017-10-25`; `2017-12-26` $0.12 paid `2018-01-25`; share-restated) | None |
| 57 | GE | 40545 | 12060 | 2018-11-15 to 2019-05-20 | 2 (`2018-12-19` $0.01 paid `2019-01-25`; `2019-03-08` $0.01 paid `2019-04-25`; share-restated) plus `2019-02-26` WAB spin-off | None |
| 66 | WAB | 943452 | 81677 | 2019-05-28 to 2019-11-21 | 2 (`2019-08-08` $0.12 paid `2019-08-23`; `2019-11-14` $0.12 paid `2019-11-29`; as-traded) | None |
| 112 | GE | 40545 | 12060 | 2022-05-04 to 2022-11-01 | 2 (`2022-06-27` $0.08 paid `2022-07-25`; `2022-09-26` $0.08 paid `2022-10-25`; share-restated) | None |

## GE–Wabtec spin-off record and modeled assumption

A spin-off is a corporate action in which a parent company distributes shares of another company to its holders. Under the [owner-approved GE–Wabtec amendment](../2026-12-12-insider-cluster-filed-time-brief.md), the sourced record at [stock_spin_offs.json](stock_spin_offs.json) cleared GE row 57:

- **Parent and child identity:** General Electric (`GE`, CIK `40545`, CRSP PERMNO `12060`) to Wabtec (`WAB`, CIK `943452`, CRSP PERMNO `81677`), NYSE ex-date (the first session trading without the distribution entitlement) `2019-02-26`, ratio `0.005371` WAB shares per GE share.
- **Reporting value and child marks:** `$78.06` per WAB share (matching the retained `2019-02-25` CRSP reference close within `1e-6`), taxed as dividend income at the registered 20% rate and used as the starting tax basis for the delivered whole WAB shares. All 59 NYSE WAB sessions from `2019-02-26` through the `2019-05-20` parent exit, plus the `2019-02-25` reference close, have Yahoo closes within 1% of CRSP closes. The `$0.12` WAB cash dividend (ex-date `2019-05-09`, payable `2019-05-24`) reconciled to the retained tape and issuer release.
- **Modeled fractional-cash assumption:** Cash in lieu (the cash paid for the leftover fraction of a WAB share after delivering whole shares) is modeled at **`$72.77` per WAB share, paid `2019-03-01`**. The bundle labels this `evidence_level = "modeled_assumption"`. It is taken from a public brokerage statement account because the exchange agent (Equiniti) had not provided an official disbursement rate when the owner approved the amendment. Any future primary notice or statement replacing that rate requires a new amendment, leaving this record on file.

## Review fixes and review scope

Before this preflight ran, two review fixes were committed at `25dcd86959c3d2872742417e34531746657989c9`:

1. **Child security and mark verification (`code/insider_amended_inputs.py`):** `_read_spin_offs` and `_spin_off_child_marks` now tie the child symbol and CRSP PERMNO to the retained marks file, require the ex-day eve (`2019-02-25`) CRSP reference close to match `value_per_child` (`$78.06`) within `1e-6`, and require every mark's Yahoo close to fall within 1% of its CRSP close.
2. **SPY buy-and-hold reserve guard (`code/insider_score_book.py`):** `Account.run` now executes the spin-off tax-funding SPY sale only when `self.strategy` is true, so the separate SPY buy-and-hold benchmark arm never sells SPY for spin-off reserve funding.

Review coverage: **one independent reviewer** examined the score-book change (Task 2), and the remaining work (the input-validation changes, both review fixes, the preflight run and this report) was **self-reviewed**.

## Evidence and reproduction

The capped preflight ran on clean checkout `25dcd86959c3d2872742417e34531746657989c9` (`git_dirty = false`, `checked_utc = 2026-12-16T02:43:57.214630+00:00`) using read-only database access and no outside network requests:

```sh
PYTHONPATH=src GGT_RUN_MEM_MAX=2G scripts/run_capped.sh \
  /home/flynn/ggTrader/.venv/bin/python \
  research/stock-signals/insider-cluster-filed-time/code/insider_score.py \
  --preflight-only \
  --eval-start 2015-01-02 --eval-end 2024-12-31 \
  --membership db:4 \
  --expect-membership-sha 0d1cfd8f45f2fdea430b1edcd081c68ee7a5ed589bfbbb7c7aab289a8069e7c5 \
  --release-id 1 --dead-stock-loss 1.0 \
  --spy-distributions /home/flynn/ggTrader/data/b5_option_a/prospective-b5-2026-12-11/issuer/ssga-8a040bab43d2.xlsx \
  --cash-distribution-evidence /media/thesix/ggTrader-data/insider-cash-accounting-followup-2026-12-15/stock_accounting_actions_followup.json \
  --spin-offs research/stock-signals/insider-cluster-filed-time/evidence/stock_spin_offs.json \
  --out /media/thesix/ggTrader-data/insider-ge-wabtec-preflight-2026-12-15/stock_accounting_preflight_ge_wabtec.json
```

| File | Bytes | SHA-256 |
|---|---:|---|
| `/media/thesix/ggTrader-data/insider-ge-wabtec-preflight-2026-12-15/stock_accounting_preflight_ge_wabtec.json` | 964,753 | `9583351d6ee53d3b9f117e014655c2f3e366dc24dfedec445eabce444776824f` |
| `research/stock-signals/insider-cluster-filed-time/evidence/stock_spin_offs.json` | 2,949 | `1fcb11d88f1dcec269929f5ec9cef2077f0cc161ad14bb3aae6f32f3df2ee0b6` |
| `/media/thesix/ggTrader-data/insider-cash-accounting-followup-2026-12-15/stock_accounting_actions_followup.json` | 129,278 | `4f641a4720fd30eda93f56f3379d1a2f1d195b44fccfa1331181076e67e2a390` |
| `research/stock-signals/insider-cluster-filed-time/_stock_price_gap_recovery.json` | 722,136 | `96b92c886dc361224257f1eec69d0c2c780bb5c83b32c1088798e3b74ce7cc77` |
| `/home/flynn/ggTrader/data/b5_option_a/prospective-b5-2026-12-11/issuer/ssga-8a040bab43d2.xlsx` | 588,252 | `8a040bab43d28f3207ef5d9d9af67483909800e17766201f548e9f9aa8e571c6` |

Targeted checks passed on **95 insider study tests** (7 tests added for the two review fixes), `tests/test_phase_format.py`, Ruff lint and format, and `scripts/study.py check`. The lead's independent recount, `--studies` / `--full` test tiers, `STUDIES_MIN_COLLECTED` update in `tests/tiers.py`, merge and the owner's plain-word go-ahead remain before any scoring run.
