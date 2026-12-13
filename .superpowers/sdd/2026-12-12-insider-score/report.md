# Registered insider cluster score implementation

BLOCKED

The December 13 owner-approved accounting amendment was committed as
`edc86955` before any scoring. The single capped invocation of the amended
driver used `--eval-start 2015-01-02 --eval-end 2024-12-31`, combined release
1, membership vintage `db:4` and `--dead-stock-loss 1.0`. It wrote the raw
input checks and exited 1 by design before creating either historical
portfolio. The authorized re-score of dates used in the July 2026 study
remains unused. There was no crash, rerun, or scoring variant.
[Study report](../../../research/stock-signals/insider-cluster-filed-time/2026-12-13-insider-cluster-filed-time.md)
and [raw amended input checks](../../../research/stock-signals/insider-cluster-filed-time/_amended_score_preflight.json).

## Sources and measured checks

- **Stock inputs failed.** Exactly 0 of 146 possible entries before funding
  had a verified as-traded open, 0 had a direct combined as-traded close on
  either endpoint, 105 had both as-traded endpoint closes from linked raw CRSP
  trades and 0 had verified cash-distribution coverage. All 146 entry and exit
  bars came from the adjusted Yahoo segment. Of 41 without both linked CRSP
  closing trades, 39 had no eligible release link and two had a link without
  both closing trades. The retained CRSP schema has no explicit distribution
  or open field. Delisting payout data were also absent.
  [Raw stock checks](../../../research/stock-signals/insider-cluster-filed-time/_amended_score_preflight.json).
- **SPY reconstruction passed.** The workbook hash matched the B12 input
  record at `49968e3e`; its 62 payouts covered B12's longer window and 40
  fell in this window. The A23 raw close on 2024-12-31 set the price scale.
  All 2,515 remaining closes were within $0.01. The maximum difference was
  $0.004353 on 2021-11-24 and the median was $0.000916. Published split
  histories reported zero events in the window. The approved tax convention
  applies 20% to all distributions in both arms. Actual issuer classifications
  were unverified. [Raw SPY checks](../../../research/stock-signals/insider-cluster-filed-time/_amended_score_preflight.json),
  [Finabase](https://finabase.io/symbol/spy/dividends) and
  [Marilux](https://www.marilux.dev/en/data/SPY/).
- Four of 146 possible entries before funding were within 30 minutes of
  acceptance (2.74%). The actual entry share is unmeasured. The
  unverifiable-plan diagnostic was 295 of 343 clusters.
  [Filing records](../../../research/stock-signals/insider-cluster-filed-time/_event_coverage.json).
- The amended JSON binds the read to clean verification commit `381806c9`.
  The frozen event and combined price fingerprints and the membership
  fingerprint `0d1cfd8f45f2fdea430b1edcd081c68ee7a5ed589bfbbb7c7aab289a8069e7c5`
  matched. Both the original and amended input failures remain on record.
  [Original preflight](../../../research/stock-signals/insider-cluster-filed-time/_score_preflight.json)
  and [amended preflight](../../../research/stock-signals/insider-cluster-filed-time/_amended_score_preflight.json).

## Implementation and verification

- The benchmark check uses a single A23 level anchor. It reverses the
  issuer's cash adjustments on both the open and close, then compares each
  other close. The portfolio prototype retains the shared `TaxLotBook`,
  $100,000 illustrative balance and same-fill cost and tax add-backs. It
  models pending cash entitlements in terminal settlement. Actual tax books
  and their performance remain unverified. [Driver](../../../research/stock-signals/insider-cluster-filed-time/code/score.py),
  [price inputs](../../../research/stock-signals/insider-cluster-filed-time/code/insider_amended_inputs.py)
  and [portfolio code](../../../research/stock-signals/insider-cluster-filed-time/code/insider_score_book.py).
- The targeted wrapper run passed 36 checks, including the 18 new study
  cases across both implementation turns and four script-help checks. The
  18 cases add to the base floor of 3,206 for a proposed collected-test floor
  of 3,224. Ruff lint and formatting and the study layout check passed.
  This was self-review. There were no orders, database writes, paper-state
  changes, deployments, pushes or merges. [Input tests](../../../research/stock-signals/insider-cluster-filed-time/code/tests/test_amended_insider_inputs.py)
  and [collection floor](../../../tests/tiers.py#L31).

## Handoff for the project docs

- [Roadmap row](../../../docs/roadmap.md#source-fixes-and-first-registered-tests).
  Record the amendment and the blocked stock inputs. The stock comparison
  stays open.
- [Next steps](../../../docs/next_steps.md#running-phases). Record the owner's
  approval, successful SPY input check and missing stock execution inputs.
- [Changelog](../../../docs/changelog.md). Record the amended input check.
  Code P includes open-market and private purchases.
- [Test tier](../../../tests/tiers.py#L31). The proposed floor is 3,224
  from 3,206 plus 18 verified additions. There is no completion event for
  the history page.
