# B12 score implementation handoff

DONE_WITH_CONCERNS

## Registered result

B12 was scored once from 2011-06-13 through 2026-12-04, on 3,894 identical SPY sessions. After costs and taxes it earned 12.030% annualized versus 12.227% for SPY and finished $15,976.20 behind from $100,000. Both drew down 30.524%. B12 targeted 75% SPY for two of 808 weeks (0.248%), between the 2020-04-06 and 2020-04-20 opens. No scoring halt occurred. [Study report](../../../research/allocation/financial-conditions-scaler/2026-12-13-financial-conditions-scaler.md) · [Raw score with exact metrics and fills](../../../research/allocation/financial-conditions-scaler/_b12_score_20110613_20261204.json)

## Source checks and limits

- The four owner-approved carry-forward dates resolved the four absent new NFCI releases. All 808 weekly decisions were usable from the frozen vintage table.
- The first reconstruction failed four of five $0.02 cross-checks. The earliest reconstructed close was $128.25501649 against $127.69999695, a +$0.55501954 gap. The other gaps were +$0.43981326 on 2016-06-13, +$0.98742030 on 2021-06-14, +$1.46188749 on 2025-06-13 and $0.00 on 2026-10-23. No score used those prices. [Failed input check](../../../research/allocation/financial-conditions-scaler/_b12_price_reconstruction_check.json)
- The direct Yahoo capture matched all five saved closes exactly and supplied the 20 sessions the database lacked. It contained 62 distributions and zero splits. Yahoo's cash amounts reproduced its own adjustment ratios within 0.000058 percentage points. Compared with the database, the maximum discrepancy was 0.407228 percentage points against the dividend-implied ratio and 0.407263 against Yahoo's reported ratio. The latter occurred on 2013-10-31. The maximum adjusted-close dollar gap was $1.9268. The adjusted database data was used only for this diagnostic. [Raw price checks](../../../research/allocation/financial-conditions-scaler/_b12_score_20110613_20261204.json)
- State Street amounts differed from Yahoo on 60 of 62 rows at a difference greater than one millionth of a dollar per share, up to $0.003431. The rule used Yahoo amounts and ex-dates. The issuer workbook supplied the 62 payable dates. All dividends were assumed qualified at 20% for both arms. No issuer tax classification verification was claimed. [Accounting amendment](../../../research/allocation/financial-conditions-scaler/2026-12-11-financial-conditions-scaler-brief.md) · [Raw payout checks](../../../research/allocation/financial-conditions-scaler/_b12_score_20110613_20261204.json)
- The read-only capture is in `/media/thesix/ggTrader-data/b12-spy-as-traded-2026-12-13/` with a manifest and separate hashes for prices, dividends, and splits. The manifest hash is `76d431d817f77e5d6d20821ed314a8fa18dd867822b835f053b31dbfb777bc80`. The client reported HTTP 429 for its cookie-token fetch, then downloaded the requested data without that token. The complete requested price and action series passed coverage checks. No database writes or broker calls were made.

## Verification

- The targeted study path passed 21 tests. Seven existed at the base and 14 were added on this branch. The selected repository help checks passed 10 tests.
- `scripts/study.py check`, repository-wide Ruff lint, and study Ruff formatting passed. The author separately recomputed all four terminal values, trading costs, dollars traded and annualized returns from source result fields and fills. No full suite or independent review ran here.
- The actual score completed once through `scripts/run_capped.sh` from clean commit `aa24450e`. There was no score retry. All result fields and exact inputs are in the raw JSON. No push or merge.

## Shared documentation for the lead

- `docs/roadmap.md:271` and `docs/next_steps.md:233`. Record the completed historical score, the 12.030% versus 12.227% taxable CAGR, the identical 30.524% drawdown, and the two trimmed weeks. Retain the visible milestone row with Done status. The score supplies no authority to start paper trading.
- `docs/superpowers/plans/2026-12-11-parallel-fixes-and-first-tests.md:5`, `:56`, `:58`, `:59` and `:100`. Record complete NFCI coverage under the fallback, the failed reconstruction and direct Yahoo source amendment, and the one score. Keep status words and step checkboxes aligned.
- `docs/changelog.md:12`. Record the scoring outcome, direct price source and the tax assumption. Keep the first input audit and failed reconstruction as history. When moving the completed milestone's dated note, append it at `docs/history.md:103`.
- `tests/tiers.py:31`. The expected new floor is `STUDIES_MIN_COLLECTED = 3220` from the base 3,206 plus 14 tests on this branch. Only the targeted count was measured here.
