# B12 score implementation handoff

BLOCKED

## Accounting amendment and price check

- `442edd77` committed the owner's accounting amendment before the check. The amended score would treat every SPY cash payout as qualified at 20% in both portfolios. This is a model assumption without verification against dated issuer classifications.
- `252d5a6e` added the tested price reconstruction. It reverses Yahoo's cash adjustments for opens and closes with the 62 pinned State Street payouts. Two action histories showed no SPY splits. [Yahoo adjustment method](https://help.yahoo.com/kb/SLN28256.html) · [Finabase](https://finabase.io/symbol/spy/dividends#stock-splits) · [QuoteLinks](https://www.quotelinks.com/chart/spy.html)
- The check failed on four of five fixed reference dates at the $0.02 tolerance. The opening-date close was $128.25501649 against $127.69999695, a +$0.55501954 gap. Other gaps were +$0.43981326 on 2016-06-13, +$0.98742030 on 2021-06-14, +$1.46188749 on 2025-06-13 and $0.00 on 2026-10-23. [Raw reconstruction check](../../../research/allocation/financial-conditions-scaler/_b12_price_reconstruction_check.json)
- The owner-approved stop came before the 20-session provider backfill, taxable replay implementation or a scored run. The approved comparison still has zero attempts. The input gate ran under `scripts/run_capped.sh` with both registered date flags and returned exit 2 after writing the failed checks. No database writes, orders or changes to production.

## What was delivered

- `3ef33c98` registered the owner-approved carry-forward amendment before any implementation work.
- `d57a0213` added the [weekly decision builder and input-check driver](../../../research/allocation/financial-conditions-scaler/code/check_score_inputs.py) and eight targeted synthetic tests. The driver reads the frozen NFCI file and market data, then writes the source checks. It has no portfolio replay or tax-lot integration.
- [Study report](../../../research/allocation/financial-conditions-scaler/2026-12-12-financial-conditions-scaler.md) · [Raw input-check JSON](../../../research/allocation/financial-conditions-scaler/_b12_score_input_check.json)

## Findings

- The pinned period is 2011-06-13 through 2026-12-04. Under the amendment, the archived input covers 808 out of 808 weekly decisions. There were 804 with new releases and four approved carries on 2012-11-01, 2020-01-02, 2022-12-22 and 2022-12-29. [Registered input audit](../../../research/allocation/financial-conditions-scaler/_nfci_input_audit.json) · [Current input-check JSON](../../../research/allocation/financial-conditions-scaler/_b12_score_input_check.json)
- A read-only schema check found OHLC and venue/interval fields in `public.ohlcv`, with no price-basis field. `load_bars` returned 3,874 SPY days on the `yfinance`/ `1d` filter out of 3,894 expected NYSE sessions. November 6 through December 4, 2026 account for all 20 missing sessions. There were zero extra dates and zero invalid opens or closes in the observed bars. On June 13, 2011 the database close was $97.84727478 against the saved reference of $127.69999695, a gap of $29.85272217 per share. The database convention is dividend-adjusted. [Exact dates and hashes](../../../research/allocation/financial-conditions-scaler/_b12_score_input_check.json) · [Price convention](../../../docs/superpowers/specs/2026-11-25-database-consolidation-design.md)
- The held issuer workbook has 62 SPY payout rows in the window, 15 crossing into the next calendar year between entitlement and payment. The historical payout workbook does not specify the share eligible for qualified-dividend treatment. The earlier audit found four SPY rows in the separate 2025 issuer workbook. Complete dated classifications and split coverage are still unverified. The fund's fiscal 2026 report points to its 2026 Form 1099-DIV for complete information. [Payout evidence and hash](../../../research/allocation/financial-conditions-scaler/_b12_score_input_check.json) · [Prior tax source audit](../../../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md) · [Issuer filing](https://www.sec.gov/Archives/edgar/data/884394/000119312526480231/d149828dn30d.htm)
- No portfolio score was attempted. There is no return, drawdown, Sharpe, terminal value, trade, cost or tax result for either arm. The first capped input-check invocation stopped before the driver because this environment's dotenv installation lacks the CLI extra. The next invocation used the existing Python dotenv interface and wrote the raw input-check JSON. Its exit 2 marks the blocked input check. Neither command scored any prices.

## Verification

- The targeted study path passed 17 tests, seven existing and ten new for the two B12 input checks.
- The repository help test passed all four cases selected for the two B12 drivers.
- `scripts/study.py check`, repository-wide `ruff check .`, Ruff formatting for the study, and `git diff --check` passed.
- The ten new study tests imply an updated floor of 3,216 from 3,206 at the base. Only the targeted collection and tests were run here. The shared floor remains for the lead to update.
- Self-review only. Full suite, independent review, full SPY coverage, and taxable portfolio replay remain unverified. No orders, database writes, production changes, push, or merge.

## Shared documentation for the lead

- `docs/roadmap.md:271` and `docs/next_steps.md:233`. Keep the B12 milestone open. The dated NFCI input covers all 808 decisions with the four approved holds. The amended SPY reconstruction failed four of five reference closes by $0.44 to $1.46 against a $0.02 tolerance. The 20-session backfill and score were unrun.
- `docs/superpowers/plans/2026-12-11-parallel-fixes-and-first-tests.md:5`, `:56`, `:58`, `:59` and `:100`. Record the completed archive and owner decision. The score remains blocked on SPY evidence. Keep numbered step checkboxes aligned with status.
- `docs/changelog.md:12`. Record the amendments, the failed reconstruction, and zero scored runs. Retain the prior audit and timeline as history.
- `tests/tiers.py:31`. Expected floor `STUDIES_MIN_COLLECTED = 3216` after this branch alone. Recount if combining changes.
