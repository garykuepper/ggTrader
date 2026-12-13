# B12 score implementation handoff

BLOCKED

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

- `scripts/run_tests.sh research/allocation/financial-conditions-scaler/code/tests -q` passed all 15 study tests, seven existing and eight new.
- `scripts/run_tests.sh tests/scripts/test_scripts_have_help.py -q -k check_score_inputs` passed both driver checks, with 361 unrelated tests deselected.
- `scripts/study.py check`, repository-wide `ruff check .`, Ruff formatting for the study, and `git diff --check` passed.
- The eight new study tests imply an updated floor of 3,214 from 3,206 at the base. Only the targeted collection and tests were run here. The shared floor remains for the lead to update.
- Self-review only. Full suite, independent review, full SPY coverage, and taxable portfolio replay remain unverified. No orders, database writes, production changes, push, or merge.

## Shared documentation for the lead

- `docs/roadmap.md:271` and `docs/next_steps.md:233`. Keep the B12 milestone open. Owner approved the four holds and the dated NFCI input now covers all 808 decisions. One score remains pending. SPY is missing 20 sessions and still requires verified as-traded prices, split coverage, and dated dividend tax classifications.
- `docs/superpowers/plans/2026-12-11-parallel-fixes-and-first-tests.md:5`, `:56`, `:58`, `:59` and `:100`. Record the completed archive and owner decision. The score remains blocked on SPY evidence. Keep numbered step checkboxes aligned with status.
- `docs/changelog.md:12`. Add a dated entry for the preflight, the four allowed carry dates, and the measured SPY input gaps. Retain the prior audit and timeline as history.
- `tests/tiers.py:31`. Expected floor `STUDIES_MIN_COLLECTED = 3214` after this branch alone. Recount if combining changes.
